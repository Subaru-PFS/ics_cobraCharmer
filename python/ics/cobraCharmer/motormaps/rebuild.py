"""Rebuild the slow motor maps, with their QA, from makeMotorMapGroups scans.

    rebuildMotorMaps --outdir DIR [--scans RUN [RUN ...]] [--since YYYY-MM-DD] [--until YYYY-MM-DD]
                     [--xml PATH] [--dbHost HOST] [--camera canon_50m] [--observing YYYY-MM-DD]

The scans are given by run directory name, or found under scans.MCS_ROOT between two HST dates
(complete scans only).  Their frames are read from opdb through the transform each frame ran
(`sources.OpdbSource`); nothing is written to opdb.  Theta scans are identified first, and their
centres used to identify the phi scans.  Maps are stacked per observing run (`maps.observingRuns`).

Written in DIR:

    scans.csv       one row per scan: run, axis, date, observing, group, frames, refused
                    (frames whose transform was refused) and the count of each fit outcome
    thetaFits.csv   `theta.thetaCentres` rows of every theta scan, with run and observing
    phiFits.csv     `phi.phiCircles` rows of every phi scan, with run and observing
    maps.csv        `maps.stack` rows per axis and observing run (degrees per step)
    speeds.csv      `qa.motorSpeeds`: on-times to recalibrate (onTimeOff)
    agreement.csv   `qa.mapAgreement`: maps to replace (remap)
    status.csv      `qa.statusProposals` per observing run: cobra status changes to make
    onTimes.csv     motors whose scans sent another on-time than the model's slow on-time
    diagnostic.csv  `diagnostic.diagnose` of one observing run (the latest by default): per cobra,
                    theta and phi level, diagnostic and cause, drift from earlier runs included
    candidate.xml   the model with the slow maps of that observing run
    report.txt      the summary printed at the end
"""
import argparse
import datetime
import logging
import pathlib
import sys

import numpy as np
import pandas as pd

from . import diagnostic, maps, pipeline, qa, scans
from .. import pfiDesign

MIN_COVER_SHARE = 0.5
"""Least share of a bin's width the stacked moves must cover for its speed to replace the map
in use in the candidate model."""


def thetaGroups(nCobras):
    """Theta group (0, 1, 2) by cobraId that makeMotorMapGroups moves together: index n = cobraId
    - 1, group (n + n // 57 + n // 798) % 3 (cobraCoach build_maps_with_dots)."""
    n = np.arange(nCobras)
    return pd.Series((n + n // 57 + n // (14 * 57)) % 3, index=n + 1)


class Model:
    """What the rebuild needs of a calibration model (`pfiDesign.PFIDesign`), by cobraId.

    Attributes
    ----------
    design : `pfiDesign.PFIDesign`
    centres : `pandas.Series` of `complex`
    l1, l2 : `pandas.Series`
        Arm lengths, mm.
    good : `pandas.Series` of `bool`
        COBRA_OK.
    groups : `pandas.Series`
        `thetaGroups`.
    """

    def __init__(self, design):
        self.design = design
        ids = np.arange(1, design.nCobras + 1)
        self.centres = pd.Series(design.centers.astype(complex), index=ids)
        self.l1 = pd.Series(design.L1, index=ids)
        self.l2 = pd.Series(design.L2, index=ids)
        self.good = pd.Series((design.status & design.COBRA_OK_MASK) > 0, index=ids)
        self.groups = thetaGroups(design.nCobras)

    @property
    def goodIds(self):
        return self.good.index[self.good]

    def binWidths(self):
        """Bin width of each cobra's maps, degrees, by cobraId, and the number of bins."""
        return pd.Series(np.degrees(self.design.angularSteps), index=self.centres.index), self.design.S1Pm.shape[1]

    def slowOnTimes(self, axis):
        """forward, reverse slow on-times of `axis`, by cobraId."""
        d = self.design
        fwd, rev = (d.motorOntimeSlowFwd1, d.motorOntimeSlowRev1) if axis == 'theta' else \
            (d.motorOntimeSlowFwd2, d.motorOntimeSlowRev2)
        return pd.Series(fwd, index=self.centres.index), pd.Series(rev, index=self.centres.index)

    def inUse(self):
        """Slow maps in use: axis, cobraId, bin, direction, speed (degrees per step)."""
        width, nBins = self.binWidths()
        d = self.design
        out = []
        for axis, fwd, rev in (('theta', d.S1Pm, d.S1Nm), ('phi', d.S2Pm, d.S2Nm)):
            for direction, steps in (('forward', fwd), ('reverse', rev)):
                with np.errstate(divide='ignore'):
                    speed = width.to_numpy()[:, None] / steps
                out.append(pd.DataFrame(dict(axis=axis, cobraId=np.repeat(width.index, nBins),
                                             bin=np.tile(np.arange(nBins), len(width)), direction=direction,
                                             speed=speed.ravel())))
        return pd.concat(out, ignore_index=True)


def loadModel(xml=None):
    """The model at `xml`, or the one fps loads by default (pfs_instdata moduleXml ALL)."""
    if xml is None:
        from pfs.utils import butler
        xml = butler.Butler().getPath('moduleXml', moduleName='ALL', version='')
    return pathlib.Path(xml), pfiDesign.PFIDesign(pathlib.Path(xml))


def scanMoves(result):
    """`maps.moves` of a scan's table, without the cobras whose begin frame was not found (their
    angles have no origin at the CCW stop)."""
    t = result.table
    if t.empty:
        return maps.moves(t)
    begun = t[(t.role == 'begin') & t.found].cobraId.unique()
    return maps.moves(t[t.cobraId.isin(begun)])


def scanBins(moves, widths, nBins):
    """`maps.binSpeeds` of every cobra of a scan's moves, the bins its moves covered."""
    out = []
    for cobraId, m in moves.groupby('cobraId'):
        b = maps.binSpeeds(m, widths[cobraId], nBins)
        out.append(b[b.cover > 0].assign(cobraId=cobraId))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=['bin', 'centre', 'direction', 'speed',
                                                                               'cover', 'cobraId'])


def onTimeMismatches(scanList, model):
    """Motors a scan drove at another on-time than the model's slow on-time: run, axis, cobraId,
    direction, scan, model (for cobras the model drives)."""
    rows = []
    for s in scanList:
        if s.onTimes is None:
            continue
        for direction, sent, used in zip(maps.DIRECTIONS, s.onTimes, model.slowOnTimes(s.axis)):
            sent = pd.Series(np.asarray(sent)[:len(used)], index=used.index)
            off = model.good & ~np.isclose(sent, used)
            rows.append(pd.DataFrame(dict(run=s.run, axis=s.axis, cobraId=used.index[off], direction=direction,
                                          scan=sent[off].to_numpy(), model=used[off].to_numpy())))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=['run', 'axis', 'cobraId', 'direction', 'scan', 'model'])


def rebuild(scanList, source, model, log=logging.getLogger('motormaps')):
    """Identify every scan and stack its moves per observing run.

    Parameters
    ----------
    scanList : `list` of `scans.Scan`
    source
        Has spots(scan) and fiducialPositions() (`sources.OpdbSource`), and pose(scan) if it is
        to be reported.
    model : `Model`

    Returns
    -------
    `dict` of `pandas.DataFrame`
        scans, thetaFits, phiFits, maps, speeds, agreement, status, onTimes.
    """
    dates = [scans.runDate(s.run) for s in scanList]
    observing = dict(zip([s.run for s in scanList], maps.observingRuns(dates)))
    fiducials = source.fiducialPositions()
    widths, nBins = model.binWidths()
    results = {}
    for axis in ('theta', 'phi'):
        if axis == 'phi':
            centres, _ = pipeline.measuredCentres([r for r in results.values() if r.group is not None], model.centres)
        for s in [s for s in scanList if s.axis == axis]:
            spots = source.spots(s)
            if axis == 'theta':
                r = pipeline.thetaScan(s, spots, fiducials, model.centres, model.groups, model.goodIds,
                                       model.l1 + model.l2)
            else:
                r = pipeline.phiScan(s, spots, fiducials, centres, model.goodIds, model.l2)
            results[s.run] = r
            log.info(f'{s.run} {axis}: {r.fits.outcome.value_counts().to_dict()}')

    rows, fits, allMoves, bins, visible = [], {'theta': [], 'phi': []}, [], [], []
    for s in scanList:
        r = results[s.run]
        tag = dict(run=s.run, observing=observing[s.run])
        info = getattr(source, 'pose', lambda scan: {})(s)
        rows.append(dict(run=s.run, axis=s.axis, date=scans.runDate(s.run), observing=observing[s.run], group=r.group,
                         frames=len(s.roles), refused=info.get('refused'), **r.fits.outcome.value_counts().to_dict()))
        fits[s.axis].append(r.fits.assign(**tag))
        m = scanMoves(r)
        if len(m):
            allMoves.append(m.assign(axis=s.axis, **tag))
            bins.append(scanBins(m, widths, nBins).assign(axis=s.axis, **tag))
        if r.visible is not None:
            visible.append(r.visible.assign(**tag))

    out = dict(scans=pd.DataFrame(rows).fillna({o: 0 for o in pipeline.theta.OUTCOMES + pipeline.phi.OUTCOMES}))
    for axis in ('theta', 'phi'):
        out[f'{axis}Fits'] = pd.concat(fits[axis], ignore_index=True) if fits[axis] else pd.DataFrame()
    bins = pd.concat(bins, ignore_index=True) if bins else pd.DataFrame(columns=['axis', 'observing'])
    stacked = [maps.stack(g).assign(axis=axis, observing=obs) for (axis, obs), g in bins.groupby(['axis', 'observing'])]
    out['maps'] = pd.concat(stacked, ignore_index=True) if stacked else pd.DataFrame()
    allMoves = pd.concat(allMoves, ignore_index=True) if allMoves else pd.DataFrame(
        columns=['observing', 'axis', 'cobraId', 'direction', 'speed'])
    out['speeds'] = qa.motorSpeeds(allMoves)
    out['agreement'] = qa.mapAgreement(out['maps'], model.inUse()) if len(out['maps']) else pd.DataFrame()
    status = []
    visible = pd.concat(visible, ignore_index=True) if visible else pd.DataFrame(columns=['run', 'cobraId', 'folded'])
    for obs in sorted(set(observing.values())):
        th, ph = (out[f'{a}Fits'] for a in ('theta', 'phi'))
        th = th[th.observing == obs] if len(th) else th
        ph = ph[ph.observing == obs] if len(ph) else ph
        status.append(qa.statusProposals(th, ph, visible[visible.observing == obs] if len(visible) else visible,
                                         model.good).assign(observing=obs))
    out['status'] = pd.concat(status, ignore_index=True)
    out['onTimes'] = onTimeMismatches(scanList, model)
    return out


def candidate(model, stacked, observing):
    """The model's design with the slow maps of `observing` where its stacked bins are covered by
    MIN_COVER_SHARE of their width, for the cobras the model drives; the maps in use elsewhere.
    The design is updated in place and returned."""
    widths, _ = model.binWidths()
    s = stacked[(stacked.observing == observing) & stacked.cobraId.isin(model.goodIds)]
    s = s[s.cover >= MIN_COVER_SHARE * s.cobraId.map(widths)]
    new = {}
    for axis in ('theta', 'phi'):
        a = s[s.axis == axis]
        new[axis] = maps.toModel(a, model.design, axis, a.cobraId.unique())
    model.design.updateMotorMaps(thtFwd=new['theta'][0], thtRev=new['theta'][1], phiFwd=new['phi'][0],
                                 phiRev=new['phi'][1], useSlowMaps=True)
    return model.design


def report(out, observing, diag=None):
    """Text summary of `rebuild`'s output, `observing` being the run the candidate model and
    `diag` (`diagnostic.diagnose`) describe."""
    lines = []
    sc = out['scans']
    for obs, g in sc.groupby('observing'):
        lines.append(f'observing run {obs}: {len(g)} scans ({(g.axis == "theta").sum()} theta, '
                     f'{(g.axis == "phi").sum()} phi), {int(g.refused.fillna(0).sum())} frames refused')
        for axis in ('theta', 'phi'):
            f = out[f'{axis}Fits']
            if len(f):
                f = f[f.observing == obs]
                lines.append(f'  {axis} fits: {f.outcome.value_counts().to_dict()}')
        sp = out['speeds']
        sp = sp[(sp.observing == obs) & sp.onTimeOff]
        lines.append(f'  on-time to recalibrate (median slow speed off {qa.TARGET_SPEED_DEG} deg/step by more than '
                     f'{qa.ONTIME_TOLERANCE:.0%}): {len(sp)} motors')
        for axis, d in sp.groupby('axis'):
            lines.append(f'    {axis}: {d.groupby("direction").size().to_dict()}')
        ag = out['agreement']
        if len(ag):
            ag = ag[(ag.observing == obs)]
            lines.append(f'  maps to replace (off the map in use by more than {qa.MAP_TOLERANCE:.0%}): '
                         f'{int(ag.remap.sum())} of {len(ag)} motor directions')
        st = out['status']
        st = st[st.observing == obs]
        for proposal, d in st.groupby('proposal'):
            lines.append(f'  {proposal}: {len(d)} cobras {d.cobraId.tolist()}')
    ot = out['onTimes']
    if len(ot):
        lines.append(f'scans driven at another on-time than the model: {ot.groupby(["axis", "run"]).cobraId.nunique().to_dict()} '
                     f'motors; their maps do not hold for the model\'s on-times')
    if diag is not None:
        lines.append(f'diagnostic of observing run {observing}:')
        lines += diagnostic.summary(diag)
    lines.append(f'candidate model: slow maps of observing run {observing}')
    return '\n'.join(lines)


def parseDate(text):
    return datetime.date.fromisoformat(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Rebuild the slow motor maps, with their QA, from makeMotorMapGroups scans.')
    parser.add_argument('--outdir', type=pathlib.Path, required=True)
    parser.add_argument('--scans', nargs='+', help='run directory names (YYYYMMDD_NNN) under --root')
    parser.add_argument('--since', type=parseDate, help='first HST date to look for scans in, YYYY-MM-DD')
    parser.add_argument('--until', type=parseDate, help='last HST date (default today)')
    parser.add_argument('--root', type=pathlib.Path, default=scans.MCS_ROOT)
    parser.add_argument('--xml', help='calibration model (default: the one fps loads)')
    parser.add_argument('--dbHost', help='opdb host (default: OpDB\'s)')
    parser.add_argument('--camera', default='canon_50m', help='MCS camera whose frames are used')
    parser.add_argument('--observing', help='observing run (its first date) whose maps the candidate model takes; '
                                            'default the latest')
    args = parser.parse_args(argv)
    if (args.scans is None) == (args.since is None):
        parser.error('give either --scans or --since')

    logging.basicConfig(level=logging.WARNING, format='%(asctime)s %(levelname)s %(message)s')
    log = logging.getLogger('motormaps')
    log.setLevel(logging.INFO)
    if args.scans:
        scanList = [scans.readScan(args.root / run) for run in args.scans]
        missing = [run for run, s in zip(args.scans, scanList) if s is None]
        if missing:
            parser.error(f'not a scan (no begin link): {missing}')
        incomplete = [s.run for s in scanList if not s.complete]
        if incomplete:
            log.warning(f'incomplete scans used: {incomplete}')
    else:
        scanList = scans.findScans(args.since, args.until, root=args.root)
    if not scanList:
        parser.error('no scan found')
    log.info(f'{len(scanList)} scans: {[s.run for s in scanList]}')

    from pfs.utils.database.opdb import OpDB
    from . import sources
    xml, design = loadModel(args.xml)
    log.info(f'model {xml}')
    model = Model(design)
    source = sources.OpdbSource(OpDB() if args.dbHost is None else OpDB(host=args.dbHost), camera=args.camera)
    out = rebuild(scanList, source, model, log=log)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(args.outdir / f'{name}.csv', index=False)
    observing = args.observing or max(out['scans'].observing)
    diag = diagnostic.diagnose(out, model, observing)
    diag.to_csv(args.outdir / 'diagnostic.csv', index=False)
    candidate(model, out['maps'], observing).createCalibrationFile(args.outdir / 'candidate.xml',
                                                                    name=f'slow maps of observing run {observing} '
                                                                         f'from {xml.name}')
    text = report(out, observing, diag)
    (args.outdir / 'report.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    sys.exit(main())
