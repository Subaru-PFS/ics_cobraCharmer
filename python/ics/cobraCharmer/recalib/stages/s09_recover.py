"""Stage 9: frame tables of the scans the rebuild refused for chosen cobras (`recalib.maprecover`).

    ./recipe.sh <config.yaml> stages/s09_recover.py

Configuration ``maps.recover``::

    recover:
      stage: 09_recover
      model: {stage: 06_geometry, file: geometry.xml}   # the model the rebuild ran on
      rebuild: {stage: 07_rebuildFinal, file: .}        # its thetaFits.csv / phiFits.csv
      cobraIds: [7, 76, ...]
      since: 2026-01-01                                 # HST dates of the scans (scans.findScans)
      until: 2026-11-20
      source: stage2                                    # or opdb: online transforms (sources.OpdbSource)

Every theta scan where a chosen cobra was moved and refused, every phi scan where it was refused.
Writes tables/<run>.csv.gz (frame tables of the recovered cobras, not anchored) and summary.csv (run,
axis, cobraId, the rebuild's outcome, the recovered circle, spots on it, used).
"""
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer.motormaps import rebuild, scans
from ics.cobraCharmer.recalib import layout, maprecover, source, transform

cfg = layout.loadConfig(sys.argv[1])
mcfg = cfg['maps']
rcfg = mcfg['recover']
stage = layout.Stage(layout.stageDir(cfg, rcfg['stage']))
targets = [int(c) for c in rcfg['cobraIds']]
_, design = rebuild.loadModel(layout.resolveInput(cfg, rcfg['model']))
model = rebuild.Model(design)
rebuildDir = layout.resolveInput(cfg, rcfg['rebuild'])
fits = {a: pd.read_csv(rebuildDir / f'{a}Fits.csv') for a in ('theta', 'phi')}
centres = maprecover.medianCentres(fits['theta'])

# each cobra's phi radius: its accepted phi circles, else those whose elbow lies at L1 from its centre
ph = fits['phi'][fits['phi'].radius.notna() & fits['phi'].cobraId.isin(centres.index)].copy()
ph['dL1'] = np.abs(np.abs(ph.xc + 1j * ph.yc - centres[ph.cobraId].to_numpy())
                   - model.l1[ph.cobraId].to_numpy())
credible = ph[ph.ok | (ph.dL1 < 0.3)]
phiRadius = credible.groupby('cobraId').radius.median()
_state = {}


def spotSource():
    if not _state:
        if rcfg.get('source', 'stage2') == 'opdb':
            from pfs.utils.database.opdb import OpDB
            from ics.cobraCharmer.motormaps import sources
            src = sources.OpdbSource(OpDB(host=cfg.get('opdbHost', 'pfsa-db')),
                                     camera=cfg['run'].get('camera', 'canon_50m'))
        else:
            layout.checkEnvironment(cfg)
            src = source.PositionsSource(layout.requireComplete(layout.stageDir(cfg, '02_positions')),
                                         layout.requireComplete(layout.pixelsDir(cfg)),
                                         transform.loadFiducials(cfg['mcsActorPython']))
        _state.update(source=src, fiducials=src.fiducialPositions())
    return _state['source'], _state['fiducials']


def work(s):
    src, fiducials = spotSource()
    spots = src.spots(s)
    if s.axis == 'theta':
        summary, table = maprecover.recoverTheta(s, spots, fiducials, model, targets, centres)
    else:
        summary, table = maprecover.recoverPhi(s, spots, fiducials, model, targets, centres, phiRadius)
    if len(table):
        stage.writeCsv(f'tables/{s.run}.csv.gz', table)
    return s.run, s.axis, summary.assign(run=s.run, axis=s.axis)


if __name__ == '__main__':
    stage.open()
    if any(stage.partial.iterdir()):
        raise RuntimeError(f'{stage.partial} is not empty: this stage does not resume; remove it to restart')
    refused = {a: f[f.cobraId.isin(targets) & ~f.ok] for a, f in fits.items()}
    wanted = {a: set(r.run) for a, r in refused.items()}
    print({a: f'{len(r)} refused (cobra, scan) in {len(wanted[a])} scans' for a, r in refused.items()},
          flush=True)
    scanList = [s for s in scans.findScans(rebuild.parseDate(str(rcfg['since'])),
                                           rebuild.parseDate(str(rcfg['until'])), root=scans.MCS_ROOT)
                if s.run in wanted[s.axis]]
    summaries = []
    with mp.get_context('fork').Pool(int(mcfg.get('workers', 8))) as pool:
        for run, axis, summary in pool.imap_unordered(work, scanList):
            summaries.append(summary)
            print(run, axis, f'{int(summary.used.sum())}/{len(summary)} recovered', flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    stage.writeCsv('summary.csv', summary)
    done = stage.finish(cfg, extra=dict(cobraIds=targets, nScans=len(scanList),
                                        nRecovered=int(summary.used.sum()),
                                        source=rcfg.get('source', 'stage2')))
    print('->', done)
