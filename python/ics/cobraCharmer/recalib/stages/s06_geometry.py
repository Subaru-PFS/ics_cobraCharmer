"""Stage 6: cobra geometry of every working cobra from the year's motor maps, tied to the anchors.

    ./recipe.sh <config.yaml> stages/s06_geometry.py

Configuration::

    geometry:
      xml: <path>              # base model: fields not measured keep its values; maps, status unchanged
      clipUm: 30               # anchor tie clip
      minRuns: 8               # phi maps needed to take L1, L2
      armRangeMm: [2.1, 2.7]   # a measured arm outside this is not taken
      maxArmScatterUm: {L1: 50, L2: 15}
      maxAngleOutlierDeg: 3    # a stop angle further than this from the fleet's change is not taken

Every scan of 03_rebuildBase is tied to the reference frame (04_anchors) by a similarity on the
anchors (05_tie/anchorTrack.csv).  Per working (COBRA_OK) cobra:

- centre: median over the observing runs of the run's theta axis (median of its theta-scan circle
  centres), then moved by the fleet's common offset to the centres of the circles traced by phiHome
  over the scan pfsConfigs (04_anchors/scanConfigs.csv.gz), the frame of the pfsConfig positions;
- L1, L2: median over the phi scans of |elbow - run's axis| and of the phi-circle radius;
- phiIn, phiOut: about the elbow and from L1, the reference phi scan's CCW and CW stop frames (05_tie);
- tht0, tht1: azimuth of the reference theta scan's CCW and CW stop frames about the theta axis, minus
  arg(L1 - L2 e^{ig}), g the phi opening given by that scan's circle radius.

A field without a measurement keeps the base value; newGeometry.csv says which.  Writes
newGeometry.csv and geometry.xml.
"""
import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.recalib import armgeometry as mmg
from ics.cobraCharmer.recalib import layout

cfg = layout.loadConfig(sys.argv[1])
gcfg = cfg['geometry']
CLIP_UM = float(gcfg['clipUm'])
MIN_RUNS = int(gcfg['minRuns'])
ARM_RANGE_MM = tuple(gcfg['armRangeMm'])
MAX_ARM_SCATTER_UM = {k: float(v) for k, v in gcfg['maxArmScatterUm'].items()}
MAX_ANGLE_OUTLIER_DEG = float(gcfg['maxAngleOutlierDeg'])

base = layout.requireComplete(layout.stageDir(cfg, cfg['rebuild']['base']['stage']))
anchorsDir = layout.requireComplete(layout.stageDir(cfg, '04_anchors'))
tieDir = layout.requireComplete(layout.stageDir(cfg, '05_tie'))
stage = layout.Stage(layout.stageDir(cfg, '06_geometry'))
stage.open()
lines = []


def say(text):
    print(text, flush=True)
    lines.append(text)


def sig(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def cmedian(z):
    z = np.asarray(z)
    return np.median(z.real) + 1j * np.median(z.imag)


# every scan tied by its anchors
ref = pd.read_csv(anchorsDir / 'anchorRef.csv').set_index('cobraId')
z0 = ref.x + 1j * ref.y
sim = {}
for run, t in pd.read_csv(tieDir / 'anchorTrack.csv').groupby('run'):
    r = t.cobraId.map(z0).to_numpy()
    found = r + 1e-3 * (t.dxUm + 1j * t.dyUm).to_numpy()
    use = np.abs(found - r) < 0.5
    for _ in range(4):
        M = np.c_[np.ones(use.sum()), found[use]]
        (a, b), *_ = np.linalg.lstsq(M, r[use], rcond=None)
        res = np.abs(a + b * found - r)
        use = res < max(CLIP_UM * 1e-3, 3 * np.median(res[use]))
    sim[run] = (a, b)


def tie(run, x, y):
    return sim[run][0] + sim[run][1] * (x + 1j * y)


yt = pd.read_csv(base / 'thetaFits.csv')
yt = yt[(yt.outcome == 'ok') & yt.run.isin(sim)].copy()
yt['axis'] = [tie(r, x, y) for r, x, y in zip(yt.run, yt.xc, yt.yc)]
sessionAxis = yt.groupby(['observing', 'cobraId'])['axis'].apply(cmedian)
yp = pd.read_csv(base / 'phiFits.csv')
yp = yp[yp.outcome.isin(['ok', 'radiusOff']) & yp.run.isin(sim)].copy()
yp['elbow'] = [tie(r, x, y) for r, x, y in zip(yp.run, yp.xc, yp.yc)]
yp['axis'] = [sessionAxis.get((o, c), np.nan) for o, c in zip(yp.observing, yp.cobraId)]
yp['L1'] = np.abs(yp.elbow - yp.axis)
yp['L2'] = yp.radius * np.array([abs(sim[r][1]) for r in yp.run])

centre = sessionAxis.groupby(level='cobraId').apply(cmedian)
nSessions = sessionAxis.groupby(level='cobraId').size()
arms = yp.dropna(subset=['L1']).groupby('cobraId').agg(L1=('L1', 'median'), L2=('L2', 'median'),
                                                         nRuns=('L1', 'size'), sL1=('L1', sig), sL2=('L2', sig))

# common offset of these centres to the frame of the scan pfsConfigs: centres of the phiHome circles
d = mmg.loadConfigs(anchorsDir / 'scanConfigs.csv.gz')
frames = mmg.visitShifts(d, int(cfg['anchors']['referenceVisit']), cfg['anchors']['cobraIds'])
d = d[d.visit.isin(frames)].copy()
d['pos'] = [a + b * z for (a, b), z in zip(d.visit.map(frames), d.pos)]
pt = mmg.pairs(d)
P = d.set_index(['visit', 'cobraId']).pos
scanCentre = {}
for cid in centre.index:
    z = np.array([P.get((v, cid), np.nan) for v in pt.phiHome])
    z = z[np.isfinite(z)]
    if len(z) >= 10:
        c, r, res = mmg.circleFit(z)
        scanCentre[cid] = c
scanCentre = pd.Series(scanCentre)
common = cmedian((centre.reindex(scanCentre.index) - scanCentre).dropna().to_numpy())
centre = centre - common
say(f'centres: {len(centre)} cobras from {nSessions.median():.0f} sessions (median); common offset to the scan '
    f'frame removed: ({1000 * common.real:+.1f}, {1000 * common.imag:+.1f}) um')

# stop angles from the reference scans, with the new arm lengths
g = mmg.geometry(*(pd.read_csv(tieDir / f) for f in ('thetaFits.csv', 'thetaStops.csv', 'phiFits.csv',
                                                      'phiStops.csv')))
g = g[g.notna().all(axis=1)]
ps = pd.read_csv(tieDir / 'phiStops.csv')
ps = ps[ps.found.astype(str) == 'True'].sort_values('frame').groupby(['cobraId', 'role']).first()
phiRange = ps.xs('end', level='role').angle.reindex(g.index)                  # deg, sweep about the elbow
tf = pd.read_csv(tieDir / 'thetaFits.csv')
tf = tf[tf.ok.astype(str) == 'True'].set_index('cobraId')
ts = pd.read_csv(tieDir / 'thetaStops.csv')
ts = ts[ts.found.astype(str) == 'True'].sort_values('frame').groupby(['cobraId', 'role']).first()
stops = {}
for cid in g.index:
    if cid not in tf.index or cid not in arms.index or (cid, 'begin') not in ts.index or (cid, 'end') not in ts.index:
        continue
    f = tf.loc[cid]
    f = f.iloc[0] if isinstance(f, pd.DataFrame) else f
    c, R = f.xc + 1j * f.yc, f.radius
    L1, L2 = arms.L1[cid], arms.L2[cid]
    cosG = (L1 ** 2 + L2 ** 2 - R ** 2) / (2 * L1 * L2)
    if abs(cosG) > 1:
        continue
    off = np.angle(L1 - L2 * np.exp(1j * np.arccos(cosG)))
    u = [np.angle((ts.loc[(cid, role)].x + 1j * ts.loc[(cid, role)].y) - c) - off for role in ('begin', 'end')]
    stops[cid] = dict(tht0=np.mod(u[0], 2 * np.pi), tht1=np.mod(u[1], 2 * np.pi))
stops = pd.DataFrame(stops).T

# assemble against the base model
xml = layout.resolveInput(cfg, gcfg['xml'])
m = pfiDesign.PFIDesign(xml)
ids = np.arange(1, m.nCobras + 1)
ok = (m.status & m.COBRA_OK_MASK) > 0
old = pd.DataFrame(dict(centre=m.centers, L1=m.L1, L2=m.L2, phiIn=m.phiIn, phiOut=m.phiOut, tht0=m.tht0,
                        tht1=m.tht1), index=ids)
new = old.copy()
src = pd.DataFrame('xml', index=ids, columns=old.columns)


def take(field, values, cond):
    sel = values.index[cond.reindex(values.index, fill_value=False)]
    sel = sel[ok[sel - 1]]
    new.loc[sel, field] = values[sel]
    src.loc[sel, field] = 'motorMaps'


take('centre', centre, nSessions >= 2)
take('L1', arms.L1, arms.nRuns >= MIN_RUNS)
take('L2', arms.L2, arms.nRuns >= MIN_RUNS)
phiIn = g.phiIn
take('phiIn', phiIn, pd.Series(True, index=phiIn.index))
take('phiOut', (phiIn + np.deg2rad(phiRange)).dropna(), pd.Series(True, index=phiIn.index))
take('tht0', stops.tht0.astype(float), pd.Series(True, index=stops.index))
take('tht1', stops.tht1.astype(float), pd.Series(True, index=stops.index))

# implausible arms: both keep the base value
armSrc = src.L1 == 'motorMaps'
nr = arms.reindex(ids)
bad = armSrc & ~(new.L1.between(*ARM_RANGE_MM) & new.L2.between(*ARM_RANGE_MM)
                 & (1000 * nr.sL1 < MAX_ARM_SCATTER_UM['L1']).to_numpy()
                 & (1000 * nr.sL2 < MAX_ARM_SCATTER_UM['L2']).to_numpy())
for f in ('L1', 'L2'):
    new.loc[bad, f], src.loc[bad, f] = old.loc[bad, f], 'xml'
say(f'arms not taken (outside {ARM_RANGE_MM} mm or unstable over the runs): {list(ids[bad])}')

# stop angles out of family: keep the base value
for f in ('phiIn', 'phiOut', 'tht0', 'tht1'):
    sel = src[f] == 'motorMaps'
    dv = np.rad2deg(np.angle(np.exp(1j * (new[f] - old[f]).astype(float))))
    out = sel & (np.abs(dv - np.median(dv[sel])) > MAX_ANGLE_OUTLIER_DEG)
    new.loc[out, f], src.loc[out, f] = old.loc[out, f], 'xml'
    if out.any():
        say(f'{f} not taken (> {MAX_ANGLE_OUTLIER_DEG} deg from the fleet change {np.median(dv[sel]):+.2f}): '
            f'{list(ids[out])}')

# a stop angle is kept only with the arms it was derived with
for f in ('tht0', 'tht1'):
    lost = (src[f] == 'motorMaps') & ((src.L1 != 'motorMaps') | (src.L2 != 'motorMaps'))
    new.loc[lost, f], src.loc[lost, f] = old.loc[lost, f], 'xml'

say(f'{ok.sum()} working cobras; fields taken from the motor maps:')
for f in old.columns:
    n = (src.loc[ok[ids - 1], f] == 'motorMaps').sum()
    say(f'  {f:7s} {n:5d}   ({ok.sum() - n} keep the base value)')
say('new - base over the cobras that changed (median, sigma, max |.|):')
for f in old.columns:
    sel = src[f] == 'motorMaps'
    if not sel.any():
        say(f'  {f:7s} none')
        continue
    if f == 'centre':
        dv = 1000 * np.abs(new.loc[sel, f].to_numpy(complex) - old.loc[sel, f].to_numpy(complex))
        unit = 'um (distance)'
    elif f in ('L1', 'L2'):
        dv = 1000 * (new.loc[sel, f] - old.loc[sel, f]).to_numpy(float)
        unit = 'um'
    else:
        dv = np.rad2deg(np.angle(np.exp(1j * (new.loc[sel, f] - old.loc[sel, f]).to_numpy(float))))
        unit = 'deg'
    say(f'  {f:7s} {np.median(dv):+8.2f}  {sig(dv):7.2f}  {np.max(np.abs(dv)):8.2f} {unit}')
big = pd.DataFrame(dict(dL1=1000 * (new.L1 - old.L1), dL2=1000 * (new.L2 - old.L2),
                        dCentre=1000 * np.abs(new.centre.to_numpy(complex) - old.centre.to_numpy(complex)),
                        dPhiIn=np.rad2deg(np.angle(np.exp(1j * (new.phiIn - old.phiIn).astype(float)))),
                        dTht0=np.rad2deg(np.angle(np.exp(1j * (new.tht0 - old.tht0).astype(float))))), index=ids)

table = new.copy()
table['xc'], table['yc'] = new.centre.to_numpy(complex).real, new.centre.to_numpy(complex).imag
table = table.drop(columns='centre').join(src.add_suffix('_source')).join(arms[['nRuns', 'sL1', 'sL2']]).join(
    nSessions.rename('nSessions')).join(big)
table['working'] = ok
table.index.name = 'cobraId'
stage.writeCsv('newGeometry.csv', table.reset_index())

m.updateGeometry(centers=new.centre.to_numpy(complex), thetaArms=new.L1.to_numpy(float),
                 phiArms=new.L2.to_numpy(float))
m.updateThetaHardStops(ccw=new.tht0.to_numpy(float), cw=new.tht1.to_numpy(float))
m.updatePhiHardStops(ccw=new.phiIn.to_numpy(float) + np.pi, cw=new.phiOut.to_numpy(float) + np.pi)
m.createCalibrationFile(str(stage.path('geometry.xml')))
(stage.path('summary.txt')).write_text('\n'.join(lines) + '\n')
done = stage.finish(cfg, extra=dict(baseXml=str(xml), commonOffsetUm=[float(1000 * common.real),
                                                                      float(1000 * common.imag)]))
print(f'wrote {done}')
