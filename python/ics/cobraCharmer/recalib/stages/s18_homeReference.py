"""Stage 18: where every visible fibre sits at cobraHome, at zenith, over the run, in the XML frame.

    ./recipe.sh <config.yaml> stages/s18_homeReference.py

Configuration::

    homeReference:
      homeTable: <path>        # one row per home frame: mcs_frame_id, visit, homeType, usable, taken_at,
                               # altitude, insrot
      since: '2026-10-01'      # taken_at range of the nights
      until: '2026-11-26'
      model: {stage: 06_geometry, file: geometry.xml}   # its working cobras carry the per-night fits

Nights: the first usable zenith (altitude > 85, |insrot| < 5) cobraHome visit of each night, its frames
averaged per cobra (stage 2 positions; the cobra of each spot from the pixel snapshot).  Every night is
mapped onto the reference by a 2nd-order polynomial fitted on the working cobras (`recalib.homereference`),
the reference being the per-cobra median of the mapped nights, iterated from the last night.  The
reference is then carried into the frame of the XML centres by a 2nd-order polynomial fitted on the anchors
(the anchors' positions in 04_anchors/anchorRef.csv).

Writes homeReference.csv: cobraId, working, anchor, x, y (mm, XML frame), nNights (nights the fibre was
seen), scatterUm (median distance of a mapped night from the reference); and anchorTie.csv (each anchor's
residual of the tie, um).
"""
import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.recalib import homereference as hr
from ics.cobraCharmer.recalib import layout

cfg = layout.loadConfig(sys.argv[1])
hcfg = cfg['homeReference']
positions = layout.requireComplete(layout.stageDir(cfg, '02_positions'))
pixels = layout.requireComplete(layout.pixelsDir(cfg))
anchorsDir = layout.requireComplete(layout.stageDir(cfg, '04_anchors'))
stage = layout.Stage(layout.stageDir(cfg, '18_homeReference'))
stage.open()

model = pfiDesign.PFIDesign(layout.resolveInput(cfg, hcfg['model']))
working = np.flatnonzero((model.status & model.COBRA_OK_MASK) > 0) + 1
anchors = np.array([int(c) for c in cfg['anchors']['cobraIds']])
nights = hr.nightVisits(pd.read_csv(hcfg['homeTable']), str(hcfg['since']), str(hcfg['until']))

columns, names = [], []
for night, frames in nights.items():
    visit = frames[0] // 100
    try:
        p = hr.framePositions(positions, pixels, visit)
    except FileNotFoundError:
        print(f'{night}: visit {visit} has no stage 2 positions', flush=True)
        continue
    columns.append(p)
    names.append((night, frames))
ids = np.array(sorted(set().union(*[set(p.index.get_level_values('cobraId')) for p in columns])))
N = np.column_stack([hr.coadd(p, frames, ids) for p, (_, frames) in zip(columns, names)])
isWorking, isAnchor = np.isin(ids, working), np.isin(ids, anchors)
keep = np.isfinite(N[isWorking]).sum(axis=0) > 1000
N, names = N[:, keep], [n for n, k in zip(names, keep) if k]
print(f'{N.shape[1]} nights {names[0][0]}..{names[-1][0]}, {len(ids)} cobras seen, {isWorking.sum()} working, '
      f'{isAnchor.sum()} anchors', flush=True)

L, Q = hr.build(N, isWorking)
scatter = 1000 * np.nanmedian(np.abs(Q - L[:, None]), axis=1)

ref = pd.read_csv(anchorsDir / 'anchorRef.csv').set_index('cobraId')
dst = (ref.x + 1j * ref.y).reindex(ids).to_numpy(complex)
toXml, used = hr.fitPoly(L[isAnchor], dst[isAnchor], order=2)
X = toXml(L)
tie = pd.DataFrame(dict(cobraId=ids[isAnchor], residualUm=1000 * np.abs(X[isAnchor] - dst[isAnchor]),
                        used=used))
stage.writeCsv('anchorTie.csv', tie)
print(f'tie to the XML frame on {used.sum()} of {isAnchor.sum()} anchors: residual median '
      f'{tie.residualUm[tie.used].median():.1f} um; clipped {list(tie.cobraId[~tie.used])}', flush=True)

out = pd.DataFrame(dict(cobraId=ids, working=isWorking, anchor=isAnchor, x=X.real, y=X.imag,
                        nNights=np.isfinite(N).sum(axis=1), scatterUm=scatter))
stage.writeCsv('homeReference.csv', out)
print(f'scatter over nights: working median {np.nanmedian(scatter[isWorking]):.1f} um, anchors '
      f'{np.nanmedian(scatter[isAnchor]):.1f} um, others {np.nanmedian(scatter[~isWorking & ~isAnchor]):.1f} um')
done = stage.finish(cfg, extra=dict(nights=[str(n) for n, _ in names], nCobras=len(ids),
                                    nWorking=int(isWorking.sum()), nAnchors=int(isAnchor.sum()),
                                    anchorTieMedianUm=float(tie.residualUm[tie.used].median()),
                                    anchorsClipped=[int(c) for c in tie.cobraId[~tie.used]]))
print(f'wrote {done}')
