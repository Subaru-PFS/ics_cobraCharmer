"""Stage 15: maps that differ between builds A and B judged on the convergence moves; B's profiles
with A's map where B is worse (`recalib.mapselect`).

    ./recipe.sh <config.yaml> stages/s15_select.py

Configuration ``maps.select``::

    select:
      stage: 15_select
      buildA: {stage: 08_mapsA, file: .}
      buildB: {stage: 10_mapsB, file: .}
      convergenceA: {stage: 13_convA, file: moves.parquet}   # or a moves.csv
      convergenceB: {stage: 14_convB, file: moves.parquet}
      margin: 0.005
      minMoves: 30

Writes compare.csv (map by map, A against B), selectByConv.csv (the maps that differ: keepB),
profiles.npz and report.csv (B, with A's maps taken, reasons 'convergence moves: A kept').
"""
import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer.recalib import layout, mapselect

cfg = layout.loadConfig(sys.argv[1])
scfg = cfg['maps']['select']
stage = layout.Stage(layout.stageDir(cfg, scfg['stage']))


def readMoves(spec):
    path = layout.resolveInput(cfg, spec)
    return pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)


stage.open()
a = mapselect.loadBuild(layout.resolveInput(cfg, scfg['buildA']))
b = mapselect.loadBuild(layout.resolveInput(cfg, scfg['buildB']))
cmp = mapselect.compare(a, b)
stage.writeCsv('compare.csv', cmp.reset_index())
print(f'maps identical: {cmp.same.sum()} of {len(cmp)}; changed {(~cmp.same).sum()} on '
      f'{cmp[~cmp.same].index.get_level_values(0).nunique()} cobras')
margin, minMoves = float(scfg.get('margin', mapselect.MARGIN)), int(scfg.get('minMoves', mapselect.MIN_MOVES))
st = mapselect.selectByConvergence(cmp, readMoves(scfg['convergenceA']), readMoves(scfg['convergenceB']),
                                   margin=margin, minMoves=minMoves)
stage.writeCsv('selectByConv.csv', st.reset_index())
enough = st.sizeA.fillna(0) >= minMoves
print(f'{len(st)} changed maps; with >= {minMoves} moves: {enough.sum()}; B kept {st.keepB.sum()}, '
      f'A taken {(~st.keepB).sum()}')
profiles, report = mapselect.merge(a, b, st)
np.savez(stage.path('profiles.npz'), **profiles)
stage.writeCsv('report.csv', report.reset_index())
print('accepted per map:', report.groupby(['axis', 'direction']).ok.sum().to_dict())
print('->', stage.finish(cfg, extra=dict(changed=int((~cmp.same).sum()), keptB=int(st.keepB.sum()),
                                         takenA=int((~st.keepB).sum()), margin=margin, minMoves=minMoves)))
