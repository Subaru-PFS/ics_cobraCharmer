"""Stage 8 (and 10): slow motor maps of every working cobra from the rebuild's frame tables.

    ./recipe.sh <config.yaml> stages/s08_maps.py <name>

<name> is an entry of ``maps.builds``::

    maps:
      latestSession: '2026-09-06'     # a map whose latest session differs is flagged 'stale reference'
      workers: 8
      medianOutsideSpan: [49]         # optional: outside the measured span, these cobras' median speed
      builds:
        A:                            # <name>
          stage: 08_mapsA
          model: {stage: 06_geometry, file: geometry.xml}    # or a path
          rebuild: {stage: 07_rebuildFinal, file: .}         # scans.csv and tables/<run>.csv.gz
          recovered: {stage: 09_recover, file: tables}       # optional: more frame tables
          cobraIds: []                                       # optional: these only (default all working)

Moves of every frame table (`recalib.mapdata`), `recalib.mapbuild.buildCobra` on every working cobra
of the model.  Writes profiles.npz (cobraIds, and per axis_direction the accepted steps-per-degree
profile, NaN where the model's map is kept) and report.csv.

Outside the span its moves measure, a map takes the level of its edge bins; for a cobra of
``medianOutsideSpan`` (a range it cannot sweep, theta blocked by a neighbour) it takes the median of
the measured bins instead, the edge bins being those where the cobra meets the obstruction.
"""
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.recalib import layout, mapbuild, mapdata

cfg = layout.loadConfig(sys.argv[1])
name = sys.argv[2]
mcfg = cfg['maps']
bcfg = mcfg['builds'][name]
expectedLatest = str(mcfg.get('latestSession', mapbuild.LATEST))
stage = layout.Stage(layout.stageDir(cfg, bcfg['stage']))

model = pfiDesign.PFIDesign(layout.resolveInput(cfg, bcfg['model']))
rebuildDir = layout.resolveInput(cfg, bcfg['rebuild'])
recovered = layout.resolveInput(cfg, bcfg['recovered']) if bcfg.get('recovered') else None
ok = (model.status & model.COBRA_OK_MASK) > 0
cobraIds = [int(c) for c in bcfg.get('cobraIds') or []] or list(np.arange(1, model.nCobras + 1)[ok])
medianOutside = {int(c) for c in mcfg.get('medianOutsideSpan') or []}
byCobra = {}


def work(cid):
    m = byCobra.get(cid)
    if m is None:
        return cid, {}, [dict(cobraId=cid, axis=a, direction=d, nMoves=0, ok=False, reasons='no data',
                              flags='') for a in mapbuild.AXES for d in mapbuild.DIRECTIONS]
    maps, report, fits = mapbuild.buildCobra(model, cid, m, expectedLatest=expectedLatest)
    if cid in medianOutside:
        for key, s in maps.items():
            if s is not None:
                maps[key] = mapbuild.medianOutsideSpan(s, fits[key]['span'])
    return cid, maps, report


if __name__ == '__main__':
    stage.open()
    t0 = time.time()
    axes = mapdata.runAxes(pd.read_csv(rebuildDir / 'scans.csv'))
    frames = mapdata.loadFrames([rebuildDir / 'tables'] + ([recovered] if recovered else []),
                                cobraIds=set(cobraIds))
    endAngle, fallback = mapbuild.endAngles(model, frames, axes, cobraIds)
    print('end angle from the model range:', {a: len(c) for a, c in fallback.items()}, flush=True)
    moves = mapdata.scanMoves(frames, axes, endAngle=endAngle)
    del frames
    print(f'{len(moves)} moves of {moves.cobraId.nunique()} cobras from {moves.run.nunique()} scans in '
          f'{time.time() - t0:.0f} s; sessions {sorted(moves.session.unique())}', flush=True)
    byCobra.update({c: g for c, g in moves.groupby('cobraId')})
    profiles = {f'{a}_{d}': np.full((len(cobraIds), model.motorMapSteps), np.nan)
                for a in mapbuild.AXES for d in mapbuild.DIRECTIONS}
    index = {c: i for i, c in enumerate(cobraIds)}
    reports = []
    with mp.get_context('fork').Pool(int(mcfg.get('workers', 8))) as pool:
        for k, (cid, maps, report) in enumerate(pool.imap_unordered(work, cobraIds, chunksize=4)):
            for (a, d), s in maps.items():
                if s is not None:
                    profiles[f'{a}_{d}'][index[cid]] = s
            reports += report
            if k % 200 == 0:
                print(f'{k}/{len(cobraIds)} cobras, {time.time() - t0:.0f} s', flush=True)
    np.savez(stage.path('profiles.npz'), cobraIds=np.array(cobraIds), **profiles)
    r = pd.DataFrame(reports).sort_values(['cobraId', 'axis', 'direction'])
    stage.writeCsv('report.csv', r)
    summary = r.groupby(['axis', 'direction']).agg(n=('ok', 'size'), accepted=('ok', 'sum'),
                                                   perMove=('perMove', 'median'),
                                                   perMoveCurrent=('perMoveCurrent', 'median'))
    print(summary.round(3).to_string())
    accepted = {f'{a}_{d}': int(n) for (a, d), n in summary.accepted.items()}
    done = stage.finish(cfg, extra=dict(build=name, nCobras=len(cobraIds), nMoves=len(moves),
                                        sessions=[str(s) for s in sorted(moves.session.unique())],
                                        accepted=accepted, medianOutsideSpan=sorted(medianOutside)))
    print(f'done in {time.time() - t0:.0f} s -> {done}')
