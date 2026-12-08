"""Stages 13 and 14: two calibration models tested on the goHome convergences of a period
(`recalib.convergence`).

    ./recipe.sh <config.yaml> stages/s13_convergence.py <name>

<name> is an entry of ``maps.convergence``::

    convergence:
      A:                                               # <name>
        stage: 13_convA
        old: <path to the model in use>                # system 'current'
        new: {stage: 11_xmlA, file: ALL.xml}           # system 'new'
        first: '20261001'                              # run directory dates (YYYYMMDD), inclusive
        last: '20261122'
        positions: stage2                              # or movesNpy: fps online positions
        createdBefore: '2026-11-22T18:13:00-10:00'     # optional: only runs that existed then

Writes moves.parquet (run, cobraId, move, axis, direction, system, sent, predicted, ontime, err),
runs.csv (each run: used or why not, and with stage2 the MCS frames of iterations 0 and 1).
"""
import datetime
import pathlib
import sys

import pandas as pd

from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.recalib import convergence, layout

cfg = layout.loadConfig(sys.argv[1])
name = sys.argv[2]
ccfg = cfg['maps']['convergence'][name]
mode = ccfg.get('positions', 'stage2')
if mode not in ('stage2', 'movesNpy'):
    raise ValueError(f'maps.convergence.{name}.positions: stage2 or movesNpy, not {mode}')
stage = layout.Stage(layout.stageDir(cfg, ccfg['stage']))
old = pfiDesign.PFIDesign(layout.resolveInput(cfg, ccfg['old']))
new = pfiDesign.PFIDesign(layout.resolveInput(cfg, ccfg['new']))
if mode == 'stage2':
    pixelsDir = layout.requireComplete(layout.pixelsDir(cfg))
    positionsDir = layout.requireComplete(layout.stageDir(cfg, '02_positions'))

stage.open()
createdBefore = ccfg.get('createdBefore')
if createdBefore is not None:
    createdBefore = datetime.datetime.fromisoformat(str(createdBefore))
    if createdBefore.tzinfo is None:
        raise ValueError(f'maps.convergence.{name}.createdBefore: give a time zone ({createdBefore})')
dirs = convergence.runDirs(str(ccfg['first']), str(ccfg['last']), createdBefore=createdBefore)
print(f'{len(dirs)} runs with moves between {ccfg["first"]} and {ccfg["last"]}', flush=True)
rows, runRows = [], []
for runDir in dirs:
    run = pathlib.Path(runDir).name
    try:
        df = convergence.runMoves(runDir)
    except Exception as e:
        runRows.append(dict(run=run, status=f'unreadable: {type(e).__name__}'))
        continue
    if df.iteration.max() < 2 or not convergence.isGoHome(df):
        runRows.append(dict(run=run, status='not goHome'))
        continue
    positions, frames = None, {}
    if mode == 'stage2':
        positions, frames = convergence.stage2Positions(runDir, df, (0, 1), pixelsDir, positionsDir)
        if frames[0] is None or frames[1] is None:
            runRows.append(dict(run=run, status='frames not identified', frame0=frames[0], frame1=frames[1]))
            continue
    rows += convergence.runErrors(runDir, df, old, new, positions=positions)
    runRows.append(dict(run=run, status='used', frame0=frames.get(0), frame1=frames.get(1)))
    print(run, 'goHome run used', flush=True)
t = pd.DataFrame(rows)
t['err'] = (t.sent - t.predicted) / t.sent
stage.writeParquet('moves.parquet', t)
runTable = pd.DataFrame(runRows)
stage.writeCsv('runs.csv', runTable)
pd.set_option('display.width', 200)
print(convergence.summary(t).round(3).to_string())
print('runs:', t.run.nunique())
done = stage.finish(cfg, extra=dict(convergence=name, positions=mode,
                                    old=str(layout.resolveInput(cfg, ccfg['old'])),
                                    new=str(layout.resolveInput(cfg, ccfg['new'])),
                                    nRuns=int(t.run.nunique()),
                                    runStatus=runTable.status.value_counts().to_dict()))
print('->', done)
