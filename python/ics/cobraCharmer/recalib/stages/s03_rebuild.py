"""Stage 3 (and 6): the motor-map rebuild of every scan of a period, on stage 2 positions.

    ./recipe.sh <config.yaml> stages/s03_rebuild.py <name>

<name> is an entry of the configuration's ``rebuild`` section::

    rebuild:
      base:                            # <name>
        stage: 03_rebuildBase          # output directory in the run
        xml: <path> | {stage: NN_x, file: f.xml}   # model the scans are identified with
        since: 2026-01-01              # HST dates, scans.findScans
        until: 2026-11-20

    acceptPartialArc: [49]             # optional: theta fits of these cobras kept on a partial arc

`ics.cobraCharmer.motormaps.rebuild.rebuild` with `recalib.source.PositionsSource`.  Writes the
rebuild's tables (scans, thetaFits, phiFits, maps, speeds, agreement, status, onTimes), every scan's
frame table (tables/<run>.csv.gz), the angle bins it stacks per observing run (bins.csv.gz), the
stack of all runs together (mapsAll.csv), each run's maps against it (sessionAgreement.csv) and the
model with the all-runs maps (candidate.xml).
"""
import logging
import sys

import pandas as pd

from ics.cobraCharmer.motormaps import maps, rebuild, scans
from ics.cobraCharmer.recalib import layout, overrides, source, transform

cfg = layout.loadConfig(sys.argv[1])
name = sys.argv[2]
rcfg = cfg['rebuild'][name]
layout.checkEnvironment(cfg)
positions = layout.requireComplete(layout.stageDir(cfg, '02_positions'))
pixels = layout.requireComplete(layout.pixelsDir(cfg))
stage = layout.Stage(layout.stageDir(cfg, rcfg['stage']))
ALL = 'all'
"""observing label of the all-runs stack."""

logging.basicConfig(level=logging.WARNING, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('motormaps')
log.setLevel(logging.INFO)

stage.open()
if any(stage.partial.iterdir()):
    raise RuntimeError(f'{stage.partial} is not empty: this stage does not resume; remove it to restart')
xmlPath = layout.resolveInput(cfg, rcfg['xml'])
scanList = scans.findScans(rebuild.parseDate(str(rcfg['since'])), rebuild.parseDate(str(rcfg['until'])),
                           root=scans.MCS_ROOT)
log.info(f'{len(scanList)} scans: {[s.run for s in scanList]}')
xml, design = rebuild.loadModel(xmlPath)
log.info(f'model {xml}')
model = rebuild.Model(design)
src = source.PositionsSource(positions, pixels, transform.loadFiducials(cfg['mcsActorPython']))

# keep every scan's frame table and every bin table the rebuild stacks
captured = []
stackPerRun, movesOf = maps.stack, rebuild.scanMoves


def capturingStack(bins):
    captured.append(bins.copy())
    return stackPerRun(bins)


def savingMoves(result):
    stage.writeCsv(f'tables/{result.scan.run}.csv.gz', result.table)
    return movesOf(result)


maps.stack, rebuild.scanMoves = capturingStack, savingMoves
partialArc = [int(c) for c in cfg.get('acceptPartialArc') or []]
try:
    with overrides.partialArcAccepted(partialArc):
        out = rebuild.rebuild(scanList, src, model, log=log)
finally:
    maps.stack, rebuild.scanMoves = stackPerRun, movesOf

for key, df in out.items():
    stage.writeCsv(f'{key}.csv', df)
bins = pd.concat(captured, ignore_index=True)
stage.writeCsv('bins.csv.gz', bins)
allMaps = pd.concat([maps.stack(g).assign(axis=axis, observing=ALL) for axis, g in bins.groupby('axis')],
                    ignore_index=True)
stage.writeCsv('mapsAll.csv', allMaps)
key = ['axis', 'cobraId', 'direction', 'bin']
cmp = out['maps'].merge(allMaps[key + ['speed']], on=key, suffixes=('', 'All'))
cmp['ratio'] = cmp.speed / cmp.speedAll
agreement = cmp.groupby(['observing', 'axis', 'direction']).ratio.describe(percentiles=[0.1, 0.5, 0.9]).reset_index()
stage.writeCsv('sessionAgreement.csv', agreement)
rebuild.candidate(model, allMaps, ALL).createCalibrationFile(stage.path('candidate.xml'),
                                                             name=f'slow maps of all scans from {xml.name}')
refused = pd.DataFrame([dict(frame=f, **i) for f, i in src.frameInfo.items() if i.get('refused')])
stage.writeCsv('refusedFrames.csv', refused if len(refused) else pd.DataFrame(columns=['frame', 'refused']))
done = stage.finish(cfg, extra=dict(rebuild=name, xml=str(xml), nScans=len(scanList),
                                    scans=[s.run for s in scanList], nRefusedFrames=len(refused),
                                    acceptPartialArc=partialArc))
print(f'wrote {done}')
