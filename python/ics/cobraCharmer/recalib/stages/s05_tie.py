"""Stage 5: motor-map scans in the anchors' reference frame.

    ./recipe.sh <config.yaml> stages/s05_tie.py

Configuration::

    tie:
      xml: <path>                      # model the reference scans are identified with
      thetaRuns: [20260910_003, ...]   # reference theta scans
      phiRuns: [20260910_011]          # reference phi scans

    acceptPartialArc: [49]             # optional: theta fits of these cobras kept on a partial arc

Writes ``05_tie/``:

- the reference scans re-identified on spots tied by each frame's anchor similarity
  (`recalib.anchortie.tiedSpots`): thetaFits.csv, thetaStops.csv, phiFits.csv, phiStops.csv,
  thetaFrames.csv.gz, phiFrames.csv.gz, frameTransforms.csv;
- anchorTrack.csv: every anchor's nearest spot in every frame of every scan of 03_rebuildBase
  (`recalib.anchortie.anchorTrack`), untied.
"""
import sys

import pandas as pd

from ics.cobraCharmer.motormaps import pipeline, rebuild, scans
from ics.cobraCharmer.recalib import anchortie, layout, overrides, source, transform

cfg = layout.loadConfig(sys.argv[1])
tcfg = cfg['tie']
layout.checkEnvironment(cfg)
positions = layout.requireComplete(layout.stageDir(cfg, '02_positions'))
pixels = layout.requireComplete(layout.pixelsDir(cfg))
anchorsDir = layout.requireComplete(layout.stageDir(cfg, '04_anchors'))
baseRuns = pd.read_csv(layout.requireComplete(layout.stageDir(cfg, cfg['rebuild']['base']['stage'])) / 'scans.csv').run
stage = layout.Stage(layout.stageDir(cfg, '05_tie'))
stage.open()
if any(stage.partial.iterdir()):
    raise RuntimeError(f'{stage.partial} is not empty: this stage does not resume; remove it to restart')

anchors = pd.read_csv(anchorsDir / 'anchorRef.csv')
ref = (anchors.x + 1j * anchors.y).to_numpy()
src = source.PositionsSource(positions, pixels, transform.loadFiducials(cfg['mcsActorPython']))
fiducials = src.fiducialPositions()
xml, design = rebuild.loadModel(layout.resolveInput(cfg, tcfg['xml']))
model = rebuild.Model(design)

log, thetaResults, phiResults = [], [], []
for run in tcfg['thetaRuns']:
    scan = scans.readScan(scans.MCS_ROOT / str(run))
    spots, t = anchortie.tiedSpots(scan, src.spots(scan), ref)
    log.append(t)
    with overrides.partialArcAccepted(cfg.get('acceptPartialArc')):
        r = pipeline.thetaScan(scan, spots, fiducials, model.centres, model.groups, model.goodIds,
                               model.l1 + model.l2)
    thetaResults.append(r)
    print(f'{run}: theta group {r.group}, {r.fits.ok.sum()} ok fits', flush=True)
centres, _ = pipeline.measuredCentres(thetaResults, model.centres)
for run in tcfg['phiRuns']:
    scan = scans.readScan(scans.MCS_ROOT / str(run))
    spots, t = anchortie.tiedSpots(scan, src.spots(scan), ref)
    log.append(t)
    r = pipeline.phiScan(scan, spots, fiducials, centres, model.goodIds, model.l2)
    phiResults.append(r)
    print(f'{run}: phi, {r.fits.ok.sum()} ok fits', flush=True)

transforms = pd.concat(log)
stage.writeCsv('frameTransforms.csv', transforms)
stage.writeCsv('thetaFits.csv', pd.concat([r.fits.assign(run=r.scan.run, group=r.group) for r in thetaResults]))
stage.writeCsv('thetaStops.csv', pd.concat([anchortie.stops(r) for r in thetaResults]))
stage.writeCsv('phiFits.csv', pd.concat([r.fits.assign(run=r.scan.run) for r in phiResults]))
stage.writeCsv('phiStops.csv', pd.concat([anchortie.stops(r) for r in phiResults]))
stage.writeCsv('thetaFrames.csv.gz', pd.concat([r.table.assign(run=r.scan.run) for r in thetaResults]))
stage.writeCsv('phiFrames.csv.gz', pd.concat([r.table.assign(run=r.scan.run) for r in phiResults]))
print(transforms.groupby('run')[['nAnchors', 'rmsUm', 'dxUm', 'dyUm', 'rotUrad', 'scalePpm']].median().round(1)
      .to_string())
print(f'frames without enough anchors: {transforms.rmsUm.isna().sum()} of {len(transforms)}', flush=True)

track = []
for run in baseRuns:
    scan = scans.readScan(scans.MCS_ROOT / str(run))
    spots = src.spots(scan)
    track.append(anchortie.anchorTrack(scan, spots, anchors))
    print(run, spots.frame.nunique(), 'frames', flush=True)
stage.writeCsv('anchorTrack.csv', pd.concat(track))
done = stage.finish(cfg, extra=dict(xml=str(xml), nTrackedRuns=len(baseRuns),
                                    framesWithoutTie=int(transforms.rmsUm.isna().sum()),
                                    acceptPartialArc=[int(c) for c in cfg.get('acceptPartialArc') or []]))
print(f'wrote {done}')
