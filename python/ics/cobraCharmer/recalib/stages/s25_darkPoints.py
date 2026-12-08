"""Stage 25: hidden-fibre points of every crossing pair with an anchor tie, in the XML frame through that tie.

    ./recipe.sh <config.yaml> stages/s25_darkPoints.py

Reads nights.csv of stage 23 (``dots.inputs.nights``) and the crossing data of stage 22
(``dots.inputs.crossings``).  Writes ``25_darkPoints/darkPoints.csv.gz``: cobraId, iteration, visit, x, y
(mm, XML frame).
"""

import sys

import pandas as pd

from ics.cobraCharmer.recalib import crossing, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
dataDir = stageInputs.resolve(cfg, 'dots', 'crossings', {'stage': '22_crossings', 'file': '.'})
nightsCsv = stageInputs.resolve(cfg, 'dots', 'nights', {'stage': '23_dotNights', 'file': 'nights.csv'})
stage = layout.Stage(layout.stageDir(cfg, '25_darkPoints'))
stage.open()
dark = crossing.darkPointsOfPairs(dataDir, pd.read_csv(nightsCsv), log=lambda s: print(s, flush=True))
stage.writeCsv('darkPoints.csv.gz', dark)
out = stage.finish(cfg, extra=dict(crossings=str(dataDir), nights=str(nightsCsv), nPoints=len(dark)))
print(f'wrote {out}: {len(dark)} dark points')
