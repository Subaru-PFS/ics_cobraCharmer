"""Stage 23: per crossing pair (a phi crossing followed by a theta crossing), the dot centres and the
similarities carrying the nominal dots and the anchors onto them.

    ./recipe.sh <config.yaml> stages/s23_dotNights.py

Pairs issued from ``dots.crossings.since`` (`recalib.crossing.crossingPairs`, `nightTies`).  Reads the
crossing data of stage 22 (``dots.inputs.crossings``), the nominal dot file ``dots.nominal`` and the
anchor reference ``dots.anchorRef``.  Writes ``23_dotNights/``: rims.csv.gz, centres.csv.gz, nights.csv.
"""

import sys

import pandas as pd

from ics.cobraCharmer.recalib import crossing, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
dcfg, ccfg = cfg['dots'], cfg['dots']['crossings']
dataDir = stageInputs.resolve(cfg, 'dots', 'crossings', {'stage': '22_crossings', 'file': '.'})
stage = layout.Stage(layout.stageDir(cfg, '23_dotNights'))
stage.open()
visits = pd.read_csv(dataDir / 'visits.csv', parse_dates=['issued_at'])
visits = visits[[crossing.has(dataDir, v) for v in visits.visit]]
pairs = crossing.crossingPairs(visits, str(ccfg['since']), pd.Timedelta(hours=ccfg['pairMaxGapHours']))
dots = pd.read_csv(layout.resolveInput(cfg, dcfg['nominal'])).set_index('spotId')
anchors = pd.read_csv(layout.resolveInput(cfg, dcfg['anchorRef'])).set_index('cobraId')
rims, centres, nights = crossing.nightTies(
    dataDir,
    pairs,
    dots.x + 1j * dots.y,
    anchors.x + 1j * anchors.y,
    ccfg['minRims'],
    ccfg['minDotPoints'],
    ccfg['dotClipMm'],
    ccfg['anchorClipMm'],
    log=lambda s: print(s, flush=True),
)
stage.writeCsv('rims.csv.gz', rims)
stage.writeCsv('centres.csv.gz', centres)
stage.writeCsv('nights.csv', nights)
out = stage.finish(cfg, extra=dict(crossings=str(dataDir), nPairs=len(pairs), nights=nights.night.tolist()))
print(f'wrote {out}: {len(nights)} pairs')
