"""Stage 27: the black-dot file: the stage 24 file moved to each dot's edge-fit centre (stage 26) where the
fit has at least ``dots.file.minEdgePoints`` dim or dark points, a finite uncertainty and a move under
``dots.file.maxMoveUm``; else unchanged.  Radii unchanged.

    ./recipe.sh <config.yaml> stages/s27_dotFile.py

Writes ``27_dotFile/<dots.file.name>`` and edgeProvenance.csv (per dot: source edge or frame, offsets).
"""

import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer.recalib import dotedge, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
fcfg = cfg['dots']['file']
dotCsv = stageInputs.resolve(cfg, 'dots', 'dotFrame', {'stage': '24_dotFrame', 'file': 'dotFrame.csv'})
edgeCsv = stageInputs.resolve(cfg, 'dots', 'edgeFleet', {'stage': '26_dotEdge', 'file': 'edgeFleet.csv'})
stage = layout.Stage(layout.stageDir(cfg, '27_dotFile'))
stage.open()
out, prov = dotedge.edgeFile(
    pd.read_csv(dotCsv).set_index('spotId'),
    pd.read_csv(edgeCsv).set_index('cobraId'),
    fcfg['minEdgePoints'],
    fcfg['maxMoveUm'],
)
stage.writeCsv(fcfg['name'], out)
prov.to_csv(stage.path('edgeProvenance.csv'))
good = prov.source == 'edge'
m = np.hypot(prov.offsetXUm, prov.offsetYUm)[good]
summary = dict(
    edge=int(good.sum()),
    frame=int((~good).sum()),
    moveP50Um=float(m.median()),
    moveP90Um=float(m.quantile(0.9)),
    moveMaxUm=float(m.max()),
)
done = stage.finish(cfg, extra=dict(dotFrame=str(dotCsv), edgeFleet=str(edgeCsv), **summary))
print(f'wrote {done / fcfg["name"]}: {summary}')
