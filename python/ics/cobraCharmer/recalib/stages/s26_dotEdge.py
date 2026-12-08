"""Stage 26: the edge fit of every dot (`recalib.dotedge.fleet`), started from the stage 24 dot file.

    ./recipe.sh <config.yaml> stages/s26_dotEdge.py

Reads the spots of stage 20, framePeak.csv of stage 21, dotFrame.csv of stage 24 and darkPoints.csv.gz of
stage 25 (``dots.inputs.{spots,framePeak,dotFrame,darkPoints}`` override them).  Writes
``26_dotEdge/edgeFleet.csv``.
"""

import sys

import pandas as pd

from ics.cobraCharmer.recalib import dotedge, dotspots, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
ecfg = cfg['dots']['edge']
spotsDir = stageInputs.resolve(cfg, 'dots', 'spots', {'stage': '20_dotSpots', 'file': '.'})
peakCsv = stageInputs.resolve(cfg, 'dots', 'framePeak', {'stage': '21_framePeak', 'file': 'framePeak.csv'})
dotCsv = stageInputs.resolve(cfg, 'dots', 'dotFrame', {'stage': '24_dotFrame', 'file': 'dotFrame.csv'})
darkCsv = stageInputs.resolve(
    cfg, 'dots', 'darkPoints', {'stage': '25_darkPoints', 'file': 'darkPoints.csv.gz'}
)

if __name__ == '__main__':
    stage = layout.Stage(layout.stageDir(cfg, '26_dotEdge'))
    stage.open()
    spots = dotspots.readSpots(spotsDir, ['mcs_frame_id', 'cobra_id', 'xXml', 'yXml', 'peakvalue'])
    peak = pd.read_csv(peakCsv).set_index('mcs_frame_id').framePeak
    out = dotedge.fleet(
        spots,
        peak,
        pd.read_csv(dotCsv).set_index('spotId'),
        pd.read_csv(darkCsv),
        ecfg['nearMm'],
        ecfg['farMm'],
        ecfg['darkMm'],
        ecfg['radiiDots'],
        ecfg['seed'],
        int(cfg['dots'].get('workers', 8)),
        log=lambda s: print(s, flush=True),
    )
    out.to_csv(stage.path('edgeFleet.csv'))
    print(out.describe().round(1).to_string())
    done = stage.finish(
        cfg,
        extra=dict(
            spots=str(spotsDir),
            framePeak=str(peakCsv),
            dotFrame=str(dotCsv),
            darkPoints=str(darkCsv),
            rIn=float(out.rIn.iloc[0]),
            rOut=float(out.rOut.iloc[0]),
        ),
    )
    print(f'wrote {done}')
