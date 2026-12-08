"""Stage 21: median peak of the cobra spots of every frame, to normalise brightness across exposure times.

    ./recipe.sh <config.yaml> stages/s21_framePeak.py

Reads the spots of stage 20 (``dots.inputs.spots`` overrides it); writes ``21_framePeak/framePeak.csv``
(mcs_frame_id, framePeak).
"""

import sys

from ics.cobraCharmer.recalib import dotspots, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
spotsDir = stageInputs.resolve(cfg, 'dots', 'spots', {'stage': '20_dotSpots', 'file': '.'})
stage = layout.Stage(layout.stageDir(cfg, '21_framePeak'))
stage.open()
m = dotspots.framePeaks(spotsDir)
stage.writeCsv('framePeak.csv', m.reset_index())
out = stage.finish(cfg, extra=dict(spots=str(spotsDir), nFrames=len(m)))
print(f'wrote {out}: {len(m)} frames; framePeak quantiles', m.quantile([0.05, 0.5, 0.95]).round(0).to_dict())
