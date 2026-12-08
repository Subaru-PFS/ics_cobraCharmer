"""Stage 22: every phi / theta crossing visit of the snapshot: spots and cobra matches in PFI mm.

    ./recipe.sh <config.yaml> stages/s22_crossings.py

Visits of the iic sequence types ``dots.crossings.sequenceTypes`` (opdb, read only), with their pointing;
positions from stage 2, cobra identities from the stage 1 snapshot (`recalib.crossing.visitData`).  Writes
``22_crossings/visits.csv`` (sequence_type, visit, issued_at, altitude, insrot, hasData) and
``visits/<visit>_{spots,match}.parquet`` for the visits with data.
"""

import sys

from ics.cobraCharmer.recalib import crossing, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
ccfg = cfg['dots']['crossings']
positionsDir = stageInputs.positions(cfg, 'dots')
pixelsDir = stageInputs.pixels(cfg, 'dots')
stage = layout.Stage(layout.stageDir(cfg, '22_crossings'))
stage.open()
visits = crossing.crossingVisits(layout.opdbQuery(cfg), ccfg['sequenceTypes'])
has = []
for v in visits.visit:
    v = int(v)
    if stage.has(f'visits/{v}_match.parquet'):
        has.append(True)
        continue
    spots, match = crossing.visitData(positionsDir, pixelsDir, v)
    has.append(spots is not None)
    if spots is not None:
        stage.writeParquet(f'visits/{v}_spots.parquet', spots)
        stage.writeParquet(f'visits/{v}_match.parquet', match)
        print(v, len(spots), 'spots', match.frame.nunique(), 'frames', flush=True)
visits['hasData'] = has
stage.writeCsv('visits.csv', visits)
out = stage.finish(
    cfg,
    extra=dict(
        positions=str(positionsDir), pixels=str(pixelsDir), nVisits=len(visits), nWithData=int(sum(has))
    ),
)
print(f'wrote {out}: {sum(has)} of {len(visits)} crossing visits with data')
