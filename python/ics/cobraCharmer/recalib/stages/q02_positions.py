"""QA of stage 2, read only: prints why frames were not refitted, the fiducial residuals per month, and
the agreement with the positions opdb stored online, per online pfs_utils/instdata and night.

    ./recipe.sh <config.yaml> stages/q02_positions.py

Where mcs ran a transform equivalent to the configured one, opdbDiffMedianUm is ~0.01 um (float32
storage); elsewhere it measures the change of model.
"""
import sys

import pandas as pd

from ics.cobraCharmer.recalib import layout

cfg = layout.loadConfig(sys.argv[1])
pos = layout.requireComplete(layout.stageDir(cfg, '02_positions'))
pix = layout.requireComplete(layout.pixelsDir(cfg))
frames = pd.read_parquet(pos / 'frames.parquet')
meta = pd.concat([pd.read_parquet(f, columns=['mcs_frame_id', 'taken_in_hst_at', 'version_pfs_utils', 'version_instdata'])
                  for f in sorted((pix / 'visits').glob('*_frames.parquet'))], ignore_index=True)
f = frames.merge(meta, on='mcs_frame_id', how='left')
f['month'] = pd.to_datetime(f.taken_in_hst_at).dt.strftime('%Y-%m')
f['night'] = (pd.to_datetime(f.taken_in_hst_at) - pd.Timedelta(hours=12)).dt.date
pd.set_option('display.width', 220)
pd.set_option('display.max_rows', 200)

print(f'{len(f)} frames, {(f.status == "ok").sum()} refitted')
print('\nnot refitted:')
print(f[f.status != 'ok'].status.str.slice(0, 80).value_counts().to_string())

ok = f[f.status == 'ok']
print('\nper month: frames, fiducials matched (median), fiducial residual median / rms (um, median over frames)')
print(ok.groupby('month').agg(frames=('mcs_frame_id', 'size'), nGood=('nGood', 'median'),
                              fidMedianUm=('fidMedianUm', 'median'), fidRmsUm=('fidRmsUm', 'median'),
                              fidRmsP90=('fidRmsUm', lambda x: x.quantile(0.9))).round(1).to_string())

print('\nagreement with opdb (median over frames of the per-frame median, um), per online pfs_utils and instdata:')
print(ok.groupby(['version_pfs_utils', 'version_instdata'], dropna=False)
      .agg(frames=('mcs_frame_id', 'size'), first=('night', 'min'), last=('night', 'max'),
           opdbDiffMedianUm=('opdbDiffMedianUm', 'median'), worstFrameUm=('opdbDiffMedianUm', 'max'))
      .round(3).to_string())

print('\nlast 10 nights: frames reproduced to < 0.1 um / all frames')
recent = ok[ok.night >= sorted(ok.night.unique())[-10]]
print(recent.groupby('night').apply(lambda g: f'{(g.opdbDiffMedianUm < 0.1).sum()} / {len(g)}',
                                    include_groups=False).to_string())
