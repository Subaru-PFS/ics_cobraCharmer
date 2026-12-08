"""Stage 4: thetaPhiScan / cobraHome pfsConfigs with stage 2 positions, and the anchors' reference.

    ./recipe.sh <config.yaml> stages/s04_anchors.py

Configuration::

    anchors:
      cobraIds: [47, 173, ...]        # cobras that never move, the frame every scan is tied to
      referenceVisit: 150025          # their positions in this visit are the reference
    scanConfigs:
      designs: ['thetaPhiScan%', 'cobraHome']    # pfs_design names (SQL LIKE)
      rawGlob: /data/raw/2026-*/pfsConfig/pfsConfig-0x*-*.fits
      untilDay: 2026-11-18          # last /data/raw day directory read (optional)

Writes ``04_anchors/``:

- scanConfigs.csv.gz: visit, design, day, cobraId, fiberId, x, y (stage 2, mm), theta, phi (deg),
  command, fiberStatus, xOnline, yOnline (the pfsConfig's pfiCenter): one row per cobra of every
  pfsConfig whose positions could be recomputed (`recalib.scanconfigs.recompute`); a pfsConfig whose
  content repeats an earlier one is kept once;
- configsCheck.csv: per pfsConfig, the frame it was recomputed from or why not;
- anchorRef.csv: cobraId, x, y (mm) of the anchors in the reference visit.
"""
import multiprocessing
import pathlib
import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer.recalib import layout, scanconfigs

cfg = layout.loadConfig(sys.argv[1])
layout.checkEnvironment(cfg)
positions = layout.requireComplete(layout.stageDir(cfg, '02_positions'))
pixels = layout.requireComplete(layout.pixelsDir(cfg))
stage = layout.Stage(layout.stageDir(cfg, '04_anchors'))


def visitFrame(visit):
    sp = pixels / 'visits' / f'{visit}_spots.parquet'
    pp = positions / 'visits' / f'{visit}_spots.parquet'
    if not sp.exists():
        return None, None
    spots = pd.read_parquet(sp, columns=['mcs_frame_id', 'spot_id', 'cobra_id', 'xPfiOpdb', 'yPfiOpdb'])
    if pp.exists():
        spots = spots.merge(pd.read_parquet(pp, columns=['mcs_frame_id', 'spot_id', 'xPfi', 'yPfi']),
                            on=['mcs_frame_id', 'spot_id'], how='left')
    else:
        spots['xPfi'] = spots['yPfi'] = np.nan
    frames = pd.read_parquet(positions / 'visits' / f'{visit}_frames.parquet', columns=['mcs_frame_id', 'status'])
    return scanconfigs.lastFrame(spots, frames)


def work(item):
    visit, path, design = item
    config = scanconfigs.readConfig(path)
    key = (np.nan_to_num(config[['x', 'y']].to_numpy()).round(7).tobytes(),
           np.nan_to_num(config.theta.to_numpy()).round(7).tobytes())
    frame, cobras = visitFrame(visit)
    out, check = scanconfigs.recompute(config, [(visit, frame, cobras)])
    check.update(visit=visit, design=design, path=path, reason=None if out is not None else
                 ('no MCS frame with matched cobras' if cobras is None else 'pfiCenter is not the last frame'))
    if out is not None:
        out = out.assign(visit=visit, design=design, day=pathlib.Path(path).parent.parent.name)
    return visit, key, out, check


if __name__ == '__main__':
    stage.open()
    sc = cfg['scanConfigs']
    design = scanconfigs.designVisits(layout.opdbQuery(cfg), sc['designs'])
    files = scanconfigs.configFiles(sc['rawGlob'], set(design.index))
    if sc.get('untilDay'):
        files = {v: f for v, f in files.items() if pathlib.Path(f).parent.parent.name <= str(sc['untilDay'])}
    print(f'{len(design)} visits with such a design, {len(files)} pfsConfig files', flush=True)
    items = [(v, files[v], design[v]) for v in sorted(files)]
    with multiprocessing.get_context('spawn').Pool(int(sc.get('workers', 8))) as pool:
        results = pool.map(work, items)
    tables, checks, seen = [], [], set()
    for visit, key, out, check in results:                      # in visit order
        if out is not None and key in seen:
            check['reason'] = 'same content as an earlier pfsConfig'
            out = None
        if out is not None:
            seen.add(key)
            tables.append(out)
        checks.append(check)
    columns = ['visit', 'design', 'day', 'cobraId', 'fiberId', 'x', 'y', 'theta', 'phi', 'command', 'fiberStatus',
               'xOnline', 'yOnline']
    table = pd.concat(tables, ignore_index=True)[columns]
    checks = pd.DataFrame(checks)
    stage.writeCsv('scanConfigs.csv.gz', table)
    stage.writeCsv('configsCheck.csv', checks)

    acfg = cfg['anchors']
    ref = table[(table.visit == int(acfg['referenceVisit'])) & table.cobraId.isin(acfg['cobraIds'])]
    ref = ref.dropna(subset=['x', 'y'])[['cobraId', 'x', 'y']]
    missing = sorted(set(acfg['cobraIds']) - set(ref.cobraId))
    if missing:
        raise RuntimeError(f'anchors without a position in visit {acfg["referenceVisit"]}: {missing}')
    stage.writeCsv('anchorRef.csv', ref)
    kept = checks.reason.isna()
    print(f'{kept.sum()} pfsConfigs kept; not kept: {checks[~kept].reason.value_counts().to_dict()}')
    print(checks[~kept & (checks.reason != "same content as an earlier pfsConfig")][['visit', 'design', 'reason']]
          .to_string(index=False))
    done = stage.finish(cfg, extra=dict(nConfigs=int(kept.sum()), nAnchors=len(ref),
                                        notKept=checks[~kept].reason.value_counts().to_dict()))
    print(f'wrote {done}')
