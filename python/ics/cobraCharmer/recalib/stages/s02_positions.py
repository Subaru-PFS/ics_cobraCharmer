"""Stage 2: every spot of the pixel snapshot in PFI mm, each frame's transform refitted on its fiducials.

    ./recipe.sh <config.yaml> stages/s02_positions.py [visit ...]

With visits given, runs only those, into ``<run>/02_positions.test/`` (a scratch directory, removed
and rewritten each time) and prints each frame's result.  Otherwise writes
``<dataRoot>/runs/<run.name>/02_positions/``:

- ``visits/<visit>_spots.parquet``: mcs_frame_id, spot_id, xPfi, yPfi (mm), fiducialId,
  fiducialDistUm (`recalib.transform.refit`), in the row order of the pixel snapshot;
- ``visits/<visit>_frames.parquet``: one row per frame, status ('ok' or why not refitted), the
  fit's `refit` info, and opdbDiffMedianUm / opdbDiffP90Um / opdbDiffN: distance between the new
  and the online (opdb) positions of the spots matched online;
- ``frames.parquet``: all frames; ``fingerprint.npy`` (`recalib.transform.fingerprint`).

Each frame's boresight is the one opdb stored with it (``run.boresight: opdb``: the one mcs used
then, which follows the boresight's measured history) or instdata's ``mcsBoresight`` for every frame
(``instdata``, the default, as mcs would now).  The manifest records pfs_utils and instdata (git
state), the mcs settings, the fiducial table and boresight used.  Resumable like stage 1.

With ``run.positions: opdbTransform``, each frame's spots go through the transform opdb stored for
it instead (`recalib.transform.stored`, the online fiducial matches as fiducialId), and a frame is
refused unless it reproduces the online positions within GUARD_UM: the positions the calibration was
built from before this recipe, to check the recipe against.
"""
import hashlib
import multiprocessing
import pathlib
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd

from ics.cobraCharmer.recalib import layout, transform

cfg = layout.loadConfig(sys.argv[1])
testVisits = [int(v) for v in sys.argv[2:]]
layout.checkEnvironment(cfg)
pixelsDir = layout.requireComplete(layout.pixelsDir(cfg)) if not testVisits else layout.pixelsDir(cfg)
pixelsDir = pixelsDir if pixelsDir.exists() else pixelsDir.with_name(pixelsDir.name + '.partial')
camera = cfg['run'].get('camera', 'canon_50m')
boresightSource = cfg['run'].get('boresight', 'instdata')
if boresightSource not in ('instdata', 'opdb'):
    raise ValueError(f'run.boresight: instdata or opdb, not {boresightSource}')
mode = cfg['run'].get('positions', 'refit')
if mode not in ('refit', 'opdbTransform'):
    raise ValueError(f'run.positions: refit or opdbTransform, not {mode}')
GUARD_UM = 0.1
"""opdbTransform: largest opdbDiffMedianUm of a frame that is kept."""
outName = '02_positions.test' if testVisits else '02_positions'
stage = layout.Stage(layout.stageDir(cfg, outName))
_state = {}


def setup():
    if not _state:
        _state['fids'] = transform.loadFiducials(cfg['mcsActorPython'])
        _state['settings'] = transform.mcsSettings()
    return _state['fids'], _state['settings']


def visitPositions(visit):
    """(frames, spots) of one visit; spots None when the visit has none."""
    fids, settings = setup()
    frames = pd.read_parquet(pixelsDir / 'visits' / f'{visit}_frames.parquet')
    sp = pixelsDir / 'visits' / f'{visit}_spots.parquet'
    if not sp.exists():
        return frames[['mcs_frame_id']].assign(status='no spots'), None
    spots = pd.read_parquet(sp, columns=['mcs_frame_id', 'spot_id', 'mcs_center_x_pix', 'mcs_center_y_pix',
                                         'xPfiOpdb', 'yPfiOpdb', 'fiducial_fiber_id'])
    rows, out = [], []
    byFrame = spots.groupby('mcs_frame_id', sort=False)
    for fr in frames.itertuples():
        row = dict(mcs_frame_id=fr.mcs_frame_id, status='ok')
        if fr.mcs_frame_id not in byFrame.groups:
            row['status'] = 'no spots'
        elif fr.camera_name is not None and fr.camera_name != camera:
            row['status'] = f'camera {fr.camera_name}'
        elif not (np.isfinite(fr.altitude) and np.isfinite(fr.insrot)):
            row['status'] = 'no altitude/insrot'
        elif (boresightSource == 'opdb' or mode == 'opdbTransform') and not np.isfinite(fr.opdb_boresight_x_pix):
            row['status'] = 'no boresight in opdb'
        if row['status'] != 'ok':
            rows.append(row)
            continue
        s = byFrame.get_group(fr.mcs_frame_id)
        pix = s[['spot_id', 'mcs_center_x_pix', 'mcs_center_y_pix']].reset_index(drop=True)
        try:
            if mode == 'refit':
                _, pos, info = transform.refit(pix, fr.altitude, fr.insrot, fids, settings, camera=camera,
                                               boresight=None if boresightSource == 'instdata' else
                                               (fr.opdb_boresight_x_pix, fr.opdb_boresight_y_pix))
            else:
                pos, info = transform.stored(pix, fr, camera=camera)
                pos['fiducialId'] = s.fiducial_fiber_id.to_numpy().astype('int16')
                pos['fiducialDistUm'] = np.float32(np.nan)
        except Exception as e:
            row['status'] = f'refit failed: {type(e).__name__}: {e}'[:200]
            rows.append(row)
            continue
        row.update(info)
        online = s.xPfiOpdb.notna().to_numpy()
        d = 1e3 * np.hypot(pos.xPfi.to_numpy() - s.xPfiOpdb.to_numpy(), pos.yPfi.to_numpy() - s.yPfiOpdb.to_numpy())[online]
        row.update(opdbDiffN=int(online.sum()), opdbDiffMedianUm=float(np.median(d)) if len(d) else np.nan,
                   opdbDiffP90Um=float(np.quantile(d, 0.9)) if len(d) else np.nan)
        if mode == 'opdbTransform' and not row['opdbDiffMedianUm'] <= GUARD_UM:
            row['status'] = f'stored transform reproduces opdb to {row["opdbDiffMedianUm"]:.3f} um only'
            rows.append(row)
            continue
        rows.append(row)
        out.append(pos.assign(mcs_frame_id=np.int32(fr.mcs_frame_id)))
    frames = pd.DataFrame(rows)
    spotsOut = None
    if out:
        spotsOut = pd.concat(out, ignore_index=True)[['mcs_frame_id', 'spot_id', 'xPfi', 'yPfi', 'fiducialId',
                                                      'fiducialDistUm']]
    return frames, spotsOut


def work(visit):
    try:
        frames, spots = visitPositions(visit)
        if spots is not None:
            stage.writeParquet(f'visits/{visit}_spots.parquet', spots)
        stage.writeParquet(f'visits/{visit}_frames.parquet', frames.assign(visit=visit))
        return visit, 'ok'
    except Exception:
        return visit, traceback.format_exc(limit=4).replace('\n', ' | ')


def provenance():
    fids, settings = setup()
    boresight = pathlib.Path(cfg['instdata']) / 'data' / 'mcs' / 'boresight.yaml'
    return dict(positions=mode, boresight=boresightSource, pfsUtils=layout.gitState(cfg['pfsUtils']), instdata=layout.gitState(cfg['instdata']),
                mcsActorPython=cfg['mcsActorPython'], camera=camera, mcsSettings=settings,
                boresightYaml=boresight.read_text(),
                fiducialsSha256=hashlib.sha256(pd.util.hash_pandas_object(fids, index=False).values.tobytes()).hexdigest(),
                nGoodFiducials=int(fids.goodMask.sum()), nOuterGoodFiducials=int((fids.goodMask & fids.outerRingMask).sum()),
                pixels=str(pixelsDir))


if __name__ == '__main__':
    if testVisits:
        shutil.rmtree(stage.partial, ignore_errors=True)
    stage.open()
    visits = testVisits or pd.read_csv(pixelsDir / 'visits.csv').visit.tolist()
    todo = [v for v in visits if not stage.has(f'visits/{v}_frames.parquet')]
    nWorkers = int(cfg['run'].get('workers', 24))
    print(f'{len(visits)} visits, {len(todo)} to do, {nWorkers} workers', flush=True)
    start, failed = time.time(), []
    with multiprocessing.get_context('spawn').Pool(min(nWorkers, max(1, len(todo)))) as pool:
        for i, (v, status) in enumerate(pool.imap_unordered(work, todo), 1):
            if status != 'ok':
                failed.append(v)
                print(f'{v} FAILED {status}', flush=True)
            if i % 200 == 0 or i == len(todo):
                el = time.time() - start
                print(f'{i}/{len(todo)} visits, {el / 60:.1f} min, eta {el / i * (len(todo) - i) / 60:.0f} min',
                      flush=True)
    if failed:
        sys.exit(f'{len(failed)} visits failed (first {failed[:10]}): rerun the stage to retry them')
    frames = pd.concat([pd.read_parquet(stage.path(f'visits/{v}_frames.parquet')) for v in visits], ignore_index=True)
    np.save(stage.path('fingerprint.npy'), transform.fingerprint(camera=camera))
    if testVisits:
        pd.set_option('display.width', 250)
        columns = ['mcs_frame_id', 'status', 'nOuter', 'nGood', 'fidMedianUm', 'fidRmsUm', 'opdbDiffN',
                   'opdbDiffMedianUm', 'opdbDiffP90Um']
        print(frames.reindex(columns=columns).round(3).to_string(index=False))
        print(f'test output in {stage.partial} (rewritten on every test)')
        sys.exit(0)
    stage.writeParquet('frames.parquet', frames)
    ok = frames.status == 'ok'
    out = stage.finish(cfg, extra=dict(provenance=provenance(), nVisits=len(visits), nFrames=len(frames),
                                       nRefitted=int(ok.sum()),
                                       notRefitted=frames[~ok].status.str.split(':').str[0].value_counts().to_dict()))
    print(f'wrote {out}: {ok.sum()} of {len(frames)} frames refitted')
