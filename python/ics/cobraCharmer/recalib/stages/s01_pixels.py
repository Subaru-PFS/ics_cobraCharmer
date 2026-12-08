"""Stage 1: snapshot of every MCS spot (pixels) of the configured period, one pair of files per visit.

    ./recipe.sh <config.yaml> stages/s01_pixels.py

Writes ``<dataRoot>/pixels/<pixels.name>/``: ``visits/<visit>_frames.parquet`` and
``visits/<visit>_spots.parquet`` (`recalib.pixels.visitPixels`), visits.csv (visit, nFrames,
nSpots, status).  Independent of pfs_utils: one snapshot serves every run.  Resumable: a visit whose
frames file exists is skipped (the frames file is written last).  Read only on opdb.
"""
import multiprocessing
import sys
import time
import traceback

import pandas as pd

from ics.cobraCharmer.recalib import layout, pixels

cfg = layout.loadConfig(sys.argv[1])
pcfg = cfg['pixels']
stage = layout.Stage(layout.pixelsDir(cfg))
_query = None


def work(visit):
    global _query
    if _query is None:
        _query = layout.opdbQuery(cfg)
    try:
        frames, spots = pixels.visitPixels(_query, visit)
        if len(frames) and len(spots):
            stage.writeParquet(f'visits/{visit}_spots.parquet', spots)
        stage.writeParquet(f'visits/{visit}_frames.parquet', frames)
        return dict(visit=visit, nFrames=len(frames), nSpots=len(spots), status='ok')
    except Exception:
        return dict(visit=visit, nFrames=0, nSpots=0, status=traceback.format_exc(limit=3).replace('\n', ' | '))


if __name__ == '__main__':
    stage.open()
    query = layout.opdbQuery(cfg)
    visits = pixels.visitList(query, str(pcfg['since']), str(pcfg['until']))
    todo = [v for v in visits if not stage.has(f'visits/{v}_frames.parquet')]
    nWorkers = int(pcfg.get('workers', 8))
    print(f'{len(visits)} visits in [{pcfg["since"]}, {pcfg["until"]}), {len(todo)} to do, {nWorkers} workers',
          flush=True)
    start, rows = time.time(), []
    with multiprocessing.get_context('spawn').Pool(nWorkers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, todo), 1):
            rows.append(r)
            if r['status'] != 'ok':
                print(f'{r["visit"]} FAILED {r["status"]}', flush=True)
            if i % 200 == 0 or i == len(todo):
                el = time.time() - start
                print(f'{i}/{len(todo)} visits, {el / 60:.1f} min, eta {el / i * (len(todo) - i) / 60:.0f} min',
                      flush=True)
    failed = [r['visit'] for r in rows if r['status'] != 'ok']
    if failed:
        sys.exit(f'{len(failed)} visits failed (first {failed[:10]}): rerun the stage to retry them')
    # summary of every visit, from the files (includes visits done by an earlier, interrupted run)
    summary = []
    for v in visits:
        f = pd.read_parquet(stage.path(f'visits/{v}_frames.parquet'))
        s = stage.path(f'visits/{v}_spots.parquet')
        summary.append(dict(visit=v, nFrames=len(f), nSpots=len(pd.read_parquet(s, columns=['spot_id'])) if s.exists() else 0))
    summary = pd.DataFrame(summary)
    stage.writeCsv('visits.csv', summary)
    out = stage.finish(cfg, extra=dict(nVisits=len(visits), nFrames=int(summary.nFrames.sum()),
                                       nSpots=int(summary.nSpots.sum()), opdbHost=cfg.get('opdbHost', 'pfsa-db')))
    print(f'wrote {out}: {len(visits)} visits, {summary.nFrames.sum()} frames, {summary.nSpots.sum() / 1e6:.1f} M spots')
