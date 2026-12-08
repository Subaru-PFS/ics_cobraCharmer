"""Stage 20: every MCS spot since ``dots.since`` in PFI mm and in the XML frame, one pair of files per visit.

    ./recipe.sh <config.yaml> stages/s20_dotSpots.py [visit ...]

Positions from stage 2, peaks and online cobra identities from the stage 1 snapshot; each frame's anchor
similarity onto the anchor reference (``dots.anchorRef``) gives the XML frame (`recalib.dotspots.visitSpots`).
Writes ``20_dotSpots/visits/<visit>_{spots,frames}.parquet`` and frames.parquet.  With visits given, runs
only those into ``20_dotSpots.test/`` (rewritten each time).  Resumable: a visit whose frames file exists is
skipped.
"""

import multiprocessing
import shutil
import sys
import time
import traceback

import pandas as pd

from ics.cobraCharmer.recalib import dotspots, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
testVisits = [int(v) for v in sys.argv[2:]]
dcfg = cfg['dots']
positionsDir = stageInputs.positions(cfg, 'dots')
pixelsDir = stageInputs.pixels(cfg, 'dots')
anchors = pd.read_csv(layout.resolveInput(cfg, dcfg['anchorRef'])).set_index('cobraId')
ANCHOR_REF = anchors.x + 1j * anchors.y
stage = layout.Stage(layout.stageDir(cfg, '20_dotSpots.test' if testVisits else '20_dotSpots'))


def work(visit):
    try:
        spots, frames = dotspots.visitSpots(
            positionsDir, pixelsDir, visit, ANCHOR_REF, dcfg['anchorClipMm'], minAnchors=dcfg['minAnchors']
        )
        if spots is None:
            stage.writeParquet(f'visits/{visit}_frames.parquet', pd.DataFrame(columns=dotspots.FRAME_COLUMNS))
            return visit, 0, 'empty'
        stage.writeParquet(f'visits/{visit}_spots.parquet', spots)
        stage.writeParquet(f'visits/{visit}_frames.parquet', frames)
        return visit, len(spots), 'ok'
    except Exception:
        return visit, 0, traceback.format_exc(limit=3).replace('\n', ' | ')


def visitsSince(since):
    """Snapshot visits with a frame taken at or after `since` (UTC)."""
    since = pd.Timestamp(since)
    out = []
    for v in pd.read_csv(pixelsDir / 'visits.csv').visit:
        f = pd.read_parquet(pixelsDir / 'visits' / f'{v}_frames.parquet', columns=['taken_at'])
        if (pd.to_datetime(f.taken_at) >= since).any():
            out.append(int(v))
    return out


if __name__ == '__main__':
    if testVisits:
        shutil.rmtree(stage.partial, ignore_errors=True)
    stage.open()
    visits = testVisits or visitsSince(dcfg['since'])
    todo = [v for v in visits if not stage.has(f'visits/{v}_frames.parquet')]
    nWorkers = int(dcfg.get('workers', 8))
    print(f'{len(visits)} visits, {len(todo)} to do, {nWorkers} workers', flush=True)
    start, nSpots, failed = time.time(), 0, []
    with multiprocessing.get_context('spawn').Pool(min(nWorkers, max(1, len(todo)))) as pool:
        for i, (v, n, status) in enumerate(pool.imap_unordered(work, todo), 1):
            nSpots += n
            if status not in ('ok', 'empty'):
                failed.append(v)
                print(f'{v} FAILED {status}', flush=True)
            if i % 200 == 0 or i == len(todo):
                el = time.time() - start
                print(
                    f'{i}/{len(todo)} visits, {nSpots / 1e6:.1f} M spots, {el / 60:.1f} min, '
                    f'eta {el / i * (len(todo) - i) / 60:.0f} min',
                    flush=True,
                )
    if failed:
        sys.exit(f'{len(failed)} visits failed (first {failed[:10]}): rerun the stage to retry them')
    frames = pd.concat(
        [pd.read_parquet(stage.path(f'visits/{v}_frames.parquet')) for v in visits], ignore_index=True
    )
    if testVisits:
        print(frames.groupby('visit')[['nSpots', 'nAnchors', 'anchorRmsUm']].median().round(1).to_string())
        print(f'test output in {stage.partial} (rewritten on every test)')
        sys.exit(0)
    stage.writeParquet('frames.parquet', frames)
    noTie = frames.nAnchors == 0
    out = stage.finish(
        cfg,
        extra=dict(
            positions=str(positionsDir),
            pixels=str(pixelsDir),
            nVisits=len(visits),
            nFrames=len(frames),
            nFramesWithoutXml=int(noTie.sum()),
        ),
    )
    print(f'wrote {out}: {len(visits)} visits, {len(frames)} frames ({noTie.sum()} without the XML frame)')
