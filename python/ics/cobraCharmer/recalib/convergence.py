"""Out-of-sample test of slow maps on convergences started from home (fps moveToPfsDesign goHome).

Their first two iterations run without on-time scaling, so the slow maps alone relate steps to angle.
Per cobra, the move from the hard stops to iteration 0 and the one from iteration 0 to iteration 1.
Each system (an old and a new calibration model) predicts the steps of the measured angle change with
its own geometry and maps.  The relative error (sent - predicted) / sent of every move with more than
MIN_STEPS steps, both iterations detected.

Positions are those of the run's moves.npy (fps online, ``positions='movesNpy'``) or of a recipe
stage 2 (``'stage2'``): each iteration's MCS frame is the run's frame whose online cobra positions
are the moves.npy ones (IDENTIFY_UM), its cobras' spots taken from stage 2.  With movesNpy, the old
system's angles are those fps computed in the run; otherwise, as the new system's always are, they
come from the positions by the model's inverse kinematics (theta on the branch nearest fps's angle).
"""
import glob
import os
import pathlib

import numpy as np
import pandas as pd

from ics.cobraCharmer import targetValidation

MIN_STEPS = 200
IDENTIFY_UM = 0.1
"""Largest median distance between moves.npy and the online positions of the frame it comes from."""
MOVE_FIELDS = ('position', 'thetaAngle', 'phiAngle', 'thetaSteps', 'phiSteps', 'detected', 'thetaOntime',
               'phiOntime')


def cumulative(model, axis, sign):
    """(offsets [rad], cumulative steps) of the slow map of an axis and direction, per cobra."""
    if axis == 'theta':
        return model.thtOffsets, (model.posThtSlowSteps if sign > 0 else model.negThtSlowSteps)
    return model.phiOffsets, (model.posPhiSlowSteps if sign > 0 else model.negPhiSlowSteps)


def predicted(model, axis, idx, a, b):
    """Unsigned slow-map steps from local angle a to b [rad] of cobras idx."""
    out = np.full(len(idx), np.nan)
    for sign in (1, -1):
        sel = np.sign(b - a) == sign
        offs, cum = cumulative(model, axis, sign)
        for k in np.flatnonzero(sel):
            i = idx[k]
            out[k] = abs(np.interp(b[k], offs[i], cum[i]) - np.interp(a[k], offs[i], cum[i]))
    return out


def isGoHome(df):
    """Whether a run started from home: theta's first moves mostly large and negative (from the CW
    stop)."""
    s = df[df.iteration == 0].thetaSteps.to_numpy(float)
    s = s[s != 0]
    return len(s) > 100 and np.mean(s < 0) > 0.9 and np.median(np.abs(s)) > 1000


def runMoves(runDir):
    """What the FPGA was sent and what came back, one row per cobra and iteration, from a run's
    data/moves.npy and data/cobra_filtering.npz.

    Returns
    -------
    `pandas.DataFrame`
        cobraId (one-based), iteration (zero-based), then the moves.npy fields: position (complex PFI
        mm, NaN for an iteration not reached), thetaAngle and phiAngle (radians from the CCW hard
        stops; the model's prediction where detected is False), thetaSteps and phiSteps (signed),
        thetaOntime and phiOntime (ms), thetaFast, phiFast, detected.
    """
    data = pathlib.Path(runDir) / 'data'
    table = np.load(data / 'moves.npy', allow_pickle=True)
    table = table[0] if table.ndim == 3 else table
    cobraId = np.load(data / 'cobra_filtering.npz', allow_pickle=True)['final_moving_cobras'].astype(int) + 1
    if len(cobraId) != len(table):
        raise ValueError(f'{data}: {len(table)} rows of moves against {len(cobraId)} moving cobras')
    nIter = table.shape[1]
    frame = pd.DataFrame({'cobraId': np.repeat(cobraId, nIter),
                          'iteration': np.tile(np.arange(nIter), len(cobraId))})
    for name in table.dtype.names:
        frame[name] = table[name].reshape(-1)
    frame.loc[frame['position'] == 0, 'position'] = np.nan
    return frame


def runDirs(first, last, root='/data/MCS', createdBefore=None):
    """Run directories with a moves.npy whose name's date (YYYYMMDD) is within [first, last], and,
    with `createdBefore` (`datetime.datetime` with a time zone), whose moves.npy was last modified
    before it."""
    paths = sorted(glob.glob(f'{root}/2*/data/moves.npy'))
    if createdBefore is not None:
        paths = [p for p in paths if os.path.getmtime(p) < createdBefore.timestamp()]
    runs = [pathlib.Path(p).parent.parent for p in paths]
    return [str(r) for r in runs if first <= r.name[:8] <= last]


def runFrames(runDir):
    """MCS frame ids of a run (its data/PFSC<frame>.fits files), sorted."""
    return sorted(int(pathlib.Path(f).stem[4:]) for f in glob.glob(f'{runDir}/data/PFSC*.fits'))


def stage2Positions(runDir, df, iterations, pixelsDir, positionsDir):
    """Stage 2 position of every cobra of a run at the given iterations.

    Parameters
    ----------
    df : `pandas.DataFrame`
        The run's moves (`runMoves`).
    pixelsDir, positionsDir : `pathlib.Path`
        Complete stage 1 and stage 2 directories.

    Returns
    -------
    positions : `dict`
        iteration -> `pandas.Series` of complex mm by cobraId (NaN: no spot matched online).
    frames : `dict`
        iteration -> MCS frame id identified (None when no frame matches within IDENTIFY_UM).
    """
    frameIds = runFrames(runDir)
    spots = []
    for visit in sorted({f // 100 for f in frameIds}):
        pix = pixelsDir / 'visits' / f'{visit}_spots.parquet'
        pos = positionsDir / 'visits' / f'{visit}_spots.parquet'
        if not (pix.exists() and pos.exists()):
            continue
        s = pd.read_parquet(pix, columns=['mcs_frame_id', 'spot_id', 'cobra_id', 'xPfiOpdb', 'yPfiOpdb'])
        s = s[(s.cobra_id > 0) & s.mcs_frame_id.isin(frameIds)]
        p = pd.read_parquet(pos, columns=['mcs_frame_id', 'spot_id', 'xPfi', 'yPfi'])
        spots.append(s.merge(p, on=['mcs_frame_id', 'spot_id'], how='left'))
    spots = pd.concat(spots, ignore_index=True) if spots else pd.DataFrame(
        columns=['mcs_frame_id', 'spot_id', 'cobra_id', 'xPfiOpdb', 'yPfiOpdb', 'xPfi', 'yPfi'])
    spots = spots.drop_duplicates(['mcs_frame_id', 'cobra_id'])
    byFrame = {f: g.set_index('cobra_id') for f, g in spots.groupby('mcs_frame_id')}
    positions, frames = {}, {}
    for it in iterations:
        fps = df[(df.iteration == it) & df.detected.astype(bool)].set_index('cobraId').position.dropna()
        found = []
        for f, g in byFrame.items():
            common = fps.index.intersection(g.index)
            if len(common):
                online = g.xPfiOpdb[common] + 1j * g.yPfiOpdb[common]
                if 1e3 * np.median(np.abs(fps[common] - online)) < IDENTIFY_UM:
                    found.append(f)
        frames[it] = found[0] if len(found) == 1 else None
        if frames[it] is None:
            positions[it] = pd.Series(dtype=complex)
        else:
            g = byFrame[frames[it]]
            positions[it] = (g.xPfi + 1j * g.yPfi).astype(complex)
    return positions, frames


def runErrors(runDir, df, old, new, positions=None):
    """Relative errors of one goHome run's first two moves, both systems.

    Parameters
    ----------
    df : `pandas.DataFrame`
        The run's moves (`runMoves`).
    old, new : `ics.cobraCharmer.pfiDesign.PFIDesign`
    positions : `dict`, optional
        iteration -> complex mm by cobraId (`stage2Positions`) replacing the moves.npy positions;
        the old system's angles are then also computed from them.

    Returns
    -------
    `list` of `dict`
        run, cobraId, move, axis, direction, system, sent, predicted, ontime.
    """
    w = {k: df.pivot(index='cobraId', columns='iteration', values=k) for k in MOVE_FIELDS}
    cid = w['position'].index.to_numpy()
    idx = cid - 1
    seen = w['detected'][0].astype(bool).to_numpy() & w['detected'][1].astype(bool).to_numpy()
    if positions is not None:
        for it in (0, 1):
            w['position'][it] = positions[it].reindex(w['position'].index).to_numpy(complex)
        for it in (0, 1):
            seen &= np.isfinite(w['position'][it].to_numpy(complex))
    ang = {}
    for tag, model in (('current', old), ('new', new)):
        thRange = targetValidation.thetaRange(model)[idx]
        a = {}
        for it in (0, 1):
            pos = w['position'][it].to_numpy(complex)
            if tag == 'current' and positions is None:
                th, ph = w['thetaAngle'][it].to_numpy(float), w['phiAngle'][it].to_numpy(float)
            else:
                ths, phs, _ = targetValidation.anglesFromPositions(model, idx, pos)
                ref = w['thetaAngle'][it].to_numpy(float)
                cand = np.stack([ths[:, 0], ths[:, 0] + 2 * np.pi])
                th = cand[np.argmin(np.abs(cand - ref[None, :]), axis=0), np.arange(len(ref))]
                ph = phs[:, 0]
            a[it] = (th, ph)
        a['home'] = (thRange, np.zeros(len(idx)))
        ang[tag] = a
    rows = []
    for (start, end), it in ((('home', 0), 0), ((0, 1), 1)):
        for axis, k in (('theta', 0), ('phi', 1)):
            sent = np.abs(w[f'{axis}Steps'][it].to_numpy(float))
            ok = seen & (sent > MIN_STEPS)
            for tag, model in (('current', old), ('new', new)):
                a0, a1 = ang[tag][start][k], ang[tag][end][k]
                p = predicted(model, axis, idx, a0, a1)
                for j in np.flatnonzero(ok & np.isfinite(p)):
                    rows.append(dict(run=pathlib.Path(runDir).name, cobraId=cid[j], move=f'{start}->{end}',
                                     axis=axis, direction='forward' if a1[j] > a0[j] else 'reverse',
                                     system=tag, sent=sent[j], predicted=p[j],
                                     ontime=w[f'{axis}Ontime'][it].to_numpy(float)[j]))
    return rows


def summary(t):
    """Per move, axis, direction and system: n, median error (bias), median and p90 of |error|."""
    g = t.groupby(['move', 'axis', 'direction', 'system']).err
    return pd.DataFrame(dict(n=g.size(), bias=g.median(), absErr=g.apply(lambda v: np.median(np.abs(v))),
                             p90=g.apply(lambda v: np.percentile(np.abs(v), 90))))
