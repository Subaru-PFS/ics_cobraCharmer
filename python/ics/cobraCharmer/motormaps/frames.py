"""Per-frame table of a scan: for every moved cobra and labelled frame, where its fibre was, the
local angle of the scanned axis, and the steps commanded to get there.

Angles are measured from the data: around the cobra's fitted rotation centre for this scan, in
degrees from the scan's begin frame (the CCW hard stop), unwrapped along the scan, positive in
the forward (CCW) direction of motion.
"""
import numpy as np
import pandas as pd

STOP_MM = 0.03
"""Spread under which spots are the fibre resting at a hard stop, where the arm is deflected (up
to ~0.1 mm off its circle at the CCW stop) and the move that ends there is cut short."""
REST_FRAMES = 3
"""Consecutive frames whose spots lie within STOP_MM of one another show an arm at rest: a moving
arm, even one creeping by 20 um a move, spreads more over that many frames."""
AGAINST_DEG = 30.0
"""Most a move of known direction is taken to go the other way (spot noise at a stop): beyond
it, the move went the long way round (sweep moves are ~4.5 deg, limit moves up to ~380)."""

COLUMNS = ['frame', 'role', 'repeat', 'k', 'cobraId', 'x', 'y', 'found', 'ambiguous', 'atStop', 'angle',
           'steps', 'cumSteps']


def atStop(z, isStopFrame, stopMm=STOP_MM, restFrames=REST_FRAMES):
    """True for the frames of one cobra in which its fibre rests at a hard stop: within
    `stopMm` of where it is in a stop frame (the scan's begin and end frames), or in a run of
    `restFrames` consecutive frames all within `stopMm` of one another.

    Parameters
    ----------
    z : `numpy.ndarray` of `complex`
        The cobra's spot in each of the scan's labelled frames, in acquisition order, PFI mm;
        NaN where it has none (such frames are not at a stop and break a run).
    isStopFrame : `numpy.ndarray` of `bool`
        True for the begin and end frames.

    Returns
    -------
    `numpy.ndarray` of `bool`, one per frame.
    """
    z = np.asarray(z, dtype=complex)
    isStopFrame = np.asarray(isStopFrame, dtype=bool)
    out = np.zeros(len(z), dtype=bool)
    stops = z[isStopFrame & np.isfinite(z)]
    if len(stops):
        out |= (np.abs(z[:, None] - stops[None, :]) < stopMm).any(axis=1)
    for i in range(len(z) - restFrames + 1):
        w = z[i:i + restFrames]
        if np.isfinite(w).all() and np.abs(w[:, None] - w[None, :]).max() < stopMm:
            out[i:i + restFrames] = True
    return out


def sweepAngle(z, centre, role, againstDeg=AGAINST_DEG):
    """Angle of `z` around `centre`, degrees, zero at the first finite entry, unwrapped along the
    direction each move went.

    The forward direction is the sign of the median step between consecutive forward frames.
    A move into a forward or end frame from a begin or forward frame went forward, a move into
    a reverse frame from an end or reverse frame went backward: such a step is taken the long
    way round when it would otherwise go more than `againstDeg` the other way, so a limit move
    over 180 deg keeps its direction.  Other steps (across a sweep whose end frame is missing)
    take the short way.  Without forward steps, the angle is `unwrappedAngle`.

    Parameters
    ----------
    z : `numpy.ndarray` of `complex`
        The cobra's spot in each labelled frame, in acquisition order, PFI mm; NaN where none.
    role : `numpy.ndarray` of `str`
        Role of each frame (begin, forward, end, reverse).

    Returns
    -------
    `numpy.ndarray` of `float`, NaN where `z` is.
    """
    z = np.asarray(z, dtype=complex)
    role = np.asarray(role)
    finite = np.flatnonzero(np.isfinite(z))
    out = np.full(len(z), np.nan)
    if len(finite) == 0:
        return out
    a = np.degrees(np.angle(z[finite] - centre))
    d = (np.diff(a) + 180) % 360 - 180
    prev, cur = role[finite[:-1]], role[finite[1:]]
    forward = (np.isin(cur, ['forward', 'end']) & np.isin(prev, ['begin', 'forward'])).astype(float)
    backward = (cur == 'reverse') & np.isin(prev, ['end', 'reverse'])
    sweep = (cur == 'forward') & np.isin(prev, ['begin', 'forward'])
    if not sweep.any() or np.median(d[sweep]) == 0:
        return unwrappedAngle(z, centre)
    sign = np.sign(np.median(d[sweep])) * (forward - backward)
    d = np.where(sign * d < -againstDeg, d + sign * 360, d)
    out[finite] = np.r_[0, np.cumsum(d)]
    return out


def unwrappedAngle(z, centre):
    """Angle of `z` around `centre`, degrees, unwrapped along `z` (NaN entries skipped) and zero
    at the first finite entry."""
    a = np.angle(np.asarray(z) - centre)
    finite = np.isfinite(a)
    out = np.full(len(a), np.nan)
    if finite.any():
        u = np.unwrap(a[finite])
        out[finite] = np.degrees(u - u[0])
    return out


def scanFrames(roles, taken, fits, stepSize):
    """Per-frame table of one scan.

    Parameters
    ----------
    roles : `pandas.DataFrame`
        The scan's labelled frames in acquisition order (`scans.Scan.roles`).
    taken : `pandas.DataFrame`
        `identify.onCircles` output.
    fits : `pandas.DataFrame`
        cobraId, xc, yc of the cobras to tabulate (their ok fits).
    stepSize : `int`
        Steps of each sweep move.

    Returns
    -------
    `pandas.DataFrame`
        One row per cobra and labelled frame (COLUMNS): found (a spot was taken and it is not
        ambiguous), ambiguous (x, y are then the spot nearest the circle), atStop (`atStop`),
        angle (`sweepAngle`: degrees from the begin frame, or from the first frame found when
        the begin frame was not; NaN where not found), steps (signed steps
        of the move that led to the frame: +stepSize forward, -stepSize reverse, NaN for begin
        and end, reached by limit moves) and cumSteps (steps since the start of the sweep:
        the begin frame for forward, the end frame for reverse, 0 there).
    """
    roles = roles.reset_index(drop=True)
    steps = np.select([roles.role == 'forward', roles.role == 'reverse'], [stepSize, -stepSize], np.nan)
    cumSteps = np.where(roles.role.isin(['begin', 'end']), 0.0, (roles.k + 1) * steps)
    base = roles.assign(steps=steps, cumSteps=cumSteps)
    byCobra = dict(tuple(taken.groupby('cobra'))) if len(taken) else {}
    out = []
    for fit in fits.itertuples():
        t = byCobra.get(fit.cobraId, taken.iloc[:0]).set_index('frame')
        rows = base.assign(cobraId=fit.cobraId, x=base.frame.map(t.x), y=base.frame.map(t.y),
                           ambiguous=base.frame.map(t.ambiguous).eq(True))
        z = (rows.x + 1j * rows.y).to_numpy(dtype=complex)
        z[rows.ambiguous.to_numpy()] = np.nan
        rows['found'] = np.isfinite(z)
        rows['angle'] = sweepAngle(z, fit.xc + 1j * fit.yc, rows.role.to_numpy())
        rows['atStop'] = atStop(z, rows.role.isin(['begin', 'end']).to_numpy())
        out.append(rows[COLUMNS])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLUMNS)
