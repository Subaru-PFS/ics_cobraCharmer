"""Theta-axis centres from theta scans: one circle fit per moved cobra and scan."""
import numpy as np
import pandas as pd

from . import circles, frames

NO_MOTION_SHARE = 0.05
"""A moved cobra with a moving spot in fewer than this share of the frames did not move (or
has no fibre seen): what remains are stray detections."""
MIN_ARC_DEG = 300.0
"""Least arc of the theta circle the fitted points must cover: a complete scan sweeps ~380 deg
(less where an open phi arm meets a neighbour), so far less means theta stalled or the spot was
lost for part of the sweep."""
RADIUS_MM = (0.5, 5.0)
"""Range of plausible fibre radii around the theta axis in a theta scan."""
REACH_MARGIN_MM = 0.1
"""Allowance over a cobra's arm reach L1+L2 for its fitted radius.  The radius itself varies
from cobra to cobra: a theta scan leaves the moved group's phi arms where they were."""

FIT_COLUMNS = ['xc', 'yc', 'radius', 'rmsUm', 'nUsed', 'arcDeg']
OUTCOMES = ['ok', 'noMovingSpot', 'fewPoints', 'radiusOff', 'partialArc']
"""Outcome of a cobra in a theta scan: 'noMovingSpot', a moving spot in under NO_MOTION_SHARE
of the frames (dead fibre, or theta did not rotate); else 'fewPoints', too few single-spot frames off the stops to fit; else
'radiusOff', radius implausible; else 'partialArc', arc covered under MIN_ARC_DEG; else 'ok'."""


def thetaCentres(assigned, roles, moved, reach=None):
    """Per cobra a theta scan moved: fitted theta-axis centre and fibre radius, how many frames
    gave it one moving spot, several, or none, and the outcome.

    Parameters
    ----------
    assigned : `pandas.DataFrame`
        `identify.assignTheta` output.
    roles : `pandas.DataFrame`
        The scan's labelled frames in acquisition order (`scans.Scan.roles`).
    moved : iterable of `int`
        cobraIds the scan moved; each gets a row, spots or not.
    reach : `pandas.Series`, optional
        Arm reach L1+L2 by cobraId, mm; a fitted radius over it by REACH_MARGIN_MM is off.

    Returns
    -------
    `pandas.DataFrame`
        cobraId, nSingle, nSeveral, nNone (no moving spot: missing, or masked as still while
        resting at a stop), nStop (single-spot frames at a hard stop, `frames.atStop`), then the fit on
        the other single-spot frames: xc, yc, radius (mm), rmsUm, nUsed, arcDeg (NaN without a
        fit), outcome (OUTCOMES) and ok (outcome is 'ok').
    """
    nFrames = len(roles)
    frameIds = roles.frame.to_numpy()
    isStopFrame = roles.role.isin(['begin', 'end']).to_numpy()
    byCobra = dict(tuple(assigned.groupby('cobra'))) if len(assigned) else {}
    rows = []
    for cobraId in moved:
        s = byCobra.get(cobraId, assigned.iloc[:0])
        single = s[s.nInFrame == 1]
        z = (single.x + 1j * single.y).to_numpy(dtype=complex)
        seq = pd.Series(z, index=single.frame.to_numpy()).reindex(frameIds).to_numpy(dtype=complex)
        stop = pd.Series(frames.atStop(seq, isStopFrame), index=frameIds).reindex(single.frame).to_numpy()
        row = dict(cobraId=cobraId, nSingle=single.frame.nunique(), nSeveral=s[s.nInFrame > 1].frame.nunique(),
                   nNone=nFrames - s.frame.nunique(), nStop=int(stop.sum()), **dict.fromkeys(FIT_COLUMNS, np.nan))
        centre, radius, rms, used = circles.fitCircle(z[~stop])
        if np.isfinite(radius):
            row.update(xc=centre.real, yc=centre.imag, radius=radius, rmsUm=1e3 * rms,
                       nUsed=int(used.sum()), arcDeg=circles.arcCovered(z[~stop][used], centre))
        rows.append(row)
    out = pd.DataFrame(rows, columns=['cobraId', 'nSingle', 'nSeveral', 'nNone', 'nStop', *FIT_COLUMNS])
    return out.assign(outcome=_outcomes(out, reach, nFrames)).assign(ok=lambda t: t.outcome == 'ok')


def _outcomes(fits, reach, nFrames):
    """OUTCOMES label per row of `thetaCentres`' fits."""
    outcome = pd.Series('ok', index=fits.index)
    fitted = fits.radius.notna()
    plausible = fitted & fits.radius.between(*RADIUS_MM)
    if reach is not None:
        plausible &= ~(fits.radius > fits.cobraId.map(reach) + REACH_MARGIN_MM).fillna(False)
    outcome[fitted & ~plausible] = 'radiusOff'
    outcome[fitted & plausible & (fits.arcDeg < MIN_ARC_DEG)] = 'partialArc'
    outcome[~fitted] = 'fewPoints'
    outcome[(fits.nSingle + fits.nSeveral) < NO_MOTION_SHARE * nFrames] = 'noMovingSpot'
    return outcome
