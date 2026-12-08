"""Phi-axis circles from phi scans, identified for all cobras at once.

A phi scan moves every cobra's phi arm, theta held (all theta arms parallel), so patrol regions
overlap and the nearest centre is no guide.  Each cobra is anchored in the begin frame, where
phi is folded and its fibre sits near its centre, then followed through the forward sweep by a
joint assignment of all cobras per frame.  The circle each fibre traces around its elbow is then
fitted, and every labelled frame is assigned again by which circle a spot lies on: the elbows are
a pitch apart and the circles' radius under half of it, so circles do not cross.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from . import circles, frames, identify

ANCHOR_MM = 1.0
"""Farthest a folded fibre is from its cobra centre in the begin frame (good cobras: p99 0.7 mm;
the next spot is never closer than 4.3 mm)."""
GATE_MM = 0.6
"""Farthest a fibre is taken to be from where its last move predicts it."""
FIRST_GATE_MM = 1.5
"""Gate of the first forward move, off the CCW hard stop, whose length no move predicts."""
MAX_GATE_STEPS = 2
"""Most frames a gate is widened for: a fibre missed in a frame is looked for within twice the
gate in the next ones."""
MIN_TRACKED = 10
"""Fewest forward frames a fibre must be followed in for its circle to be fitted."""
L2_TOLERANCE_MM = 0.2
"""Largest departure of a fitted phi radius from the model's L2."""
MIN_ARC_DEG = 120.0
"""Least phi arc the fitted points must cover (a complete scan sweeps ~180 deg)."""

FIT_COLUMNS = ['xc', 'yc', 'radius', 'rmsUm', 'nUsed', 'arcDeg']
OUTCOMES = ['ok', 'noAnchor', 'lost', 'radiusOff', 'partialArc']
"""Outcome of a cobra in a phi scan: 'noAnchor', no folded spot in the begin frame (dead fibre,
or phi not folded); else 'lost', followed in too few forward frames to fit; else 'radiusOff',
radius off the model's L2; else 'partialArc', arc covered under MIN_ARC_DEG; else 'ok'."""


def anchors(z, centres, maxDist=ANCHOR_MM):
    """Each cobra's spot in a frame where its fibre is folded: the spot nearest its centre,
    when within `maxDist` and that cobra's centre is the one nearest the spot.

    Parameters
    ----------
    z : `numpy.ndarray` of `complex`
        The frame's spots, PFI mm.
    centres : `pandas.Series`
        Complex centre by cobraId.

    Returns
    -------
    `pandas.Series`
        Index of the spot in `z` by cobraId, -1 where none.
    """
    out = pd.Series(-1, index=centres.index)
    z = np.asarray(z)
    if len(z) == 0 or centres.empty:
        return out
    c = centres.to_numpy(dtype=complex)
    d, k = cKDTree(np.c_[z.real, z.imag]).query(np.c_[c.real, c.imag])
    back = cKDTree(np.c_[c.real, c.imag]).query(np.c_[z.real, z.imag][k])[1]
    mutual = (back == np.arange(len(c))) & (d < maxDist)
    out[mutual] = k[mutual]
    return out


def moving(spotsOf, frameIds, link=identify.LINK_MM, share=identify.STILL_SHARE):
    """The finite spots of each frame, without the still ones (`identify.stillMask`: fiducials,
    fibres not moved); a spot is never still unless it is in two frames at least.

    Returns
    -------
    `dict`
        frame id -> `numpy.ndarray` of complex spots.
    """
    z = {f: np.asarray(spotsOf(f), dtype=complex) for f in frameIds}
    z = {f: s[np.isfinite(s)] for f, s in z.items()}
    spots = pd.DataFrame(dict(frame=np.repeat(list(z), [len(s) for s in z.values()]),
                              x=np.concatenate([s.real for s in z.values()] or [[]]),
                              y=np.concatenate([s.imag for s in z.values()] or [[]])))
    still = identify.stillMask(spots, len(frameIds), link=link, share=max(share, 2 / max(len(frameIds), 1)))
    keep = np.split(~still, np.cumsum([len(s) for s in z.values()])[:-1])
    return {f: s[k] for (f, s), k in zip(z.items(), keep)}


def track(spotsOf, frameIds, start, gate=GATE_MM, firstGate=FIRST_GATE_MM):
    """Follow fibres from `start` through `frameIds`, assigning all of them jointly per frame.

    Still spots (`moving`) and spots with a NaN coordinate are not candidates.  Each fibre's
    expected position is its last position plus its last move per frame, times the frames since
    it was last found, and its gate grows by the same factor, up to MAX_GATE_STEPS; the spots
    within the gates are shared out by minimum total squared distance (Hungarian).

    Parameters
    ----------
    spotsOf : callable
        frame id -> `numpy.ndarray` of complex spots.
    frameIds : sequence of `int`
    start : `numpy.ndarray` of `complex`
        Starting positions, NaN for fibres not followed.
    gate, firstGate : `float`
        Gate of each frame, mm, and of the first one.

    Returns
    -------
    `numpy.ndarray` of `complex`, (len(start), len(frameIds)): positions, NaN where not found.
    """
    out = np.full((len(start), len(frameIds)), np.nan + 0j)
    last = np.asarray(start, dtype=complex).copy()
    velocity = np.zeros(len(start), dtype=complex)
    steps = np.ones(len(start))
    spots = moving(spotsOf, frameIds)
    for j, f in enumerate(frameIds):
        z = spots[f]
        if len(z) == 0:
            steps += 1
            continue
        expected = last + steps * velocity
        alive = np.flatnonzero(np.isfinite(expected))
        g = (firstGate if j == 0 else gate) * np.minimum(steps[alive], MAX_GATE_STEPS)
        candidates = cKDTree(np.c_[z.real, z.imag]).query_ball_point(np.c_[expected[alive].real, expected[alive].imag], g)
        cols = sorted({c for cs in candidates for c in cs})
        if cols:
            col = {c: i for i, c in enumerate(cols)}
            cost = np.full((len(alive), len(cols)), np.inf)
            for a, cs in enumerate(candidates):
                for c in cs:
                    cost[a, col[c]] = abs(z[c] - expected[alive[a]]) ** 2
            finiteRows = np.isfinite(cost).any(axis=1)
            sub = np.where(np.isfinite(cost[finiteRows]), cost[finiteRows], 1e12)
            r, c = linear_sum_assignment(sub)
            keep = sub[r, c] < 1e12
            rows = alive[finiteRows][r[keep]]
            out[rows, j] = z[np.array(cols)[c[keep]]]
        found = np.isfinite(out[:, j])
        velocity = np.where(found, (out[:, j] - last) / steps, velocity)
        last = np.where(found, out[:, j], last)
        steps = np.where(found, 1, steps + 1)
    return out


def phiCircles(byFrame, roles, centres, l2):
    """Phi circle of every cobra of a phi scan.

    Parameters
    ----------
    byFrame : `dict`
        frame id -> `numpy.ndarray` of complex spots (still spots and fiducials removed or not:
        only spots on a fitted circle are kept).
    roles : `pandas.DataFrame`
        The scan's labelled frames in acquisition order (`scans.Scan.roles`).
    centres : `pandas.Series`
        Complex centre (theta axis) by cobraId of the cobras to identify.
    l2 : `pandas.Series`
        Phi arm length L2 by cobraId, mm.

    Returns
    -------
    `pandas.DataFrame`
        cobraId, nTracked (forward frames followed), travelMm (farthest the followed fibre got
        from its anchor; NaN without an anchor), xc, yc (phi axis), radius, rmsUm, nUsed,
        arcDeg, outcome (OUTCOMES), ok.  The circle is fitted on the anchor and the followed
        positions without those resting at a hard stop (`frames.atStop`, the begin frame being
        one), where the arm is deflected.
    """
    begin = roles.frame[roles.role == 'begin'].iloc[0]
    forward = roles[roles.role == 'forward'].sort_values('k').frame.tolist()
    empty = np.array([], dtype=complex)
    spotsOf = lambda f: byFrame.get(f, empty)  # noqa: E731
    k = anchors(spotsOf(begin), centres)
    z0 = spotsOf(begin)
    start = np.array([z0[i] if i >= 0 else np.nan + 0j for i in k], dtype=complex)
    tracked = track(spotsOf, forward, start)
    rows = []
    isStopFrame = np.r_[True, np.zeros(len(forward), dtype=bool)]
    for i, cobraId in enumerate(centres.index):
        seq = np.r_[start[i], tracked[i]]
        finite = np.isfinite(seq)
        z = seq[finite & ~frames.atStop(seq, isStopFrame)]
        row = dict(cobraId=cobraId, nTracked=int(np.isfinite(tracked[i]).sum()),
                   travelMm=float(np.max(np.abs(seq[finite] - start[i]))) if np.isfinite(start[i]) else np.nan,
                   **dict.fromkeys(FIT_COLUMNS, np.nan))
        if row['nTracked'] >= MIN_TRACKED and len(z) >= MIN_TRACKED:
            centre, radius, rms, used = circles.fitCircle(z, minPoints=MIN_TRACKED)
            if np.isfinite(radius):
                row.update(xc=centre.real, yc=centre.imag, radius=radius, rmsUm=1e3 * rms, nUsed=int(used.sum()),
                           arcDeg=circles.arcCovered(z[used], centre))
        rows.append(row)
    out = pd.DataFrame(rows, columns=['cobraId', 'nTracked', 'travelMm', *FIT_COLUMNS])
    outcome = pd.Series('ok', index=out.index)
    outcome[out.arcDeg < MIN_ARC_DEG] = 'partialArc'
    outcome[(out.radius - out.cobraId.map(l2)).abs() > L2_TOLERANCE_MM] = 'radiusOff'
    outcome[out.radius.isna()] = 'lost'
    outcome[(k < 0).to_numpy()] = 'noAnchor'
    return out.assign(outcome=outcome, ok=outcome == 'ok')
