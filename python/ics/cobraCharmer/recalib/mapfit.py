"""Per-cobra slow motor maps fitted to the moves of many scans.

For one cobra, axis and direction, the unknowns are the steps per degree s_k of each angular bin
(bins of the calibration model, counted from the CCW hard stop).  A move from angle a to b that took
n steps predicts n = c_e * sum_k O_k s_k, O_k being the degrees of [a, b] inside bin k and c_e the
scale of the move's session (1 for every session when sessions are not scaled).  The s_k minimise the
sum of squared relative residuals (n - prediction) / n, Huber-weighted, plus lam times the squared
second differences of s_k / median(s): a smooth profile, which also carries the bins few moves cross.
Moves can be weighted per session.  The span is the run of bins each crossed by at least
minMoves moves.  With a prior profile (the current map), each bin inside the span is also pulled
towards the prior's shape, brought to the fit's level, with weight priorWeight / (1 + the summed
weights of the moves crossing the bin): a bin few moves cross keeps the prior's shape unless they
clearly disagree, a well-covered one is set by its moves.  Outside the span, bins take the prior's
shape scaled to the fit at the span's edge bin, so the map is continuous there; without a usable
prior, the median of the edgeBins nearest fitted values.  A prior bin that is NaN, or whose speed is
outside PRIOR_SPEED_RANGE, is not used.

This is the quantity fps uses: cobraCharmer interpolates the cumulative steps of the map, the
running sum of s_k times the bin width.
"""
import numpy as np
from scipy.optimize import lsq_linear

HUBER_K = 2.5
MIN_S = 0.2            # [steps/deg] lower bound on a bin; 5 deg per step is far beyond any motor
MIN_MOVES = 5          # moves crossing a bin by at least half a degree for it to be inside the span
EDGE_BINS = 3
PRIOR_SPEED_RANGE = (0.008, 0.3)      # [deg/step] a current-map bin outside it is not a usable prior


def overlaps(start, end, width, nBins):
    """(nMoves, nBins) degrees of each move [min(start, end), max(start, end)] inside each bin."""
    edges = np.arange(nBins + 1) * width
    a = np.minimum(start, end)[:, None]
    b = np.maximum(start, end)[:, None]
    return np.clip(np.minimum(b, edges[None, 1:]) - np.maximum(a, edges[None, :-1]), 0, None)


def _secondDifference(n):
    D = np.zeros((max(n - 2, 0), n))
    for i in range(n - 2):
        D[i, i:i + 3] = (1, -2, 1)
    return D


def fitProfile(moves, width, nBins, lam=3.0, scaleSessions=False, nIter=8, reference=None,
               sessionWeights=None, minMoves=MIN_MOVES, edgeBins=EDGE_BINS, prior=None, priorWeight=0.0):
    """Steps per degree of every bin, from one cobra's moves of one axis and direction.

    Parameters
    ----------
    moves : `pandas.DataFrame`
        start, end (deg from the CCW stop), steps, session.
    width : `float`
        Bin width [deg].
    nBins : `int`
    lam : `float`
        Weight of the smoothness penalty.
    scaleSessions : `bool`
        Fit one multiplicative scale per session.
    reference : `str`, optional
        Session whose scale is 1 (the map is that session's); default: the scales' median is 1.
    sessionWeights : `dict`, optional
        session -> weight of its moves (default 1).
    minMoves : `int`
        Moves crossing a bin (by at least half a degree) for it to be inside the span.
    edgeBins : `int`
        Bins at each end of the span that set the level of the bins outside it.
    prior : `numpy.ndarray`, (nBins,), optional
        Steps per degree the profile is pulled towards where few moves constrain it.
    priorWeight : `float`

    Returns
    -------
    `dict`
        s (nBins,) steps per degree; cover (nBins,) degrees of moves per bin; span (first, last)
        covered bin; scales (session -> scale); weight (per move, final Huber weight); resid (per
        move, relative residual); rms (robust relative residual).
    """
    O = overlaps(moves.start.to_numpy(float), moves.end.to_numpy(float), width, nBins)
    n = moves.steps.to_numpy(float)
    cover = O.sum(axis=0)
    covered = np.flatnonzero((O > 0.5).sum(axis=0) >= minMoves)
    out = dict(s=np.full(nBins, np.nan), cover=cover, span=(None, None), scales={}, weight=np.ones(len(n)),
               resid=np.full(len(n), np.nan), rms=np.nan)
    if len(covered) < 3 or len(n) < 5:
        return out
    k0, k1 = covered[0], covered[-1]
    inside = (np.minimum(moves.start, moves.end).to_numpy(float) >= k0 * width - 1e-9) & \
             (np.maximum(moves.start, moves.end).to_numpy(float) <= (k1 + 1) * width + 1e-9)
    moves, O, n = moves[inside], O[inside], n[inside]
    A0 = O[:, k0:k1 + 1]
    nb = A0.shape[1]
    sess = moves.session.to_numpy()
    names = sorted(set(sess))
    scale = {e: 1.0 for e in names}
    base = np.ones(len(n)) if sessionWeights is None else \
        np.array([sessionWeights.get(e, 1.0) for e in sess], dtype=float)
    w = base.copy()
    D = _secondDifference(nb)
    if prior is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            speed = 1.0 / prior
        usable = np.isfinite(speed) & (speed >= PRIOR_SPEED_RANGE[0]) & (speed <= PRIOR_SPEED_RANGE[1])
        prior = np.where(usable, prior, np.nan)
    usePrior = prior is not None and priorWeight > 0 and np.isfinite(prior[k0:k1 + 1]).any()
    if usePrior:
        valid = np.isfinite(prior[k0:k1 + 1])
        crosses = A0 > 0.5
    s = None
    for it in range(nIter):
        c = np.array([scale[e] for e in sess])
        A = (c[:, None] * A0) / n[:, None]
        sNorm = np.median(n / A0.sum(axis=1)) if s is None else np.median(s)
        M = np.vstack([np.sqrt(w)[:, None] * A, np.sqrt(lam) * D / sNorm])
        y = np.concatenate([np.sqrt(w), np.zeros(D.shape[0])])
        if usePrior and s is not None:
            level = np.median(s[valid] / prior[k0:k1 + 1][valid])
            crossing = (w[:, None] * crosses).sum(axis=0)
            P = np.diag(np.where(valid, np.sqrt(priorWeight / (1.0 + crossing)), 0.0))
            M = np.vstack([M, P / sNorm])
            y = np.concatenate([y, (P @ np.nan_to_num(prior[k0:k1 + 1] * level)) / sNorm])
        s = lsq_linear(M, y, bounds=(MIN_S, np.inf), method='bvls').x
        pred = c * (A0 @ s)
        r = (n - pred) / n
        sig = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        w = base * np.minimum(1.0, HUBER_K * sig / np.maximum(np.abs(r), 1e-12))
        if scaleSessions and len(names) > 1:
            unscaled = A0 @ s
            for e in names:
                sel = sess == e
                scale[e] = np.median(n[sel] / unscaled[sel])
            ref = scale[reference] if reference in scale else np.median(list(scale.values()))
            scale = {e: v / ref for e, v in scale.items()}
    full = np.empty(nBins)
    full[k0:k1 + 1] = s
    lowLevel, highLevel = np.median(s[:edgeBins]), np.median(s[-edgeBins:])
    full[:k0], full[k1 + 1:] = lowLevel, highLevel
    if prior is not None:
        for out_, edge, level in ((slice(0, k0), k0, lowLevel), (slice(k1 + 1, nBins), k1, highLevel)):
            ratio = full[edge] / prior[edge]
            if np.isfinite(ratio):
                filled = prior[out_] * ratio
                full[out_] = np.where(np.isfinite(filled), filled, level)
    out.update(s=full, span=(int(k0), int(k1)), scales=scale, weight=w, resid=r,
               rms=1.4826 * np.median(np.abs(r - np.median(r))))
    return out


def predictSteps(moves, s, width, scales=None):
    """Steps each move should take on the map s (steps per degree per bin), times its session scale."""
    O = overlaps(moves.start.to_numpy(float), moves.end.to_numpy(float), width, len(s))
    c = np.ones(len(moves)) if scales is None else moves.session.map(scales).fillna(1.0).to_numpy(float)
    return c * (O @ s)


def mapFromModel(model, cobraId, axis, direction):
    """Steps per degree per bin of the model's slow map (cobraCharmer.pfiDesign arrays)."""
    i = cobraId - 1
    steps = {('theta', 'forward'): model.S1Pm, ('theta', 'reverse'): model.S1Nm,
             ('phi', 'forward'): model.S2Pm, ('phi', 'reverse'): model.S2Nm}[(axis, direction)][i]
    return steps / np.rad2deg(model.angularSteps[i])
