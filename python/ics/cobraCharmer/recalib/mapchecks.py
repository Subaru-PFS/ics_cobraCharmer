"""Self-consistency checks of a per-cobra slow motor map.

Leave-one-session-out: the map fitted without a session predicts that session's moves.  The
relative error is reported as is (absolute) and after one scale for the whole session (shape), so a
session that only ran faster or slower overall is told apart from one whose profile differs.  The
model's current map predicts the same moves for comparison.
"""
import numpy as np
import pandas as pd

from ics.cobraCharmer.recalib import mapfit


def robustSigma(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) else np.nan


def leaveOneSessionOut(moves, width, nBins, **fitKw):
    """Per held-out session: n moves, median and robust sigma of the relative error (steps measured
    minus predicted, over measured), absolute and after the session's own median scale; the
    fraction of its moves in bins the other sessions cover."""
    rows = []
    for e in sorted(moves.session.unique()):
        train, test = moves[moves.session != e], moves[moves.session == e]
        if train.session.nunique() < 1 or len(test) < 5:
            continue
        f = mapfit.fitProfile(train, width, nBins, **fitKw)
        if f['span'][0] is None:
            continue
        pred = mapfit.predictSteps(test, f['s'], width)
        r = (test.steps.to_numpy(float) - pred) / test.steps.to_numpy(float)
        k = np.median(test.steps.to_numpy(float) / pred)
        rs = (test.steps.to_numpy(float) - k * pred) / test.steps.to_numpy(float)
        lo, hi = f['span']
        mid = 0.5 * (test.start + test.end) / width
        inside = ((mid >= lo) & (mid <= hi + 1)).mean()
        rows.append(dict(session=e, n=len(test), absMedian=np.median(r), absSigma=robustSigma(r),
                         scale=k, shapeSigma=robustSigma(rs), inSpan=inside))
    return pd.DataFrame(rows)


def oldMapError(moves, sOld, width):
    """Relative error of the moves on the model's current map: median and robust sigma, overall."""
    pred = mapfit.predictSteps(moves, sOld, width)
    r = (moves.steps.to_numpy(float) - pred) / moves.steps.to_numpy(float)
    return np.median(r), robustSigma(r)


def plausibility(s, span, width):
    """Flags of one fitted profile: speeds [deg/step] of the whole map outside a sane range,
    roughness (robust sigma of the second difference over the median, inside the span), the span in
    degrees."""
    lo, hi = span
    if lo is None or not np.all(np.isfinite(s)):
        return dict(ok=False, reason='no fit', vMin=np.nan, vMax=np.nan, rough=np.nan, spanDeg=np.nan)
    inner = s[lo:hi + 1]
    v = 1 / s
    rough = robustSigma(np.diff(inner, 2)) / np.median(inner) if len(inner) > 3 else np.nan
    reasons = []
    if v.min() < 0.005 or v.max() > 0.5:
        reasons.append('speed range')
    if rough > 0.2:
        reasons.append('rough')
    return dict(ok=not reasons, reason=','.join(reasons), vMin=v.min(), vMax=v.max(), rough=rough,
                spanDeg=(hi - lo + 1) * width)
