"""Slow motor maps of a set of cobras, ready for pfiDesign.updateMotorMaps, with per-map acceptance.

Per cobra, axis and direction: `mapfit.fitProfile` on every 2026 move, the sessions scaled to the
cobra's latest session (the map is that session's; September 2026 for nearly every cobra), the older
sessions down-weighted, the current map as a prior where moves are few; then the profile is scaled,
within SUM_SCALE_RANGE, so that the latest session's moves sum to their measured steps.

A map is refused, the model's current map then kept, when, each latest-session scan held out in turn
(each scan of any session with fewer than 3 latest-session scans), it predicts the held-out moves worse
than the current map both move by move and over windows of WINDOW consecutive moves, or on a speed
outside hardSpeedRange.  Speeds outside speedRange, roughness, a short span and few moves refuse a map
only without a held-out test, which is refused unless the current map is itself implausible; with a
test they are flags, as are other anomalies.  Bins follow the model (angularSteps wide, from the CCW
hard stop); speeds are radians per step when written, as updateMotorMaps takes them.
"""
import numpy as np
import pandas as pd

from ics.cobraCharmer.recalib import mapchecks, mapdata, mapfit

LATEST = '2026-09-06'
OLD_WEIGHT = 0.3
LAM = 3.0
PRIOR_WEIGHT = 3.0
SUM_SCALE_RANGE = (0.97, 1.08)
WINDOW = 10
AXES = ('theta', 'phi')
DIRECTIONS = ('forward', 'reverse')
MIN_LATEST_MOVES = 30
MIN_HELD_SCANS = 3
LIMITS = dict(speedRange=(0.005, 0.5), hardSpeedRange=(0.002, 1.0), maxRough=0.2, minSpanFraction=0.75,
              minMoves=50, heldMargin=0.01)
FLAGS = dict(maxHeldWindowErr=0.15, maxChange=2.0, maxFwdRevRatio=2.0, maxPhiCcwExtrapolationDeg=10.0)


def fitMap(m, width, nBins, latest=LATEST, prior=None):
    """The method's fit of one cobra, axis and direction (`mapfit.fitProfile` output, plus sumScale and
    sumScaleClipped).

    The robust fit follows the typical move and runs a little low in steps, stalls being down-weighted;
    the profile is scaled so that the latest session's moves sum to their measured steps, as a long move
    does, by at most SUM_SCALE_RANGE: beyond it the excess is local sticking, which a uniform scale
    would spread over the whole range.
    """
    weights = {e: (1.0 if e == latest else OLD_WEIGHT) for e in m.session.unique()}
    f = mapfit.fitProfile(m, width, nBins, lam=LAM, scaleSessions=True, reference=latest,
                          sessionWeights=weights, prior=prior,
                          priorWeight=PRIOR_WEIGHT if prior is not None else 0.0)
    f['sumScale'], f['sumScaleClipped'] = np.nan, False
    last = m[m.session == latest]
    if f['span'][0] is not None and len(last):
        predicted = mapfit.predictSteps(last, f['s'], width).sum()
        if predicted > 0:
            k = last.steps.sum() / predicted
            clipped = float(np.clip(k, *SUM_SCALE_RANGE))
            f['s'] = f['s'] * clipped
            f['sumScale'], f['sumScaleClipped'] = k, clipped != k
    return f


def medianOutsideSpan(s, span):
    """`s` (steps per degree per bin) with the bins outside `span` (first, last measured bin) at the median
    of the bins inside it."""
    k0, k1 = span
    if k0 is None:
        return s
    out = np.array(s, dtype=float)
    level = np.median(out[k0:k1 + 1])
    out[:k0], out[k1 + 1:] = level, level
    return out


def latestSession(m):
    """The latest session with at least MIN_LATEST_MOVES moves, else the latest one."""
    counts = m.session.value_counts()
    good = sorted(counts.index[counts >= MIN_LATEST_MOVES])
    return good[-1] if good else max(counts.index)


def _ordered(test):
    """Moves of a held-out scan in acquisition order within each sweep."""
    fw = test[test.direction == 'forward'].sort_values('start')
    rv = test[test.direction == 'reverse'].sort_values('start', ascending=False)
    return pd.concat([fw, rv])


def heldOut(m, width, nBins, sOld, latest):
    """Each latest-session scan held out in turn, predicted by the map fitted without it and by the
    current map sOld; with fewer than MIN_HELD_SCANS latest-session scans, each scan of any session.
    Both maps predict the held-out steps as they are, without a session scale.

    Returns
    -------
    `dict`
        nScans; heldFrom: 'latest' or 'all' sessions; perMove / perMoveCurrent: median |relative
        error| of single moves; window / windowCurrent: median |relative error| of the steps of WINDOW
        consecutive moves; sweep / sweepCurrent: mean |relative error| of whole sweeps; bias: mean
        signed sweep error of the new map.  NaNs with fewer than MIN_HELD_SCANS scans in all.
    """
    nan = dict(nScans=0, heldFrom='', perMove=np.nan, perMoveCurrent=np.nan, window=np.nan,
               windowCurrent=np.nan, sweep=np.nan, sweepCurrent=np.nan, bias=np.nan)
    runs, heldFrom = sorted(m[m.session == latest].run.unique()), 'latest'
    if len(runs) < MIN_HELD_SCANS:
        runs, heldFrom = sorted(m.run.unique()), 'all'
    if len(runs) < MIN_HELD_SCANS:
        return nan
    moveNew, moveCur, winNew, winCur, sweepNew, sweepCur = [], [], [], [], [], []
    for run in runs:
        test, train = _ordered(m[m.run == run]), m[m.run != run]
        f = fitMap(train, width, nBins, latest=latest, prior=sOld)
        if f['span'][0] is None or not np.all(np.isfinite(f['s'])):
            continue
        n = test.steps.to_numpy(float)
        p = mapfit.predictSteps(test, f['s'], width)
        q = mapfit.predictSteps(test, sOld, width)
        moveNew += list((n - p) / n)
        moveCur += list((n - q) / n)
        groups = np.arange(len(n)) // WINDOW
        for g in np.unique(groups):
            sel = groups == g
            if sel.sum() == WINDOW:
                winNew.append((n[sel].sum() - p[sel].sum()) / n[sel].sum())
                winCur.append((n[sel].sum() - q[sel].sum()) / n[sel].sum())
        sweepNew.append((n.sum() - p.sum()) / n.sum())
        sweepCur.append((n.sum() - q.sum()) / n.sum())
    if not sweepNew:
        return nan
    med = lambda v: float(np.median(np.abs(v))) if len(v) else np.nan
    return dict(nScans=len(sweepNew), heldFrom=heldFrom, perMove=med(moveNew), perMoveCurrent=med(moveCur),
                window=med(winNew), windowCurrent=med(winCur), sweep=float(np.mean(np.abs(sweepNew))),
                sweepCurrent=float(np.mean(np.abs(sweepCur))), bias=float(np.mean(sweepNew)))


def rangeOf(model, cobraId, axis):
    """Angular range [deg] the cobra moves through on an axis, from the model's hard stops."""
    i = cobraId - 1
    if axis == 'theta':
        r = np.mod(model.tht1[i] - model.tht0[i], 2 * np.pi)
        return np.rad2deg(r + 2 * np.pi if r < np.pi / 4 else r)
    return np.rad2deg(model.phiOut[i] - model.phiIn[i])


def endAngles(model, frames, axisOf, cobraIds):
    """`mapdata.endAngles` of `frames`, a cobra never seen at both stops of a scan getting its model
    range (`rangeOf`; 1.5 deg robust sigma against the scans' own, 0.3-0.4 deg for theirs).

    Returns
    -------
    `dict`
        axis -> `pandas.Series` of degrees by cobraId; and `dict` axis -> cobraIds given the model's.
    """
    measured = mapdata.endAngles(frames, axisOf)
    out, fallback = {}, {}
    for axis in AXES:
        a = measured.get(axis, pd.Series(dtype=float))
        missing = [c for c in cobraIds if c not in a.index]
        fromModel = pd.Series([rangeOf(model, c, axis) for c in missing], index=missing, dtype=float)
        out[axis] = pd.concat([a, fromModel])
        fallback[axis] = missing
    return out, fallback


def currentImplausible(sOld, rangeDeg, width):
    """Whether the current map is broken: more than 10% of its bins within the range outside the
    plausible speeds."""
    n = int(np.ceil(rangeDeg / width))
    with np.errstate(divide='ignore'):
        v = 1.0 / sOld[:n]
    bad = ~np.isfinite(v) | (v < LIMITS['speedRange'][0]) | (v > LIMITS['speedRange'][1])
    return bad.mean() > 0.1


def acceptance(f, sOld, width, rangeDeg, held, nMoves, axis, latest, expectedLatest=LATEST):
    """Checks of one fitted map; dict with ok, reasons (refusals), flags (not refusing) and the values
    checked.  A map whose latest session is not `expectedLatest` is flagged 'stale reference'."""
    if f['span'][0] is None or not np.all(np.isfinite(f['s'])):
        return dict(ok=False, reasons='no fit', flags='', **held)
    p = mapchecks.plausibility(f['s'], f['span'], width)
    lo, hi = f['span']
    spanFraction = min((hi + 1) * width, rangeDeg) / rangeDeg - lo * width / rangeDeg
    change = np.median(f['s'][lo:hi + 1] / sOld[lo:hi + 1])
    broken = currentImplausible(sOld, rangeDeg, width)
    reasons, flags = [], []
    # refuse only without a held-out test; with one, the test decides and these are flags
    soft = []
    if p['vMin'] < LIMITS['speedRange'][0] or p['vMax'] > LIMITS['speedRange'][1]:
        soft.append('speed range')
    if p['rough'] > LIMITS['maxRough']:
        soft.append('rough')
    if spanFraction < LIMITS['minSpanFraction']:
        soft.append('span')
    if nMoves < LIMITS['minMoves']:
        soft.append('few moves')
    if p['vMin'] < LIMITS['hardSpeedRange'][0] or p['vMax'] > LIMITS['hardSpeedRange'][1]:
        reasons.append('speed out of hard range')
    tested = held['nScans'] > 0
    (flags if tested else reasons).extend(soft)
    if tested and not broken:
        m = LIMITS['heldMargin']
        windowWorse = not held['window'] <= held['windowCurrent'] + m          # True when NaN: no window
        if held['perMove'] > held['perMoveCurrent'] + m and windowWorse:
            reasons.append('worse than current')
    if tested and held['heldFrom'] == 'all':
        flags.append('held out over all sessions')
    if not tested:
        if broken:
            flags.append('no held-out check')
        else:
            reasons.append('no held-out check')
    if tested and held['window'] > FLAGS['maxHeldWindowErr']:
        flags.append('held-out error')
    if latest != expectedLatest:
        flags.append('stale reference')
    if f.get('sumScaleClipped'):
        flags.append('sum scale clipped')
    if broken:
        flags.append('current map broken')
    if not (1 / FLAGS['maxChange'] <= change <= FLAGS['maxChange']):
        flags.append('large change')
    if axis == 'phi' and lo * width > FLAGS['maxPhiCcwExtrapolationDeg']:
        flags.append('phi CCW extrapolated')
    return dict(ok=not reasons, reasons=','.join(reasons), flags=','.join(flags), spanFraction=spanFraction,
                spanLoDeg=lo * width, change=change, rough=p['rough'], vMin=p['vMin'], vMax=p['vMax'],
                rms=f['rms'], currentBroken=broken, **held)


def buildCobra(model, cobraId, moves, expectedLatest=LATEST):
    """Fits and acceptance of the four maps of one cobra (`acceptance` for `expectedLatest`).

    Returns
    -------
    maps : `dict`
        (axis, direction) -> s (steps per degree per bin) of the accepted fit, or None.
    report : `list` of `dict`
        One row per map: acceptance values, nMoves, sessions.
    fits : `dict`
        (axis, direction) -> the fit, accepted or not.
    """
    width = np.rad2deg(model.angularSteps[cobraId - 1])
    nBins = model.motorMapSteps
    maps, report, fits = {}, [], {}
    for axis in AXES:
        for direction in DIRECTIONS:
            m = moves[(moves.axis == axis) & (moves.direction == direction)]
            key = (axis, direction)
            sOld = mapfit.mapFromModel(model, cobraId, axis, direction)
            if len(m) < 10:
                maps[key] = None
                report.append(dict(cobraId=cobraId, axis=axis, direction=direction, nMoves=len(m), ok=False,
                                   reasons='no data', flags=''))
                continue
            latest = latestSession(m)
            f = fitMap(m, width, nBins, latest=latest, prior=sOld)
            fits[key] = f
            held = heldOut(m, width, nBins, sOld, latest)
            a = acceptance(f, sOld, width, rangeOf(model, cobraId, axis), held, len(m), axis, latest,
                           expectedLatest=expectedLatest)
            a.update(sumScale=f.get('sumScale', np.nan))
            maps[key] = f['s'] if a['ok'] else None
            report.append(dict(cobraId=cobraId, axis=axis, direction=direction, nMoves=len(m), latest=latest,
                               sessions=m.session.nunique(), **a))
    for axis in AXES:
        rows = [r for r in report if r['axis'] == axis]
        # forward against reverse over the bins both spans cover
        fw, rv = fits.get((axis, 'forward')), fits.get((axis, 'reverse'))
        if fw is not None and rv is not None and fw['span'][0] is not None and rv['span'][0] is not None:
            lo, hi = max(fw['span'][0], rv['span'][0]), min(fw['span'][1], rv['span'][1])
            if hi > lo:
                ratio = float(np.median(fw['s'][lo:hi + 1] / rv['s'][lo:hi + 1]))
                for r in rows:
                    r['fwdRevRatio'] = ratio
                    if not (1 / FLAGS['maxFwdRevRatio'] <= ratio <= FLAGS['maxFwdRevRatio']):
                        r['flags'] = ','.join(x for x in (r.get('flags'), 'fwd/rev') if x)
        # one direction replaced, the other kept
        if sum(maps[(axis, d)] is not None for d in DIRECTIONS) == 1:
            for r in rows:
                r['flags'] = ','.join(x for x in (r.get('flags'), 'mixed directions') if x)
    return maps, report, fits


def toRadPerStep(s, width):
    """Speeds [rad/step] of a steps-per-degree profile."""
    return np.deg2rad(1.0 / s)
