"""Per-cobra diagnostic of an observing run's scans: for theta and phi, a level, a diagnostic and
its cause.

Levels: 'green' calibrated; 'orange' calibrated with a caveat (speed off target, speed drifting
since an earlier observing run, partial map, failures in several scans), or not calibrated for a
reason other than the motor (an XML L2 the measured phi radius contradicts, a cobra not measured
from its CCW stop); 'red' the motor does not move as expected; 'grey' not driven by the model.
"""
import numpy as np
import pandas as pd

SPEED_BAND = (0.6, 1.4)
"""Measured median slow speed over qa.TARGET_SPEED_DEG outside which a calibrated motor is flagged."""
DRIFT_TOLERANCE = 0.15
"""Relative change of a motor's median slow speed since an earlier observing run, at the same
on-time, beyond which it is flagged as drifting."""
MAP_SHARE = 0.9
"""Share of the fleet's typical map span under which a calibrated map is flagged partial."""
NO_MAP_SHARE = 0.75
"""Share of the typical map span under which an axis is not calibrated."""
HIGH_ONTIME_PCT = 90
"""On-time percentile (fleet rank of the larger of the forward and reverse slow on-times) from
which a motor is taken to have been pushed already by the on-time search."""
L2_ARC_DEG = 150
"""Least median arc for a phi arm whose fits are rejected for their radius to count as moving."""
L2_SCATTER_MM = 0.01
"""Largest scatter of the phi radius over scans for it to be taken as the arm's true L2."""

LEVELS = ['green', 'orange', 'red', 'grey']
COLUMNS = ['cobraId'] + [f'{axis}{part}' for axis in ('theta', 'phi') for part in ('Level', 'Diag', 'Cause')]


def mapSpans(stacked, widths):
    """Degrees each cobra's map covers in its less covered direction: the bins covered by half
    their width at least, by cobraId."""
    m = stacked[stacked.cover >= 0.5 * stacked.cobraId.map(widths)]
    if m.empty:
        return pd.Series(dtype=float)
    n = m.groupby(['cobraId', 'direction']).bin.size().unstack().min(axis=1)
    return n * widths.reindex(n.index)


def speedHistory(speeds, axis, observing):
    """Median slow speed over target per motor in each observing run up to `observing`.

    Returns
    -------
    `pandas.DataFrame`
        Index (cobraId, direction), one column per observing run, oldest first.
    """
    s = speeds[(speeds.axis == axis) & (speeds.observing <= observing)]
    return s.pivot_table(index=['cobraId', 'direction'], columns='observing', values='ratio').sort_index(axis=1)


def drift(history, observing):
    """Largest relative change of each motor's speed in `observing` from an earlier run, and that
    run, by cobraId: (change, run, then, now) of the direction that changed most; empty without an
    earlier run."""
    earlier = [c for c in history.columns if c < observing]
    if observing not in history.columns or not earlier:
        return pd.DataFrame(columns=['change', 'since', 'then', 'now'])
    now = history[observing]
    change = (history[earlier].rdiv(now, axis=0) - 1).dropna(how='all')
    worst = change.abs().idxmax(axis=1)
    rows = [dict(cobraId=c, direction=d, since=r, change=change.at[(c, d), r], then=history.at[(c, d), r], now=now[(c, d)])
            for (c, d), r in worst.items()]
    t = pd.DataFrame(rows)
    if t.empty:
        return pd.DataFrame(columns=['change', 'since', 'then', 'now'])
    return t.loc[t.groupby('cobraId').change.apply(lambda x: x.abs().idxmax())].set_index('cobraId')


def outcomeText(fits):
    bad = fits[fits.outcome != 'ok'].outcome.value_counts()
    return ', '.join(f'{o} x{n}' for o, n in bad.items())


def axisDiagnostic(axis, fits, span, typical, speed, onTimePct, l2, proposals, moved=None):
    """Level, diagnostic and cause of one driven cobra's axis.

    Parameters
    ----------
    axis : `str`
    fits : `pandas.DataFrame`
        The cobra's fits in the run's scans of `axis`.
    span, typical : `float`
        Degrees its map covers (NaN without a map), and the fleet's median.
    speed : `dict`
        forward, reverse: median slow speed over target (NaN where not measured).
    onTimePct : `float`
    l2 : `float`
        The model's L2, mm.
    proposals : `set`
        `qa.statusProposals` proposals for the cobra.
    moved : `pandas.Series` or None
        `drift` row: change, since, then, now.
    """
    n, nOk = len(fits), int(fits.ok.sum())
    fwd, rev = speed.get('forward', np.nan), speed.get('reverse', np.nan)
    measured = np.isfinite(fwd) or np.isfinite(rev)
    speedText = f'speed x{fwd:.2f} fwd / x{rev:.2f} rev' if measured else 'no speed measured'
    onText = f'on-time p{onTimePct:.0f}'
    slowest = np.nanmin([fwd, rev]) if measured else np.nan
    driftText = None
    if moved is not None and abs(moved.change) > DRIFT_TOLERANCE:
        driftText = f'speed x{moved.then:.2f} in {moved.since}, now x{moved.now:.2f} ({moved.change:+.0%})'
    cap = axis.capitalize()

    if 'invisible' in proposals:
        return 'red', 'fibre not seen', 'no folded spot in any phi scan, though the model drives it'
    if (axis == 'phi' and n and (fits.outcome == 'radiusOff').mean() > 0.5 and fits.arcDeg.median() > L2_ARC_DEG
            and fits.radius.std() < L2_SCATTER_MM):
        r = fits.radius.median()
        return 'orange', 'moves fine, radius rejected', f'measured L2 {r:.3f} mm, XML {l2:.3f} mm ({r - l2:+.3f}): update L2'

    def withDrift(cause):
        return cause + (f'; {driftText}' if driftText else '')

    calibrated = n and nOk / n >= 0.5 and np.isfinite(span) and span >= NO_MAP_SHARE * typical
    if not calibrated:
        if f'broken{cap}' in proposals:
            return 'red', 'broken', withDrift(f'failed in {n - nOk} of {n} scans ({outcomeText(fits)}); {onText}')
        if n and fits.outcome.isin(['fewPoints', 'noMovingSpot', 'lost', 'noAnchor']).mean() > 0.5:
            hint = 'already high: mechanical' if onTimePct >= HIGH_ONTIME_PCT else 'try an on-time search'
            return 'red', 'barely moves', withDrift(f'{outcomeText(fits)}; {onText}, {hint}')
        if n and nOk / n >= 0.5 and not np.isfinite(span):
            return 'orange', 'no map', f'{nOk}/{n} scans ok but no move measured from the CCW stop (begin frame not identified)'
        reach = f'map {span:.0f} of {typical:.0f} deg' if np.isfinite(span) else f'arc {fits.arcDeg.median():.0f} deg'
        if onTimePct >= HIGH_ONTIME_PCT:
            return 'red', 'partial sweep', withDrift(f'{reach}; {onText}, already high: weak or obstructed')
        if not measured or slowest < SPEED_BAND[0]:
            return 'red', 'slow motor', withDrift(f'{reach}, {speedText}; {onText}: under-driven, rerun the on-time search')
        return 'red', 'partial sweep', withDrift(f'{reach}, {speedText}; {onText}: limited range')

    notes, diag = [], None
    if f'intermittent{cap}' in proposals or n - nOk >= 2:
        diag = 'intermittent'
        notes.append(f'failed in {n - nOk} of {n} scans ({outcomeText(fits)})')
    if span < MAP_SHARE * typical:
        diag = diag or 'partial map'
        notes.append(f'map {span:.0f} of {typical:.0f} deg')
    if driftText:
        diag = diag or 'speed drifting'
        notes.append(driftText)
    if measured and (slowest < SPEED_BAND[0] or np.nanmax([fwd, rev]) > SPEED_BAND[1]):
        diag = diag or 'speed off target'
        notes.append(f'{speedText}; {onText}')
    if diag is None:
        return 'green', 'calibrated', f'{nOk}/{n} scans ok, {speedText}'
    return 'orange', diag, '; '.join(notes)


def diagnose(out, model, observing):
    """Diagnostic of every cobra in one observing run of `rebuild.rebuild`'s output.

    Parameters
    ----------
    out : `dict` of `pandas.DataFrame`
        `rebuild.rebuild` output (thetaFits, phiFits, maps, speeds, status); the speeds of
        earlier observing runs, if any, give the drift.
    model : `rebuild.Model`
    observing : `str`

    Returns
    -------
    `pandas.DataFrame`
        One row per cobra of the model (COLUMNS).
    """
    widths, _ = model.binWidths()
    design = model.design
    status = out['status']
    proposals = status[status.observing == observing].groupby('cobraId').proposal.agg(set)
    bits = [(design.COBRA_INVISIBLE_MASK, 'invisible'), (design.COBRA_BROKEN_THETA_MASK, 'broken theta'),
            (design.COBRA_BROKEN_PHI_MASK, 'broken phi'), (design.FIBER_BROKEN_MASK, 'fibre broken')]
    perAxis = {}
    for axis in ('theta', 'phi'):
        f = out[f'{axis}Fits']
        f = f[f.observing == observing] if len(f) else f
        stacked = out['maps']
        stacked = stacked[(stacked.axis == axis) & (stacked.observing == observing)] if len(stacked) else stacked
        spans = mapSpans(stacked, widths) if len(stacked) else pd.Series(dtype=float)
        history = speedHistory(out['speeds'], axis, observing)
        fwd, rev = model.slowOnTimes(axis)
        perAxis[axis] = dict(fits=dict(tuple(f.groupby('cobraId'))) if len(f) else {}, spans=spans,
                             typical=spans.reindex(model.goodIds).median(),
                             speed=history[observing].unstack() if observing in history.columns else pd.DataFrame(),
                             drift=drift(history, observing),
                             onTimePct=np.maximum(fwd, rev).rank(pct=True) * 100)

    rows = []
    empty = pd.DataFrame(columns=['ok', 'outcome', 'arcDeg', 'radius'])
    for cobraId in model.centres.index:
        row = dict(cobraId=int(cobraId))
        props = proposals.get(cobraId, set())
        if not model.good[cobraId]:
            s = int(design.status[cobraId - 1])
            why = ', '.join(name for bit, name in bits if s & int(bit)) or f'status {s:#x}'
            seen = '; fibre seen folded in every phi scan' if 'retest' in props else ''
            row.update(thetaLevel='grey', thetaDiag='not driven', thetaCause=f'model status: {why}',
                       phiLevel='grey', phiDiag='not driven', phiCause=f'model status: {why}{seen}')
        else:
            for axis, a in perAxis.items():
                speed = a['speed'].loc[cobraId].to_dict() if cobraId in a['speed'].index else {}
                moved = a['drift'].loc[cobraId] if cobraId in a['drift'].index else None
                level, diag, cause = axisDiagnostic(axis, a['fits'].get(cobraId, empty), a['spans'].get(cobraId, np.nan),
                                                    a['typical'], speed, a['onTimePct'][cobraId], model.l2[cobraId],
                                                    props, moved=moved)
                row.update({f'{axis}Level': level, f'{axis}Diag': diag, f'{axis}Cause': cause})
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def summary(diag):
    """Count of each level and diagnostic, per axis, as text lines."""
    lines = []
    for axis in ('theta', 'phi'):
        counts = diag.groupby([f'{axis}Level', f'{axis}Diag']).size()
        levels = diag[f'{axis}Level'].value_counts().reindex(LEVELS).fillna(0).astype(int).to_dict()
        lines.append(f'  {axis} diagnostic: {levels}')
        for (level, d), n in counts.items():
            if level in ('orange', 'red'):
                lines.append(f'    {level} {d}: {n}')
    return lines
