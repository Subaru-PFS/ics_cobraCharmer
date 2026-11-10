"""What the scans say needs doing: on-times to recalibrate, maps to replace, cobra status to change.

Nothing here changes the model: each function returns the cobras concerned with the evidence.
"""
import numpy as np
import pandas as pd

TARGET_SPEED_DEG = 0.06
"""Slow speed the on-time search calibrates every motor to, degrees per step (cobraCoach
engineer thetaOnTimeSearch / phiOnTimeSearch speeds[0])."""
ONTIME_TOLERANCE = 0.25
"""Relative departure of a motor's median slow speed from TARGET_SPEED_DEG beyond which its
on-time needs recalibrating before new maps are taken."""
MAP_TOLERANCE = 0.15
"""Relative departure of the measured map from the map in use, median over the covered bins,
beyond which the map should be replaced."""
NO_MOTION_MM = 0.2
"""Distance from its anchor under which an anchored fibre is taken not to have moved."""
ROTATING_ARC_DEG = 180.0
"""Arc a theta fit must cover for a partial sweep to count as an arm that rotates, its range cut
short (by a neighbour, say), rather than as a failure."""
BROKEN_SHARE = 0.5
"""Share of an observing run's scans a motor must fail in to be proposed broken: such a cobra
should not be given targets."""
MIN_INTERMITTENT = 2
"""Fewest failed scans for a motor failing in under BROKEN_SHARE of them to be reported as
intermittent: a single failure is as likely the scan's (a neighbour left unfolded) as the
motor's."""


def motorSpeeds(moves):
    """Median slow speed per motor and direction over a set of scans.

    Parameters
    ----------
    moves : `pandas.DataFrame`
        `maps.moves` rows with axis and observing (observing run) columns.

    Returns
    -------
    `pandas.DataFrame`
        observing, axis, cobraId, direction, speed (median, degrees per step), nMoves, ratio
        (speed / TARGET_SPEED_DEG) and onTimeOff (|ratio - 1| > ONTIME_TOLERANCE).
    """
    g = moves.groupby(['observing', 'axis', 'cobraId', 'direction'])
    out = g.speed.agg(speed='median', nMoves='size').reset_index()
    out['ratio'] = out.speed / TARGET_SPEED_DEG
    out['onTimeOff'] = (out.ratio - 1).abs() > ONTIME_TOLERANCE
    return out


def mapAgreement(stacked, inUse):
    """How far each measured map is from the map in use.

    Parameters
    ----------
    stacked : `pandas.DataFrame`
        `maps.stack` rows with axis and observing columns.
    inUse : `pandas.DataFrame`
        axis, cobraId, bin, direction, speed (degrees per step) of the model in use.

    Returns
    -------
    `pandas.DataFrame`
        observing, axis, cobraId, direction, ratio (median over the covered bins of measured
        over in use), nBins and remap (|ratio - 1| > MAP_TOLERANCE).
    """
    j = stacked.merge(inUse, on=['axis', 'cobraId', 'bin', 'direction'], suffixes=('', 'InUse'))
    j = j[np.isfinite(j.speed) & (j.speedInUse > 0)]
    g = j.assign(r=j.speed / j.speedInUse).groupby(['observing', 'axis', 'cobraId', 'direction'])
    out = g.r.agg(ratio='median', nBins='size').reset_index()
    out['remap'] = (out.ratio - 1).abs() > MAP_TOLERANCE
    return out


def thetaFailed(fits):
    """True for the theta-scan fits (`theta.thetaCentres` rows) where theta did not rotate as
    commanded: any outcome but ok, except a partial sweep still covering ROTATING_ARC_DEG."""
    rotating = (fits.outcome == 'partialArc') & (fits.arcDeg >= ROTATING_ARC_DEG)
    return ~fits.ok & ~rotating


def phiFailed(fits):
    """True for the phi-scan fits (`phi.phiCircles` rows) of anchored fibres that stayed within
    NO_MOTION_MM of their anchor; NaN-free: fibres without an anchor are False."""
    return (fits.travelMm < NO_MOTION_MM).fillna(False)


def statusProposals(thetaFits, phiFits, visible, isGood):
    """Cobra status changes the scans of one observing run support.

    Parameters
    ----------
    thetaFits : `pandas.DataFrame`
        `theta.thetaCentres` rows of the run's theta scans, with a run column.
    phiFits : `pandas.DataFrame`
        `phi.phiCircles` rows of the run's phi scans, with a run column.
    visible : `pandas.DataFrame`
        run, cobraId, folded (bool): whether each cobra, driven or not, had a folded spot in a phi
        scan's begin frame (`phi.anchors` over every cobra).
    isGood : `pandas.Series`
        bool by cobraId: the model's COBRA_OK.

    Returns
    -------
    `pandas.DataFrame`
        cobraId, proposal and evidence.  For cobras the model drives: 'invisible' (no folded
        spot in any phi scan), 'brokenTheta' / 'brokenPhi' (failed in at least BROKEN_SHARE of
        the scans of their axis, `thetaFailed`, `phiFailed`), 'intermittentTheta' /
        'intermittentPhi' (failed in fewer, but at least MIN_INTERMITTENT).  Evidence counts
        the failed scans and their outcomes.  For cobras it does not drive, 'retest':
        fibre seen folded in every phi scan, motors untested since they are not driven.
    """
    rows = []
    seen = visible.groupby('cobraId').folded.agg(['sum', 'size'])
    for cobraId, s in seen.iterrows():
        if isGood.get(cobraId, False) and s['sum'] == 0:
            rows.append(dict(cobraId=cobraId, proposal='invisible', evidence=f'no folded spot in {s["size"]} phi scans'))
        elif not isGood.get(cobraId, True) and s['sum'] == s['size']:
            rows.append(dict(cobraId=cobraId, proposal='retest',
                             evidence=f'fibre seen folded in all {s["size"]} phi scans; motors untested (not driven)'))
    invisible = set(seen.index[seen['sum'] == 0])
    for axis, fits, failed in (('Theta', thetaFits, thetaFailed), ('Phi', phiFits, phiFailed)):
        if not len(fits):
            continue
        f = fits.assign(failed=failed(fits))
        share = f.groupby('cobraId').failed.agg(['sum', 'size'])
        for cobraId, s in share[share['sum'] > 0].iterrows():
            broken = s['sum'] >= BROKEN_SHARE * s['size']
            if cobraId in invisible or (not broken and s['sum'] < MIN_INTERMITTENT):
                continue
            outcomes = f[(f.cobraId == cobraId) & f.failed].outcome.value_counts()
            how = ', '.join(f'{o} x{n}' for o, n in outcomes.items())
            rows.append(dict(cobraId=cobraId, proposal=('broken' if broken else 'intermittent') + axis,
                             evidence=f'{axis.lower()} failed in {s["sum"]} of {s["size"]} {axis.lower()} scans ({how})'))
    return pd.DataFrame(rows, columns=['cobraId', 'proposal', 'evidence']).sort_values(['proposal', 'cobraId'],
                                                                                         ignore_index=True)
