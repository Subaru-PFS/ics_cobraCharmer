"""Slow motor maps from per-frame tables: moves, speeds per angular bin, stacks over scans.

Speeds are in degrees per step, binned in the model's angular bins (angularSteps wide, from
the CCW hard stop), for the forward and reverse directions separately.
"""
import datetime

import numpy as np
import pandas as pd

DIRECTIONS = ('forward', 'reverse')
OBSERVING_GAP_DAYS = 10
"""Scans further apart than this belong to different observing runs."""


def moves(table):
    """Moves between consecutive frames of one sweep, both found, neither resting at a stop.

    Parameters
    ----------
    table : `pandas.DataFrame`
        `frames.scanFrames` output of one scan (any number of cobras).

    Returns
    -------
    `pandas.DataFrame`
        cobraId, direction, start and end (degrees from the CCW stop), steps (unsigned) and speed
        (degrees per step, unsigned).
    """
    out = []
    for cobraId, t in table.groupby('cobraId', sort=False):
        t = t.reset_index(drop=True)
        p = t.shift(1)
        sweep = t.role.isin(DIRECTIONS)
        sameSweep = (t.k == 0) | (p.role == t.role)
        ok = sweep & sameSweep & t.found & p.found.eq(True) & ~t.atStop & ~p.atStop.eq(True)
        m = pd.DataFrame(dict(cobraId=cobraId, direction=t.role[ok], start=p.angle[ok], end=t.angle[ok],
                              steps=t.steps[ok].abs()))
        out.append(m)
    m = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=['cobraId', 'direction', 'start', 'end', 'steps'])
    return m.assign(speed=(m.end - m.start).abs() / m.steps)


def binSpeeds(m, width, nBins):
    """Speed per angular bin of one cobra's moves: the mean of the speeds of the moves crossing
    the bin, weighted by the angle each spends in it.

    Parameters
    ----------
    m : `pandas.DataFrame`
        `moves` rows of one cobra.
    width : `float`
        Bin width, degrees.
    nBins : `int`

    Returns
    -------
    `pandas.DataFrame`
        One row per bin and direction: bin, centre (degrees), direction, speed (NaN where no move
        crossed it) and cover (degrees of moves in the bin).
    """
    edges = np.arange(nBins + 1) * width
    out = []
    for direction in DIRECTIONS:
        sel = m[m.direction == direction]
        a = np.minimum(sel.start, sel.end).to_numpy()
        b = np.maximum(sel.start, sel.end).to_numpy()
        overlap = np.clip(np.minimum(b[:, None], edges[None, 1:]) - np.maximum(a[:, None], edges[None, :-1]), 0, None)
        cover = overlap.sum(axis=0)
        with np.errstate(invalid='ignore'):
            speed = (overlap * sel.speed.to_numpy()[:, None]).sum(axis=0) / cover
        out.append(pd.DataFrame(dict(bin=np.arange(nBins), centre=0.5 * (edges[1:] + edges[:-1]), direction=direction,
                                     speed=np.where(cover > 0, speed, np.nan), cover=cover)))
    return pd.concat(out, ignore_index=True)


def observingRuns(dates, gap=OBSERVING_GAP_DAYS):
    """Label of the observing run of each date: its first date, runs being separated by more
    than `gap` days without a scan.

    Parameters
    ----------
    dates : sequence of `datetime.date`

    Returns
    -------
    `list` of `str`, 'YYYY-MM-DD', one per date.
    """
    order = sorted(set(dates))
    start, label = {}, None
    for i, d in enumerate(order):
        if i == 0 or (d - order[i - 1]).days > gap:
            label = d.isoformat()
        start[d] = label
    return [start[d] for d in dates]


def stack(bins):
    """Stack of the bin speeds of several scans: per cobra, bin and direction, the mean speed
    weighted by cover, the scans covering the bin, and their spread (standard deviation).

    Parameters
    ----------
    bins : `pandas.DataFrame`
        `binSpeeds` rows with cobraId and run columns.
    """
    covered = bins[bins.cover > 0].assign(w=lambda t: t.speed * t.cover)
    g = covered.groupby(['cobraId', 'bin', 'centre', 'direction'])
    out = g.agg(w=('w', 'sum'), cover=('cover', 'sum'), scans=('run', 'nunique'), spread=('speed', 'std'))
    return out.assign(speed=out.w / out.cover).drop(columns='w').reset_index()


def toModel(stacked, model, axis, cobraIds):
    """Per-bin speeds for pfiDesign.updateMotorMaps: the stacked speeds where measured, the
    model's in-use slow map elsewhere.

    Parameters
    ----------
    stacked : `pandas.DataFrame`
        `stack` output for one axis.
    model : `ics.cobraCharmer.pfiDesign.PFIDesign`
    axis : `str`
        'theta' or 'phi'.
    cobraIds : iterable of `int`
        Cobras whose maps are replaced.

    Returns
    -------
    forward, reverse : `numpy.ndarray`
        (nCobras, motorMapSteps) speeds in radians per step.
    """
    width = model.angularSteps
    stepsF, stepsR = (model.S1Pm, model.S1Nm) if axis == 'theta' else (model.S2Pm, model.S2Nm)
    fwd = width[:, None] / stepsF
    rev = width[:, None] / stepsR
    wanted = stacked[stacked.cobraId.isin(list(cobraIds))]
    for direction, arr in (('forward', fwd), ('reverse', rev)):
        sel = wanted[wanted.direction == direction]
        arr[sel.cobraId.to_numpy() - 1, sel.bin.to_numpy()] = np.radians(sel.speed.to_numpy())
    return fwd, rev


def runDates(runs):
    """HST date of each run directory name YYYYMMDD_NNN."""
    return [datetime.datetime.strptime(r[:8], '%Y%m%d').date() for r in runs]
