"""Motor-map scans of 2026 as moves: loading the per-scan frame tables of the rebuild.

A frame table (`frames.scanFrames`, one per scan) holds every cobra's frames: role (begin, forward,
end, reverse), angle (degrees from the CCW hard stop), steps of the move into the frame, atStop.
Moves are those of `ics.cobraCharmer.motormaps.maps.moves`: consecutive frames of one sweep, both
found, neither at a stop; a move whose angle did not progress in its sweep's direction (a stall seen
through the measurement noise) is dropped.  With withDepartures, the moves leaving a hard stop (begin
or end frame to the sweep's first frame) are added; they include the release of the stop's
displacement, and made the maps' prediction of moves from home worse, so they are off by default.
"""
import pathlib

import numpy as np
import pandas as pd

from ics.cobraCharmer.motormaps import maps

OBSERVING_GAP_DAYS = maps.OBSERVING_GAP_DAYS


def runDate(run):
    """`pandas.Timestamp` of a run directory name YYYYMMDD_NNN."""
    return pd.Timestamp(run[:8])


def loadFrames(path, cobraIds=None):
    """Frame tables, a file, a directory of <run>.csv.gz or a list of either, optionally restricted
    to cobraIds.

    Returns
    -------
    `pandas.DataFrame`
        The frame columns plus run, date and source (the directory or file read).
    """
    paths = [pathlib.Path(p) for p in (path if isinstance(path, (list, tuple)) else [path])]
    out = []
    for p in paths:
        for f in (sorted(p.glob('*.csv.gz')) if p.is_dir() else [p]):
            t = pd.read_csv(f)
            if cobraIds is not None:
                t = t[t.cobraId.isin(cobraIds)]
            if 'run' not in t:
                t['run'] = f.name.split('.')[0]
            out.append(t.assign(source=str(p)))
    t = pd.concat(out, ignore_index=True)
    for col in ('found', 'atStop', 'ambiguous'):
        t[col] = t[col].astype(str) == 'True'
    t['date'] = t.run.map(runDate)
    return t


def sessions(dates):
    """Observing-run label of each date (its first date), runs separated by more than
    OBSERVING_GAP_DAYS without a scan, as the rebuild groups them."""
    dates = list(pd.to_datetime(dates).date)
    return maps.observingRuns(dates, gap=OBSERVING_GAP_DAYS)


def departures(t):
    """Moves leaving a hard stop: begin -> first forward frame, end -> first reverse frame, per cobra.

    Parameters
    ----------
    t : `pandas.DataFrame`
        One scan's frames, sorted by cobraId and frame.
    """
    out = []
    for stopRole, sweep in (('begin', 'forward'), ('end', 'reverse')):
        stop = t[(t.role == stopRole) & t.found].groupby('cobraId').first()
        first = t[(t.role == sweep) & (t.k == 0) & t.found & ~t.atStop].groupby('cobraId').first()
        both = stop.join(first, lsuffix='Stop', how='inner')
        out.append(pd.DataFrame(dict(cobraId=both.index, direction=sweep, start=both.angleStop,
                                     end=both.angle, steps=both.steps.abs())))
    m = pd.concat(out, ignore_index=True)
    return m.assign(speed=(m.end - m.start).abs() / m.steps, departure=True)


def endAngles(frames, axisOf):
    """Median angle of the end frame (the far hard stop) per axis and cobra, over the scans whose
    begin and end frames were both found.

    Returns
    -------
    `dict`
        axis -> `pandas.Series` of degrees by cobraId.
    """
    rows = []
    for run, t in frames.groupby('run'):
        b = t[(t.role == 'begin') & t.found].cobraId
        e = t[(t.role == 'end') & t.found & t.cobraId.isin(b)]
        rows.append(e[['cobraId', 'angle']].assign(axis=axisOf[run]))
    a = pd.concat(rows, ignore_index=True)
    return {axis: g.groupby('cobraId').angle.median() for axis, g in a.groupby('axis')}


def anchor(table, endAngle):
    """One scan's frames with an `anchored` column: True where the cobra's begin frame was found
    (angles from the CCW stop already), or where its end frame was found and `endAngle` (degrees by
    cobraId) is known, its angles then shifted to put the end frame there."""
    begun = set(table.cobraId[(table.role == 'begin') & table.found])
    ended = table[(table.role == 'end') & table.found & ~table.cobraId.isin(begun)]
    end = ended.groupby('cobraId').angle.first()
    shift = (endAngle.reindex(end.index) - end).dropna()
    out = table.assign(anchored=table.cobraId.isin(begun) | table.cobraId.isin(shift.index))
    out['angle'] = out.angle + out.cobraId.map(shift).fillna(0.0)
    return out


def scanMoves(frames, axisOf, withDepartures=False, endAngle=None):
    """Moves of every scan, labelled with run, axis, date and session.

    Parameters
    ----------
    frames : `pandas.DataFrame`
        `loadFrames` output.
    axisOf : `dict`
        run -> 'theta' or 'phi'.
    endAngle : `dict`, optional
        `endAngles` output: a cobra whose begin frame was not found is then anchored at its end
        frame (`anchor`); without it, such a cobra's moves are left out of that scan.

    Returns
    -------
    `pandas.DataFrame`
        cobraId, run, axis, date, session, direction, start, end (degrees from the CCW stop),
        steps (unsigned), speed (degrees per step), departure (the move leaves a hard stop).
    """
    out = []
    for run, t in frames.groupby('run'):
        if endAngle is None:
            keep = t[(t.role == 'begin') & t.found].cobraId.unique()
        else:
            t = anchor(t, endAngle.get(axisOf[run], pd.Series(dtype=float)))
            keep = t[t.anchored].cobraId.unique()
        t = t[t.cobraId.isin(keep)].sort_values(['cobraId', 'frame'])
        m = maps.moves(t).assign(departure=False)
        if withDepartures:
            m = pd.concat([m, departures(t)], ignore_index=True)
        out.append(m.assign(run=run, axis=axisOf[run]))
    m = pd.concat(out, ignore_index=True)
    progress = np.where(m.direction == 'forward', 1, -1) * (m.end - m.start)
    m = m[(m.steps > 0) & (progress > 0)]
    m['date'] = m.run.map(runDate)
    runDates = m.drop_duplicates('run').set_index('run').date
    label = dict(zip(runDates.index, sessions(runDates.to_numpy())))
    m['session'] = m.run.map(label)
    return m.reset_index(drop=True)


def runAxes(scansTable):
    """run -> axis from the rebuild's scans.csv."""
    return dict(zip(scansTable.run, scansTable.axis))
