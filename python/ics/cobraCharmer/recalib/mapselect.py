"""Two map builds (profiles.npz + report.csv each, `stages/s08_maps.py`) compared map by map, the
maps that differ judged on the convergence moves (`recalib.convergence`), and B's profiles with
chosen maps taken from A.
"""
import numpy as np
import pandas as pd

MARGIN = 0.005
"""B is kept unless its median |error| exceeds A's by more than this."""
MIN_MOVES = 30
"""Fewest convergence moves of a map for the comparison to decide."""
HELD = ['ok', 'nMoves', 'nScans', 'perMove', 'perMoveCurrent', 'window', 'windowCurrent', 'sweep',
        'sweepCurrent', 'bias', 'flags']
"""Report columns taken from A with its map."""


def loadBuild(path):
    """(profiles, report) of a build directory: the npz arrays as a dict, report.csv indexed by cobraId,
    axis and direction."""
    p = np.load(path / 'profiles.npz')
    report = pd.read_csv(path / 'report.csv').set_index(['cobraId', 'axis', 'direction'])
    return {k: p[k] for k in p.files}, report


def compare(a, b):
    """Map-by-map comparison of builds a and b (`loadBuild` outputs).

    Returns
    -------
    `pandas.DataFrame`
        Indexed by cobraId, axis, direction: same (profiles equal, or both NaN), maxRel (largest
        relative change), okA, okB, and nMoves, window, windowCurrent of each with suffix A / B.
    """
    (pa, ra), (pb, rb) = a, b
    assert (pa['cobraIds'] == pb['cobraIds']).all()
    rows = []
    for key in [k for k in pa if k != 'cobraIds']:
        axis, direction = key.split('_')
        for i, c in enumerate(pa['cobraIds']):
            sa, sb = pa[key][i], pb[key][i]
            same = ((np.isnan(sa).all() and np.isnan(sb).all())
                    or np.allclose(sa, sb, rtol=1e-12, equal_nan=True))
            d = np.nanmax(np.abs(sb / sa - 1)) if np.isfinite(sa).all() and np.isfinite(sb).all() else np.nan
            rows.append(dict(cobraId=c, axis=axis, direction=direction, same=same, maxRel=d,
                             okA=ra.loc[(c, axis, direction), 'ok'], okB=rb.loc[(c, axis, direction), 'ok']))
    t = pd.DataFrame(rows).set_index(['cobraId', 'axis', 'direction'])
    cols = ['nMoves', 'window', 'windowCurrent']
    return t.join(ra[cols].add_suffix('A')).join(rb[cols].add_suffix('B'))


def selectByConvergence(comparison, movesA, movesB, margin=MARGIN, minMoves=MIN_MOVES):
    """Per map that differs between the builds: keepB where B is not worse than A by more than `margin`
    in median |error| of the new system over at least `minMoves` convergence moves, or where A has
    fewer moves.

    Parameters
    ----------
    comparison : `pandas.DataFrame`
        `compare` output.
    movesA, movesB : `pandas.DataFrame`
        Convergence moves of each build (`recalib.convergence.runErrors` rows, with err).

    Returns
    -------
    `pandas.DataFrame`
        Indexed by cobraId, axis, direction: okA, okB, median / size of each build, keepB.
    """
    changed = comparison.reset_index()
    changed = changed[~changed.same.astype(bool)][['cobraId', 'axis', 'direction', 'okA', 'okB']]
    stats = []
    for s, t in (('A', movesA), ('B', movesB)):
        t = t[(t.system == 'new') & t.cobraId.isin(changed.cobraId)]
        g = t.assign(a=np.abs(t.err)).groupby(['cobraId', 'axis', 'direction']).a.agg(['median', 'size'])
        stats.append(g.add_suffix(s))
    st = changed.set_index(['cobraId', 'axis', 'direction']).join(pd.concat(stats, axis=1))
    enough = st.sizeA.fillna(0) >= minMoves
    st['keepB'] = ~enough | (st.medianB <= st.medianA + margin)
    return st


def merge(a, b, selection):
    """B's profiles and report with A's map where selection.keepB is False.

    Parameters
    ----------
    a, b : `tuple`
        `loadBuild` outputs.
    selection : `pandas.DataFrame`
        `selectByConvergence` output.

    Returns
    -------
    profiles : `dict`
    report : `pandas.DataFrame`
        B's report, the taken maps with A's HELD columns and reasons 'convergence moves: A kept'.
    """
    (pa, ra), (pb, rb) = a, b
    assert (pa['cobraIds'] == pb['cobraIds']).all()
    index = {c: i for i, c in enumerate(pb['cobraIds'])}
    prof = {k: v.copy() for k, v in pb.items()}
    rep = rb.copy()
    taken = selection.reset_index()
    taken = taken[~taken.keepB.astype(bool)]
    for r in taken.itertuples():
        key = f'{r.axis}_{r.direction}'
        prof[key][index[r.cobraId]] = pa[key][index[r.cobraId]]
        k = (r.cobraId, r.axis, r.direction)
        rep.loc[k, HELD] = ra.loc[k, HELD]
        rep.loc[k, 'reasons'] = 'convergence moves: A kept'
    return prof, rep
