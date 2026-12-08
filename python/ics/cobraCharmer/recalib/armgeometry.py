"""Cobra geometry from motor-map scans and from scan pfsConfigs.

Centre: theta-circle centre.  Elbow and L2: phi-circle centre and radius; L1 = |elbow - centre|.
phiIn: angle at the elbow from L1 to the fibre in the phi scan's begin frame (phi against its stop).
tht1 (tht0): absolute L1 direction in the theta scan's end (begin) frame, the arm being open.
Geometric phi g is 0 when L2 is folded onto L1; the fibre is then c + e^{iu} (L1 - L2 e^{ig}).
"""
import numpy as np
import pandas as pd

HOME, CONVERGE, NOT_COMMANDED, UNKNOWN = 2, 1, 0, -1


def _first(stops, role):
    s = stops[(stops.role == role) & (stops.found.astype(str) == 'True')]
    s = s.sort_values('frame').groupby('cobraId').first()
    return s.x + 1j * s.y


def geometry(thetaFits, thetaStops, phiFits, phiStops):
    """Per-cobra geometry (mm, rad, absolute angles) from tied scans' tables.

    Returns
    -------
    `pandas.DataFrame`
        Index cobraId: centre, elbow (complex), L1, L2, phiIn, tht0, tht1.
    """
    t = thetaFits[thetaFits.ok.astype(str) == 'True'].groupby('cobraId')[['xc', 'yc']].median()
    p = phiFits[phiFits.ok.astype(str) == 'True'].set_index('cobraId')
    g = pd.DataFrame(dict(centre=t.xc + 1j * t.yc)).join(
        pd.DataFrame(dict(elbow=p.xc + 1j * p.yc, L2=p.radius)), how='inner')
    g['L1'] = np.abs(g.elbow - g.centre)
    folded = _first(phiStops, 'begin').reindex(g.index)
    a = np.angle((folded - g.elbow) / (g.elbow - g.centre))
    g['phiIn'] = np.where(a > 0, a - 2 * np.pi, a)
    for name, role in (('tht0', 'begin'), ('tht1', 'end')):
        z = _first(thetaStops, role).reindex(g.index)
        g[name] = lDirection(z, g.centre, g.L1, g.L2)
    return g


def geometricPhi(z, centre, L1, L2):
    """Geometric phi (rad, 0 to pi) of fibre positions, from their distance to the axis."""
    r = np.abs(z - centre)
    return np.arccos(np.clip((L1 ** 2 + L2 ** 2 - r ** 2) / (2 * L1 * L2), -1, 1))


def lDirection(z, centre, L1, L2):
    """Absolute L1 direction (rad) of fibre positions z."""
    g = geometricPhi(z, centre, L1, L2)
    return np.angle(z - centre) - np.angle(L1 - L2 * np.exp(1j * g))


def circleFit(z):
    """Algebraic circle fit of complex points: centre (complex), radius, and |z - centre| - radius."""
    A = np.c_[2 * z.real, 2 * z.imag, np.ones(len(z))]
    (a, b, c), *_ = np.linalg.lstsq(A, np.abs(z) ** 2, rcond=None)
    centre = a + 1j * b
    r = np.sqrt(c + abs(centre) ** 2)
    return centre, r, np.abs(z - centre) - r


def loadConfigs(path):
    """scanConfigs table with pos (complex mm), theta, phi in rad, and the command of pfsConfigs
    without one: HOME for cobraHome and phi-0 designs, CONVERGE otherwise."""
    d = pd.read_csv(path)
    d['pos'] = d.x + 1j * d.y
    d['theta'] = np.deg2rad(d.theta)
    d['phi'] = np.deg2rad(d.phi)
    unknown = d.command == UNKNOWN
    isHome = (d.design == 'cobraHome') | d.design.str.endswith('_000')
    d.loc[unknown & isHome, 'command'] = HOME
    d.loc[unknown & ~isHome, 'command'] = CONVERGE
    return d


def visitShifts(d, reference, anchorIds, minAnchors=10, matchMm=0.15):
    """Similarity from each visit's frame to the reference visit's, fitted on the anchor cobras.

    Returns
    -------
    `dict`
        visit -> (a, b) complex, the reference-frame position being a + b * position; visits with too
        few anchors are left out.
    """
    a = d[d.cobraId.isin(anchorIds) & np.isfinite(d.pos)].set_index(['visit', 'cobraId']).pos
    ref = a.loc[reference]
    out = {}
    for v, z in a.groupby(level='visit'):
        z = z.droplevel('visit')
        common = z.index.intersection(ref.index)
        zz, rr = z.loc[common].to_numpy(), ref.loc[common].to_numpy()
        good = np.abs(zz - rr - np.median((zz - rr).real) - 1j * np.median((zz - rr).imag)) < matchMm
        if good.sum() < minAnchors:
            continue
        M = np.c_[np.ones(good.sum()), zz[good]]
        (ca, cb), *_ = np.linalg.lstsq(M, rr[good], rcond=None)
        out[v] = (ca, cb)
    return out


def pairs(d):
    """phiHome visits and the convergence each follows: phiHome, before, day.

    A phiHome leaves theta where the convergence before it put it, so its partner is the latest of
    the 8 previous visits whose CONVERGE cobras mostly share its HOME cobras' cobraTheta.
    """
    visits = sorted(d.visit.unique())
    rows = []
    for v in visits:
        h = d[(d.visit == v) & (d.command == HOME)]
        if len(h) < 100 or (h.phi == 0).mean() < 0.9:
            continue
        ht = h.set_index('cobraId').theta
        for u in reversed([w for w in visits if w < v][-8:]):
            c = d[(d.visit == u) & (d.command == CONVERGE)].set_index('cobraId').theta
            common = ht.index.intersection(c.index)
            if len(common) > 100 and np.isclose(ht.loc[common], c.loc[common], atol=1e-9).mean() > 0.5:
                rows.append(dict(phiHome=v, before=u, day=h.day.iloc[0]))
                break
    return pd.DataFrame(rows)
