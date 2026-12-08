"""The nominal dot file carried into the frame of the XML centres, and its checks.

Per crossing pair (`crossing.nightTies`): D carries the nominal dots onto their measured centres; two
independent ties of the XML frame to the same frames: A (the anchors onto their reference) and C (the
XML centres onto the theta axes the theta crossing measures).  K = A^-1 o D is the dot file in the XML
frame; the file is the nominal dots through the mean K over the pairs.  C (via the theta-crossing axes)
is a diagnostic only: its arcs all cover the same sector, and its tie drifts with altitude.
"""

import numpy as np
import pandas as pd

from ics.cobraCharmer.recalib import crossing


def compose(a1, b1, a2, b2):
    return a1 + b1 * a2, b1 * b2


def invert(a, b):
    return -a / b, 1 / b


def complexColumns(df, columns):
    """`df` with the given columns parsed to complex (they may come back from a csv as str)."""
    df = df.copy()
    for c in columns:
        df[c] = df[c].apply(complex)
    return df


def frameTies(nights, centres, dataDir, xmlCentres, working, axisClipMm, minSpanDeg, maxRmsUm):
    """Per pair, K via the anchors and the axis diagnostic, and the pair's measured dots in the XML frame.

    Parameters
    ----------
    nights : `pandas.DataFrame`
        `crossing.nightTies` nights with dotA, dotB, ancA, ancB (complex).
    centres : `pandas.DataFrame`
        `crossing.nightTies` centres (night, cobraId, centre complex).
    dataDir : `pathlib.Path`
        Crossing data (`crossing.load`).
    xmlCentres : `pandas.Series`
        cobraId -> complex mm, the XML centres.
    working : `numpy.ndarray` of `bool`
        Per cobra (index cobraId - 1): COBRA_OK.
    axisClipMm, minSpanDeg, maxRmsUm : `float`
        Theta-crossing axes used for C: span > minSpanDeg, rms < maxRmsUm; `crossing.similarity` clip.

    Returns
    -------
    ties : `pandas.DataFrame`
        night, altitude, nAxes, axisRmsUm, viaAxesX/Y, viaAnchorsX/Y (um, median dot move), axesVsAnchorsUm,
        kCA, kCB (K via the anchors).
    perDot : `pandas.DataFrame`
        night, cobraId, measured (complex mm, XML frame).
    """
    rows, perDot = [], []
    for r in nights.itertuples():
        thetaVisit = int(r.visits.split(',')[1])
        _, match = crossing.load(dataDir, thetaVisit)
        axes = crossing.arcCentres(match)
        axes = axes[(axes.spanDeg > minSpanDeg) & (axes.rmsUm < maxRmsUm) & working[axes.cobraId - 1]]
        ref = xmlCentres.reindex(axes.cobraId).to_numpy()
        cA, cB, used, rms = crossing.similarity(ref, axes.centre.to_numpy(), axisClipMm)
        kC = compose(*invert(cA, cB), r.dotA, r.dotB)
        kA = compose(*invert(r.ancA, r.ancB), r.dotA, r.dotB)
        rows.append(
            dict(night=r.night, altitude=r.altitude, nAxes=int(used.sum()), axisRmsUm=1e3 * rms, kC=kC, kA=kA)
        )
        c = centres[centres.night == r.night]
        inv = invert(r.ancA, r.ancB)
        perDot.append(
            pd.DataFrame(
                dict(
                    night=r.night,
                    cobraId=c.cobraId.to_numpy(),
                    measured=inv[0] + inv[1] * c.centre.to_numpy(),
                )
            )
        )
    return rows, pd.concat(perDot, ignore_index=True)


def tieTable(rows, nominal):
    """The `frameTies` rows as a table, the dot moves evaluated on the nominal dots."""
    out = []
    z = nominal.to_numpy()
    for r in rows:
        kC, kA = r['kC'], r['kA']
        dC, dA = kC[0] + kC[1] * z - z, kA[0] + kA[1] * z - z
        out.append(
            dict(
                night=r['night'],
                altitude=r['altitude'],
                nAxes=r['nAxes'],
                axisRmsUm=r['axisRmsUm'],
                viaAxesX=1e3 * np.median(dC.real),
                viaAxesY=1e3 * np.median(dC.imag),
                viaAnchorsX=1e3 * np.median(dA.real),
                viaAnchorsY=1e3 * np.median(dA.imag),
                axesVsAnchorsUm=1e3 * np.median(np.abs(dC - dA)),
                kCA=kA[0],
                kCB=kA[1],
            )
        )
    return pd.DataFrame(out)


def leaveOneOut(t, perDot, nominal):
    """Per pair: median distance between its measured dots and the file from the other pairs (um)."""
    res = []
    for i, r in t.iterrows():
        o = t.drop(index=i)
        a, b = o.kCA.mean(), o.kCB.mean()
        q = perDot[perDot.night == r.night]
        z0 = nominal.reindex(q.cobraId).to_numpy()
        d = a + b * z0 - q.measured.to_numpy()
        res.append(
            dict(
                night=r.night,
                oldFileUm=1e3 * np.median(np.abs(z0 - q.measured.to_numpy())),
                newFileUm=1e3 * np.median(np.abs(d)),
                newBiasX=1e3 * np.median(d.real),
                newBiasY=1e3 * np.median(d.imag),
            )
        )
    return pd.DataFrame(res)


def reach(f, xmlCentres, model, working):
    """Median dot-to-centre distance (mm), working cobras whose dot centre is out of reach, median phi
    (deg)."""
    L1, L2 = model.L1, model.L2
    d = np.abs(f.reindex(xmlCentres.index).to_numpy() - xmlCentres.to_numpy())
    phi = np.arccos(np.clip((d**2 - L1**2 - L2**2) / (2 * L1 * L2), -1, 1))
    inReach = (d > np.abs(L1 - L2)) & (d < L1 + L2)
    return (
        float(np.median(d[working])),
        int((working & ~inReach).sum()),
        float(np.rad2deg(np.median(phi[working]))),
    )
