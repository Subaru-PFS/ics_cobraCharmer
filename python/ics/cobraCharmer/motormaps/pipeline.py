"""Identification of whole scans: fits, outcomes and per-frame table of a theta or phi scan.

Spots come from a source object with two methods: ``spots(scan)``, a `pandas.DataFrame` of the
scan's labelled frames' spots (frame, spot, x, y in PFI mm) without those matched to fiducials,
and ``fiducialPositions()``, the complex PFI positions of every fiducial fibre.
"""
import dataclasses

import numpy as np
import pandas as pd

from . import frames, identify, phi, theta


@dataclasses.dataclass
class ScanResult:
    """What a scan gave.

    Attributes
    ----------
    scan : `scans.Scan`
    group : `int` or None
        Theta group a theta scan moved, read from the data; None for a phi scan.
    fits : `pandas.DataFrame`
        Per cobra: `theta.thetaCentres` or `phi.phiCircles` columns.
    table : `pandas.DataFrame`
        `frames.scanFrames` rows of the cobras with an ok fit.
    visible : `pandas.DataFrame` or None
        Phi scans: cobraId and folded (a folded spot in the begin frame, `phi.anchors`) for every
        cobra, driven or not.
    """
    scan: object
    group: object
    fits: pd.DataFrame
    table: pd.DataFrame
    visible: object = None


def cleanSpots(spots, fiducials):
    """`spots` with a finite position, not within identify.FIDUCIAL_MM of a fiducial."""
    spots = spots[np.isfinite(spots.x) & np.isfinite(spots.y)]
    return spots[~identify.nearFiducial(spots, fiducials)]


def byFrame(spots):
    """frame id -> complex spots."""
    return {f: (g.x + 1j * g.y).to_numpy() for f, g in spots.groupby('frame')}


def movedGroup(moving, centres, groupOf):
    """The theta group whose centres the moving spots of a theta scan gather around: the group
    with the most moving spots within identify.REACH_MM of one of its centres.

    Parameters
    ----------
    moving : `pandas.DataFrame`
        x, y of the scan's moving spots.
    centres : `pandas.Series`
        Complex centre by cobraId.
    groupOf : `pandas.Series`
        Theta group by cobraId.
    """
    a = identify.assignTheta(moving, centres)
    return int(a.cobra.map(groupOf).value_counts().idxmax())


def thetaScan(scan, spots, fiducials, centres, groupOf, good, reach):
    """Identify a theta scan.

    Parameters
    ----------
    scan : `scans.Scan`
    spots : `pandas.DataFrame`
        The source's spots of the scan.
    fiducials : `numpy.ndarray` of `complex`
    centres : `pandas.Series`
        Complex catalogue centre by cobraId, every cobra.
    groupOf : `pandas.Series`
        Theta group by cobraId.
    good : `pandas.Index`
        cobraIds of the cobras the model drives.
    reach : `pandas.Series`
        L1+L2 by cobraId.
    """
    spots = cleanSpots(spots, fiducials)
    nFrames = len(scan.roles)
    moving = spots[~identify.stillMask(spots, nFrames)]
    group = movedGroup(moving, centres, groupOf)
    moved = centres[centres.index.isin(good) & (centres.index.map(groupOf) == group)]
    assigned = identify.assignTheta(moving, moved)
    fits = theta.thetaCentres(assigned, scan.roles, moved.index, reach=reach)
    ok = fits[fits.ok]
    taken = identify.onCircles(byFrame(moving), ok)
    return ScanResult(scan, group, fits, frames.scanFrames(scan.roles, taken, ok, scan.stepSize))


def phiScan(scan, spots, fiducials, centres, good, l2):
    """Identify a phi scan.

    Parameters
    ----------
    scan : `scans.Scan`
    spots : `pandas.DataFrame`
        The source's spots of the scan.
    fiducials : `numpy.ndarray` of `complex`
    centres : `pandas.Series`
        Complex theta-axis centre by cobraId, every cobra: measured where known, catalogue
        otherwise.
    good : `pandas.Index`
        cobraIds of the cobras the model drives.
    l2 : `pandas.Series`
        L2 by cobraId.
    """
    spots = byFrame(cleanSpots(spots, fiducials))
    fits = phi.phiCircles(spots, scan.roles, centres[centres.index.isin(good)], l2)
    ok = fits[fits.ok]
    taken = identify.onCircles(spots, ok)
    begin = scan.roles.frame[scan.roles.role == 'begin'].iloc[0]
    folded = phi.anchors(spots.get(begin, np.array([], dtype=complex)), centres) >= 0
    visible = pd.DataFrame(dict(cobraId=centres.index, folded=folded.to_numpy()))
    return ScanResult(scan, None, fits, frames.scanFrames(scan.roles, taken, ok, scan.stepSize), visible)


def measuredCentres(thetaResults, catalogue):
    """Theta-axis centre of every cobra: the median of its ok fits over theta scans, the
    catalogue's where it has none.

    Returns
    -------
    `pandas.Series` of complex by cobraId, and a `pandas.Series` of bool, True where measured.
    """
    fits = [r.fits.assign(run=r.scan.run) for r in thetaResults]
    ok = pd.concat(fits)[lambda t: t.ok] if fits else pd.DataFrame(columns=['cobraId', 'xc', 'yc'])
    med = ok.groupby('cobraId')[['xc', 'yc']].median()
    measured = (med.xc + 1j * med.yc).astype(complex)
    out = catalogue.astype(complex)
    if len(measured):
        out[measured.index] = measured
    return out, pd.Series(catalogue.index.isin(measured.index), index=catalogue.index)
