"""The MCS->PFI transform of one frame, refitted on its fiducials the way mcs does online.

`refit` follows ics_mcsActor 1.10.10a ``McsCmd.establishTransform`` for the canon_50m camera:
``fromCameraName(camera, altitude, insrot, nsigma=0, alphaRot=1)``, ``updateTransform`` on the good
outer-ring fiducials, then twice on all good fiducials with a threshold of mean + 3 x 0.741 x IQR
of the previous pass's distances, then ``mcsToPfi`` on every spot.  The distortion model is the
pfs_utils first on the path; the fiducials, their masks, the boresight (``mcsBoresight``) and the
match settings (mcs.yaml ``pfiTransform``) are those of ``$PFS_INSTDATA_DIR``.
"""
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

import pfs.utils.coordinates.transform as transformUtils
from pfs.utils import butler as pfsButler


def mcsSettings(instdata=None):
    """mcs.yaml ``pfiTransform`` of `instdata` (default ``$PFS_INSTDATA_DIR``)."""
    instdata = pathlib.Path(instdata or os.environ['PFS_INSTDATA_DIR'])
    with open(instdata / 'config' / 'actors' / 'mcs.yaml') as f:
        cfg = yaml.safe_load(f)
    for v in cfg.values():
        if isinstance(v, dict) and 'pfiTransform' in v:
            return dict(v['pfiTransform'])
    if 'pfiTransform' in cfg:
        return dict(cfg['pfiTransform'])
    raise KeyError(f'no pfiTransform in {instdata}/config/actors/mcs.yaml')


def loadFiducials(mcsActorPython):
    """Fiducials of ``$PFS_INSTDATA_DIR`` read with mcs's own reader (goodMask, outerRingMask)."""
    if mcsActorPython not in sys.path:
        sys.path.append(mcsActorPython)
    import mcsActor.mcsRoutines.fiducials as fiducials
    return fiducials.Fiducials.read(pfsButler.Butler())


def _threshold(ffid, dist):
    d = dist[ffid > 0]
    q25, q75 = np.nanpercentile(d, [25, 75])
    return np.mean(d) + 3 * 0.741 * (q75 - q25)


def refit(mcsData, altitude, insrot, fids, settings, camera='canon_50m', boresight=None):
    """Refit one frame's transform and carry all its spots to PFI mm.

    Parameters
    ----------
    mcsData : `pandas.DataFrame`
        The frame's mcs_data rows: spot_id, mcs_center_x_pix, mcs_center_y_pix.
    altitude, insrot : `float`
        Degrees.
    fids : `pandas.DataFrame`
        `loadFiducials`.
    settings : `dict`
        `mcsSettings`.
    boresight : (`float`, `float`), optional
        MCS pixels; default: instdata's ``mcsBoresight`` at `altitude`, as mcs does.

    Returns
    -------
    transform : `pfs.utils.coordinates.transform.PfiTransform`
    spots : `pandas.DataFrame`
        Per row of `mcsData`: spot_id, xPfi, yPfi (mm), fiducialId (fiducial matched in the last
        pass, -1 none), fiducialDistUm (its distance, NaN elsewhere).
    info : `dict`
        nOuter / nGood (matched in the outer-ring and last passes, of nOuterGood / nGoodFids),
        threshold (mm, of the last pass), fidMedianUm, fidRmsUm, fidP90Um, boresight and the fitted
        parameters x0, y0, theta, dscale, scale2, alphaRot.
    """
    good = fids[fids.goodMask]
    outer = fids[fids.goodMask & fids.outerRingMask]
    t = transformUtils.fromCameraName(camera, altitude=float(altitude), insrot=float(insrot), nsigma=0, alphaRot=1)
    if boresight is not None:
        t.mcs_boresight_x_pix, t.mcs_boresight_y_pix = float(boresight[0]), float(boresight[1])
    ffid, dist = t.updateTransform(mcsData, outer, matchRadius=settings['matchRadiusOuterRing'],
                                   nMatchMin=settings['nMatchMinOuterRing'])[:2]
    nOuter = int((ffid > 0).sum())
    thres = _threshold(ffid, dist)
    t.nsigma, t.alphaRot = 0, 0
    for _ in range(2):
        used = thres
        ffid, dist = t.updateTransform(mcsData, good, matchRadius=thres, nMatchMin=settings['nMatchMinAll'])[:2]
        thres = _threshold(ffid, dist)
    x, y = t.mcsToPfi(mcsData.mcs_center_x_pix.to_numpy(float), mcsData.mcs_center_y_pix.to_numpy(float))
    m = ffid > 0
    d = 1e3 * np.asarray(dist, dtype=float)
    spots = pd.DataFrame(dict(spot_id=mcsData.spot_id.to_numpy(), xPfi=x, yPfi=y,
                              fiducialId=np.where(m, ffid, -1).astype('int16'),
                              fiducialDistUm=np.where(m, d, np.nan).astype('float32')))
    args = np.asarray(t.mcsDistort.getArgs(), dtype=float)
    info = dict(nOuter=nOuter, nOuterGood=len(outer), nGood=int(m.sum()), nGoodFids=len(good), threshold=float(used),
                fidMedianUm=float(np.median(d[m])), fidRmsUm=float(np.sqrt(np.mean(d[m] ** 2))),
                fidP90Um=float(np.quantile(d[m], 0.9)),
                boresightX=float(t.mcs_boresight_x_pix), boresightY=float(t.mcs_boresight_y_pix),
                x0=args[0], y0=args[1], theta=args[2], dscale=args[3], scale2=args[4], alphaRot=float(t.alphaRot))
    return t, spots, info


def stored(mcsData, frame, camera='canon_50m'):
    """Carry a frame's spots to PFI mm with the transform opdb stored for it (distortion parameters
    and boresight of ``mcs_pfi_transformation``, pose of ``mcs_exposure``), as
    `ics.cobraCharmer.motormaps.sources.frameTransform` does.

    Parameters
    ----------
    mcsData : `pandas.DataFrame`
        spot_id, mcs_center_x_pix, mcs_center_y_pix.
    frame
        The frame's row of the stage 1 frames table (``opdb_*`` columns, altitude, insrot).

    Returns
    -------
    spots : `pandas.DataFrame`
        spot_id, xPfi, yPfi (mm).
    info : `dict`
        boresight and the stored parameters x0, y0, theta, dscale, scale2.
    """
    t = transformUtils.fromCameraName(camera, altitude=float(frame.altitude), insrot=float(frame.insrot))
    args = [frame.opdb_x0, frame.opdb_y0, frame.opdb_theta, frame.opdb_dscale, frame.opdb_scale2]
    t.mcsDistort.setArgs(np.array(args, dtype=float))
    t.mcs_boresight_x_pix, t.mcs_boresight_y_pix = float(frame.opdb_boresight_x_pix), float(frame.opdb_boresight_y_pix)
    x, y = t.mcsToPfi(mcsData.mcs_center_x_pix.to_numpy(float), mcsData.mcs_center_y_pix.to_numpy(float))
    spots = pd.DataFrame(dict(spot_id=mcsData.spot_id.to_numpy(), xPfi=x, yPfi=y))
    info = dict(boresightX=float(t.mcs_boresight_x_pix), boresightY=float(t.mcs_boresight_y_pix),
                **dict(zip(('x0', 'y0', 'theta', 'dscale', 'scale2'), map(float, args))))
    return spots, info


def fingerprint(camera='canon_50m'):
    """``mcsToPfi`` of a fixed pixel grid at two poses (zenith / rot 0, alt 45 / rot 120), shape
    (2, 108, 2) mm: two pfs_utils + instdata pairs whose fingerprints agree give the same positions
    for the same fitted parameters."""
    px, py = np.meshgrid(np.linspace(1500, 7000, 12), np.linspace(1000, 5000, 9))
    out = []
    for alt, rot in ((90.0, 0.0), (45.0, 120.0)):
        t = transformUtils.fromCameraName(camera, altitude=alt, insrot=rot)
        x, y = t.mcsToPfi(px.ravel(), py.ravel())
        out.append(np.c_[x, y])
    return np.array(out)
