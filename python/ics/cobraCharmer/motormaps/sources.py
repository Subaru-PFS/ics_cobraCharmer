"""Spots of a scan's frames in PFI mm, from opdb, through the transform each frame ran online.

The transform is rebuilt from the frame's `mcs_pfi_transformation` row (distortion and
boresight) and `mcs_exposure` pose with pfs_utils.  Only frames of the expected MCS camera are
used.  A frame without a stored boresight or matched fiducials, or whose rebuilt transform does
not reproduce the PFI positions opdb stored for its matched fiducials within GUARD_UM, is
refused.  Nothing is written to opdb.
"""
import logging

import numpy as np
import pandas as pd

import pfs.utils.coordinates.transform as transformUtils
from pfs.utils.database.opdb import OpDB

CAMERA = 'canon_50m'
"""MCS camera whose frames are used."""
GUARD_UM = 0.1
"""Largest median distance between the PFI positions opdb stored for a frame's matched spots and
those of the rebuilt transform: above the float32 precision they are stored with (~0.02 um), far
below the effect of any change of boresight or optical model."""

MATCHED_SQL = """
SELECT m.mcs_frame_id AS frame, m.pfi_center_x_mm AS x, m.pfi_center_y_mm AS y,
       d.mcs_center_x_pix AS px, d.mcs_center_y_pix AS py
FROM {table} m JOIN mcs_data d USING (mcs_frame_id, spot_id)
WHERE m.mcs_frame_id = ANY(:frames) AND m.spot_id > 0 AND m.pfi_center_x_mm IS NOT NULL
"""


def residualsUm(transform, matched):
    """Distances, microns, between the stored PFI positions of matched spots and `transform`'s."""
    x, y = transform.mcsToPfi(matched.px.to_numpy(), matched.py.to_numpy())
    return 1e3 * np.hypot(x - matched.x.to_numpy(), y - matched.y.to_numpy())


def frameTransform(exposure, param, matched, camera=CAMERA, guardUm=GUARD_UM):
    """The transform a frame ran, and how well it reproduces the stored positions.

    Parameters
    ----------
    exposure
        The frame's `mcs_exposure` row: altitude, insrot (degrees).
    param
        The frame's `mcs_pfi_transformation` row.
    matched : `pandas.DataFrame`
        The frame's matched spots: px, py (MCS pixels) and x, y (stored PFI mm).

    Returns
    -------
    transform : `pfs.utils.coordinates.transform.PfiTransform` or None
        None when refused.
    info : `dict`
        altitude, insrot, boresightX, boresightY, residualUm (median over `matched`, NaN when
        not computed) and refused (reason, or None).
    """
    info = dict(altitude=float(exposure.altitude), insrot=float(exposure.insrot),
                boresightX=float(param.mcs_boresight_x_pix), boresightY=float(param.mcs_boresight_y_pix),
                residualUm=np.nan, refused=None)
    if param.camera_name != camera:
        info['refused'] = f'camera {param.camera_name}, not {camera}'
        return None, info
    if not (np.isfinite(info['boresightX']) and np.isfinite(info['boresightY'])):
        info['refused'] = 'no stored boresight'
        return None, info
    if not len(matched):
        info['refused'] = 'no matched fiducial to check the transform against'
        return None, info
    t = transformUtils.fromCameraName(camera, altitude=info['altitude'], insrot=info['insrot'])
    t.mcsDistort.setArgs(np.array([param.x0, param.y0, param.theta, param.dscale, param.scale2], dtype=float))
    t.mcs_boresight_x_pix, t.mcs_boresight_y_pix = info['boresightX'], info['boresightY']
    info['residualUm'] = float(np.median(residualsUm(t, matched)))
    if not info['residualUm'] <= guardUm:
        info['refused'] = f'stored positions reproduced to {info["residualUm"]:.3f} um only'
        return None, info
    return t, info


class OpdbSource:
    """Spots of scans in PFI mm, from opdb.

    Parameters
    ----------
    db : `pfs.utils.database.opdb.OpDB`, optional
        Defaults to OpDB() (its class defaults: host db-ics).
    camera : `str`
        MCS camera whose frames are used; frames of another are refused.
    """

    def __init__(self, db=None, camera=CAMERA):
        self.db = OpDB() if db is None else db
        self.camera = camera
        self.log = logging.getLogger('motormaps')
        self.frameInfo = {}
        """frame id -> `frameTransform` info of the frames read so far."""

    def query(self, sql, **params):
        return self.db.query_dataframe(sql, params=params)

    def fiducialPositions(self):
        """Calibrated PFI position of every fiducial fibre (latest calibration), complex mm."""
        g = self.query('SELECT DISTINCT ON (fiducial_fiber_id) ff_center_on_pfi_x_mm AS x, ff_center_on_pfi_y_mm AS y '
                       'FROM fiducial_fiber_geometry ORDER BY fiducial_fiber_id, fiducial_fiber_calib_id DESC')
        return (g.x + 1j * g.y).to_numpy()

    def spots(self, scan):
        """Spots of the scan's labelled frames (frame, spot, x, y in PFI mm), without those opdb
        matched to a fiducial; frames whose transform is refused are left out (see frameInfo)."""
        frames = [int(f) for f in scan.roles.frame]
        data = self.query('SELECT mcs_frame_id AS frame, spot_id AS spot, mcs_center_x_pix AS px, mcs_center_y_pix AS py '
                          'FROM mcs_data WHERE mcs_frame_id = ANY(:frames)', frames=frames)
        fiducial = self.query('SELECT mcs_frame_id AS frame, spot_id AS spot FROM fiducial_fiber_match '
                              'WHERE mcs_frame_id = ANY(:frames) AND spot_id > 0', frames=frames)
        exposures = self.query('SELECT mcs_frame_id AS frame, altitude, insrot FROM mcs_exposure '
                               'WHERE mcs_frame_id = ANY(:frames)', frames=frames).set_index('frame')
        params = self.query('SELECT * FROM mcs_pfi_transformation WHERE mcs_frame_id = ANY(:frames)',
                            frames=frames).set_index('mcs_frame_id')
        matched = self.query(MATCHED_SQL.format(table='fiducial_fiber_match'), frames=frames)
        data = data[~data.set_index(['frame', 'spot']).index.isin(pd.MultiIndex.from_frame(fiducial))]
        out = []
        for frame, d in data.groupby('frame'):
            if frame not in exposures.index or frame not in params.index:
                self.frameInfo[frame] = dict(refused='no mcs_exposure or mcs_pfi_transformation row')
                continue
            t, info = frameTransform(exposures.loc[frame], params.loc[frame], matched[matched.frame == frame],
                                     camera=self.camera)
            self.frameInfo[frame] = info
            if t is None:
                self.log.warning(f'{scan.run}: frame {frame} refused: {info["refused"]}')
                continue
            x, y = t.mcsToPfi(d.px.to_numpy(), d.py.to_numpy())
            out.append(pd.DataFrame(dict(frame=frame, spot=d.spot.to_numpy(), x=x, y=y)))
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=['frame', 'spot', 'x', 'y'])

    def pose(self, scan):
        """Median altitude, insrot and boresight of the scan's frames read so far, and how many
        frames were refused."""
        info = pd.DataFrame([self.frameInfo[f] for f in scan.roles.frame if f in self.frameInfo])
        if info.empty:
            return dict(altitude=np.nan, insrot=np.nan, boresightX=np.nan, boresightY=np.nan, refused=len(scan.roles))
        return dict(altitude=info.altitude.median(), insrot=info.insrot.median(), boresightX=info.boresightX.median(),
                    boresightY=info.boresightY.median(), refused=int(info.refused.notna().sum()))
