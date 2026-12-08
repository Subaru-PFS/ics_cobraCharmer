"""MCS spots in pixels from opdb, one visit at a time: the input every position is computed from.

Nothing here depends on pfs_utils' MCS->PFI model.  The PFI positions opdb stored online are kept
alongside (``xPfiOpdb``, ``yPfiOpdb``) for comparison only.
"""
FRAME_COLUMNS = ['mcs_frame_id', 'pfs_visit_id', 'taken_at', 'taken_in_hst_at', 'altitude', 'insrot', 'mcs_exptime',
                 'version_actor', 'version_instdata', 'version_pfs_utils', 'camera_name', 'opdb_x0', 'opdb_y0',
                 'opdb_dscale', 'opdb_scale2', 'opdb_theta', 'opdb_alpha_rot', 'opdb_boresight_x_pix',
                 'opdb_boresight_y_pix']


def visitList(query, since, until):
    """Visits with an MCS frame taken in [since, until) (UTC timestamps), sorted."""
    v = query('SELECT DISTINCT pfs_visit_id FROM mcs_exposure WHERE taken_at >= :since AND taken_at < :until '
              'AND mcs_frame_id > 0 ORDER BY 1', since=since, until=until)
    return [int(x) for x in v.pfs_visit_id]


def visitPixels(query, visit):
    """Every MCS spot of one visit and its frames.

    Parameters
    ----------
    query : callable
        ``query(sql, **params)`` -> `pandas.DataFrame`, with ``:name`` placeholders.
    visit : `int`

    Returns
    -------
    frames : `pandas.DataFrame`
        One row per frame, `FRAME_COLUMNS`: pose (degrees), online versions, and the transform opdb
        stored (``opdb_*``; NaN when none).
    spots : `pandas.DataFrame`
        Every mcs_data row of the visit's frames (mcs_data columns, pixels), plus ``cobra_id`` and
        ``fiducial_fiber_id`` of the online match (-1 none) and ``xPfiOpdb``, ``yPfiOpdb`` (mm, NaN
        when unmatched online).
    """
    v = int(visit)
    frames = query('SELECT e.mcs_frame_id, e.pfs_visit_id, e.taken_at, e.taken_in_hst_at, e.altitude, e.insrot, '
                   'e.mcs_exptime, e.version_actor, e.version_instdata, e.version_pfs_utils, t.camera_name, '
                   't.x0 AS opdb_x0, t.y0 AS opdb_y0, t.dscale AS opdb_dscale, t.scale2 AS opdb_scale2, '
                   't.theta AS opdb_theta, t.alpha_rot AS opdb_alpha_rot, '
                   't.mcs_boresight_x_pix AS opdb_boresight_x_pix, t.mcs_boresight_y_pix AS opdb_boresight_y_pix '
                   'FROM mcs_exposure e LEFT JOIN mcs_pfi_transformation t USING (mcs_frame_id) '
                   'WHERE e.pfs_visit_id = :v ORDER BY e.mcs_frame_id', v=v)
    spots = query('SELECT * FROM mcs_data WHERE mcs_frame_id BETWEEN :lo AND :hi ORDER BY mcs_frame_id, spot_id',
                  lo=100 * v, hi=100 * v + 99)
    cobras = query('SELECT mcs_frame_id, spot_id, cobra_id, pfi_center_x_mm AS x, pfi_center_y_mm AS y '
                   'FROM cobra_match WHERE pfs_visit_id = :v AND spot_id > 0', v=v)
    fids = query('SELECT mcs_frame_id, spot_id, fiducial_fiber_id, pfi_center_x_mm AS x, pfi_center_y_mm AS y '
                 'FROM fiducial_fiber_match WHERE pfs_visit_id = :v AND spot_id > 0', v=v)
    key = ['mcs_frame_id', 'spot_id']
    cobras = cobras.drop_duplicates(key)
    fids = fids.drop_duplicates(key)
    spots = spots.merge(cobras, on=key, how='left').merge(fids, on=key, how='left', suffixes=('', '_f'))
    spots['xPfiOpdb'] = spots.x.fillna(spots.x_f)
    spots['yPfiOpdb'] = spots.y.fillna(spots.y_f)
    spots = spots.drop(columns=['x', 'y', 'x_f', 'y_f'])
    spots['cobra_id'] = spots.cobra_id.fillna(-1).astype('int16')
    spots['fiducial_fiber_id'] = spots.fiducial_fiber_id.fillna(-1).astype('int16')
    for c in ('mcs_frame_id', 'spot_id'):
        spots[c] = spots[c].astype('int32')
    frames = frames.reindex(columns=FRAME_COLUMNS)
    for c in FRAME_COLUMNS:
        if c.startswith('opdb_') or c in ('altitude', 'insrot', 'mcs_exptime'):
            frames[c] = frames[c].astype(float)
    for c in ('version_actor', 'version_instdata', 'version_pfs_utils', 'camera_name'):
        frames[c] = frames[c].astype(object).where(frames[c].notna(), None)
        frames[c] = frames[c].map(lambda s: None if s is None else str(s).strip())
    return frames, spots

