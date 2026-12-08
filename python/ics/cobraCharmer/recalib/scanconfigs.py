"""pfsConfigs of thetaPhiScan and cobraHome visits, their fibre positions recomputed from stage 2.

A pfsConfig's ``pfiCenter`` is the online position (opdb ``cobra_match``) of each cobra's spot in the
last MCS frame of the visit that measured it: the visit itself or, for a pfsConfig reused by an
exposure without MCS frames, another visit with the same design.  `recompute` finds that frame by
requiring ``pfiCenter`` to equal its online positions, then takes the stage 2 positions of the same
spots.
"""
import glob
import re

import numpy as np
import pandas as pd
from astropy.io import fits

HOME, CONVERGE, NOT_COMMANDED, UNKNOWN = 2, 1, 0, -1
MATCH_UM = 0.1
"""Largest median |pfiCenter - online position| of the frame a pfsConfig is taken from."""


def designVisits(query, designs):
    """visit -> design name of the visits whose pfs_config design name matches `designs` (SQL LIKE
    patterns)."""
    where = ' OR '.join(f'd.design_name LIKE :p{i}' for i in range(len(designs)))
    t = query('SELECT DISTINCT c.visit0 AS visit, d.design_name AS design FROM pfs_config c '
              f'JOIN pfs_design d USING (pfs_design_id) WHERE {where}', **{f'p{i}': p for i, p in enumerate(designs)})
    return t.drop_duplicates('visit').set_index('visit').design


def readConfig(path):
    """Cobra rows of a pfsConfig's CONFIG table.

    Returns
    -------
    `pandas.DataFrame`
        cobraId, fiberId, x, y (pfiCenter, mm), theta, phi (cobraTheta, cobraPhi, deg), command
        (-1 where the pfsConfig has none), fiberStatus.
    """
    with fits.open(path) as h:
        t = h['CONFIG'].data
        cid = np.asarray(t['cobraId']).astype(int)
        sel = (cid >= 1) & (cid <= 2394)
        pc = np.asarray(t['pfiCenter'], dtype=float)[sel]
        nan = np.full(sel.sum(), np.nan)
        return pd.DataFrame(dict(
            cobraId=cid[sel], fiberId=np.asarray(t['fiberId']).astype(int)[sel], x=pc[:, 0], y=pc[:, 1],
            theta=np.asarray(t['cobraTheta'], dtype=float)[sel] if 'cobraTheta' in t.names else nan,
            phi=np.asarray(t['cobraPhi'], dtype=float)[sel] if 'cobraPhi' in t.names else nan,
            command=(np.asarray(t['cobraCommand']).astype(int)[sel] if 'cobraCommand' in t.names
                     else np.full(sel.sum(), UNKNOWN)),
            fiberStatus=np.asarray(t['fiberStatus']).astype(int)[sel]))


def configFiles(rawGlob, visits):
    """visit -> pfsConfig path, for the files of `rawGlob` whose visit is in `visits`."""
    files = {}
    for f in glob.glob(rawGlob):
        v = int(re.search(r'-(\d+)\.fits$', f).group(1))
        if v in visits:
            files[v] = f
    return files


def lastFrame(spots, frames):
    """Cobra positions of a visit's last frame with matched cobras.

    Parameters
    ----------
    spots : `pandas.DataFrame`
        The visit's stage 1 spots (mcs_frame_id, spot_id, cobra_id, xPfiOpdb, yPfiOpdb) joined to its
        stage 2 positions (xPfi, yPfi).
    frames : `pandas.DataFrame`
        Its stage 2 frames (mcs_frame_id, status).

    Returns
    -------
    frame : `int` or None
    cobras : `pandas.DataFrame` or None
        Index cobraId: online (complex mm, opdb) and new (complex mm, stage 2; NaN where stage 2 did
        not refit the frame).
    """
    matched = spots[spots.cobra_id > 0]
    if matched.empty:
        return None, None
    frame = int(matched.mcs_frame_id.max())
    m = matched[matched.mcs_frame_id == frame].drop_duplicates('cobra_id').set_index('cobra_id')
    ok = frames.set_index('mcs_frame_id').status.get(frame) == 'ok'
    new = (m.xPfi + 1j * m.yPfi) if ok else pd.Series(np.nan + 0j, index=m.index)
    return frame, pd.DataFrame(dict(online=m.xPfiOpdb + 1j * m.yPfiOpdb, new=new))


def recompute(config, candidates):
    """A pfsConfig with its positions from stage 2.

    Parameters
    ----------
    config : `pandas.DataFrame`
        `readConfig`.
    candidates : iterable of (visit, frame, cobras)
        `lastFrame` of each visit that may have measured it, in order of preference.

    Returns
    -------
    config : `pandas.DataFrame` or None
        `config` with x, y replaced (NaN where the pfsConfig has none), and xOnline, yOnline (the
        pfsConfig's); None when no candidate frame reproduces pfiCenter.
    check : `dict`
        mcsVisit, frame, nCobras, matchMedianUm (pfiCenter - online), refitted (bool).
    """
    pc = (config.x + 1j * config.y).to_numpy()
    for visit, frame, cobras in candidates:
        if cobras is None:
            continue
        online = cobras.online.reindex(config.cobraId).to_numpy()
        both = np.isfinite(pc) & np.isfinite(online)
        if not both.any():
            continue
        d = 1e3 * np.median(np.abs(pc[both] - online[both]))
        if d <= MATCH_UM:
            new = cobras.new.reindex(config.cobraId).to_numpy()
            new = np.where(np.isfinite(pc), new, np.nan)
            out = config.assign(xOnline=config.x, yOnline=config.y, x=new.real, y=new.imag)
            return out, dict(mcsVisit=visit, frame=frame, nCobras=int(both.sum()), matchMedianUm=d,
                             refitted=bool(np.isfinite(new).any()))
    return None, dict(mcsVisit=None, frame=None, nCobras=0, matchMedianUm=np.nan, refitted=False)
