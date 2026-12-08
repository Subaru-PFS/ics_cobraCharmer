"""Spots of motor-map scans in PFI mm from a run's stage 2, for `ics.cobraCharmer.motormaps.rebuild`.

`PositionsSource` has the interface of `ics.cobraCharmer.motormaps.sources.OpdbSource`: spots(scan),
fiducialPositions() and pose(scan).
"""
import functools
import logging

import numpy as np
import pandas as pd


class PositionsSource:
    """Spots of scans from stage 2 (`stages/s02_positions.py`) and the stage 1 snapshot it read.

    Parameters
    ----------
    positionsDir, pixelsDir : `pathlib.Path`
        Complete stage directories.
    fiducials : `pandas.DataFrame`
        The fiducials stage 2 matched (`recalib.transform.loadFiducials`): x_mm, y_mm.
    """

    def __init__(self, positionsDir, pixelsDir, fiducials):
        self.positionsDir = positionsDir
        self.pixelsDir = pixelsDir
        self.fiducials = fiducials
        self.log = logging.getLogger('motormaps')
        self.frameInfo = {}
        """frame id -> altitude, insrot, boresightX, boresightY, refused (reason or None)."""

    def fiducialPositions(self):
        """PFI position of every fiducial fibre that has one, complex mm: the positions stage 2
        fitted to."""
        z = (self.fiducials.x_mm + 1j * self.fiducials.y_mm).to_numpy()
        return z[np.isfinite(z)]

    @functools.lru_cache(maxsize=64)
    def _visit(self, visit):
        frames = pd.read_parquet(self.positionsDir / 'visits' / f'{visit}_frames.parquet')
        pose = pd.read_parquet(self.pixelsDir / 'visits' / f'{visit}_frames.parquet',
                               columns=['mcs_frame_id', 'altitude', 'insrot'])
        frames = frames.merge(pose, on='mcs_frame_id', how='left').set_index('mcs_frame_id')
        p = self.positionsDir / 'visits' / f'{visit}_spots.parquet'
        spots = pd.read_parquet(p) if p.exists() else None
        return frames, spots

    def spots(self, scan):
        """Spots of the scan's labelled frames (frame, spot, x, y in PFI mm), without those stage 2
        matched to a fiducial; frames stage 2 did not refit are left out (see frameInfo)."""
        wanted = [int(f) for f in scan.roles.frame]
        out = []
        for visit in sorted({f // 100 for f in wanted}):
            frames, spots = self._visit(visit)
            for f in [f for f in wanted if f // 100 == visit]:
                if f not in frames.index:
                    self.frameInfo[f] = dict(refused='not in stage 2')
                    continue
                fr = frames.loc[f]
                info = dict(altitude=float(fr.altitude), insrot=float(fr.insrot), boresightX=fr.get('boresightX', np.nan),
                            boresightY=fr.get('boresightY', np.nan), refused=None)
                if fr.status != 'ok':
                    info['refused'] = fr.status
                    self.log.warning(f'{scan.run}: frame {f} refused: {fr.status}')
                self.frameInfo[f] = info
                if info['refused'] is None:
                    s = spots[(spots.mcs_frame_id == f) & (spots.fiducialId <= 0)]
                    out.append(pd.DataFrame(dict(frame=f, spot=s.spot_id.to_numpy(), x=s.xPfi.to_numpy(),
                                                 y=s.yPfi.to_numpy())))
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=['frame', 'spot', 'x', 'y'])

    def pose(self, scan):
        """Median altitude, insrot and boresight of the scan's frames read so far, and how many
        frames were refused."""
        info = pd.DataFrame([self.frameInfo[f] for f in scan.roles.frame if f in self.frameInfo])
        if info.empty:
            return dict(altitude=np.nan, insrot=np.nan, boresightX=np.nan, boresightY=np.nan, refused=len(scan.roles))
        return dict(altitude=info.altitude.median(), insrot=info.insrot.median(), boresightX=info.boresightX.median(),
                    boresightY=info.boresightY.median(), refused=int(info.refused.notna().sum()))
