"""MCS spots in PFI mm and in the frame of the XML centres (each frame's anchor fit), and their brightness
normalisation."""

import pathlib

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from ics.cobraCharmer.recalib import crossing

FRAME_COLUMNS = [
    'mcs_frame_id',
    'visit',
    'taken_at',
    'altitude',
    'insrot',
    'positionsStatus',
    'nSpots',
    'nAnchors',
    'anchorRmsUm',
    'ancAx',
    'ancAy',
    'ancBre',
    'ancBim',
]
SPOT_COLUMNS = [
    'mcs_frame_id',
    'spot_id',
    'xPix',
    'yPix',
    'peakvalue',
    'flux',
    'flags',
    'cobra_id',
    'xPfi',
    'yPfi',
    'xXml',
    'yXml',
]


def visitSpots(positionsDir, pixelsDir, visit, anchorRef, anchorClipMm, minAnchors=10):
    """Every MCS spot of one visit, in PFI mm (stage 2) and in the XML frame.

    The anchors' similarity onto `anchorRef` (`crossing.similarity` on the anchors' matched spots of the
    frame) is inverted to give the XML frame.

    Parameters
    ----------
    positionsDir, pixelsDir : `pathlib.Path`
        A run's stage 2 directory and the stage 1 snapshot it read.
    visit : `int`
    anchorRef : `pandas.Series`
        cobraId -> complex mm, the anchors in the XML frame.
    anchorClipMm : `float`
        Clip of the anchor similarity.
    minAnchors : `int`
        Fewest anchors kept for a frame to get the XML frame.

    Returns
    -------
    spots : `pandas.DataFrame` or None
        `SPOT_COLUMNS`: every spot (spot_id != -1); cobra_id -1 unmatched online; xPfi, yPfi, xXml, yXml
        mm, NaN where stage 2 did not refit the frame or the anchor fit failed.
    frames : `pandas.DataFrame` or None
        One row per frame, `FRAME_COLUMNS`: stage 2 status and the anchor fit measured = (ancAx + i ancAy)
        + (ancBre + i ancBim) * reference, its anchors used and rms (um).
    """
    v = int(visit)
    pixelsDir, positionsDir = pathlib.Path(pixelsDir), pathlib.Path(positionsDir)
    exposures = pd.read_parquet(
        pixelsDir / 'visits' / f'{v}_frames.parquet',
        columns=['mcs_frame_id', 'taken_at', 'altitude', 'insrot'],
    ).set_index('mcs_frame_id')
    sp = pixelsDir / 'visits' / f'{v}_spots.parquet'
    if exposures.empty or not sp.exists():
        return None, None
    spots = pd.read_parquet(
        sp,
        columns=[
            'mcs_frame_id',
            'spot_id',
            'mcs_center_x_pix',
            'mcs_center_y_pix',
            'peakvalue',
            'flux',
            'flags',
            'cobra_id',
        ],
    )
    spots = spots[spots.spot_id != -1].rename(columns=dict(mcs_center_x_pix='xPix', mcs_center_y_pix='yPix'))
    if spots.empty:
        return None, None
    status = (
        pd.read_parquet(positionsDir / 'visits' / f'{v}_frames.parquet', columns=['mcs_frame_id', 'status'])
        .set_index('mcs_frame_id')
        .status
    )
    pp = positionsDir / 'visits' / f'{v}_spots.parquet'
    if pp.exists():
        pos = pd.read_parquet(pp, columns=['mcs_frame_id', 'spot_id', 'xPfi', 'yPfi'])
        spots = spots.merge(pos, on=['mcs_frame_id', 'spot_id'], how='left')
    else:
        spots['xPfi'], spots['yPfi'] = np.nan, np.nan
    spots = spots.reset_index(drop=True)
    spots['xXml'], spots['yXml'] = np.nan, np.nan
    frames = []
    for fid, idx in spots.groupby('mcs_frame_id').groups.items():
        e = exposures.loc[fid] if fid in exposures.index else None
        row = dict(
            mcs_frame_id=fid,
            visit=v,
            taken_at=None if e is None else e.taken_at,
            altitude=np.nan if e is None else e.altitude,
            insrot=np.nan if e is None else e.insrot,
            positionsStatus=status.get(fid, 'not in stage 2'),
            nSpots=len(idx),
            nAnchors=0,
            anchorRmsUm=np.nan,
            ancAx=np.nan,
            ancAy=np.nan,
            ancBre=np.nan,
            ancBim=np.nan,
        )
        if row['positionsStatus'] == 'ok':
            s = spots.loc[idx]
            z = (s.xPfi + 1j * s.yPfi).to_numpy()
            pfi = pd.Series(z, index=s.cobra_id.to_numpy())
            measured = pfi[pfi.index.isin(anchorRef.index)]
            measured = measured[~measured.index.duplicated()].reindex(anchorRef.index).to_numpy()
            fit = crossing.similarity(anchorRef.to_numpy(), measured, anchorClipMm, minPoints=minAnchors)
            if fit is not None:
                a, b, used, rms = fit
                xml = (z - a) / b
                spots.loc[idx, 'xXml'], spots.loc[idx, 'yXml'] = xml.real, xml.imag
                row.update(
                    nAnchors=int(used.sum()),
                    anchorRmsUm=1e3 * rms,
                    ancAx=a.real,
                    ancAy=a.imag,
                    ancBre=b.real,
                    ancBim=b.imag,
                )
        frames.append(row)
    for c in ('xPix', 'yPix', 'peakvalue', 'flux', 'xPfi', 'yPfi', 'xXml', 'yXml'):
        spots[c] = spots[c].astype('float32')
    spots['mcs_frame_id'] = spots.mcs_frame_id.astype('int32')
    spots['spot_id'] = spots.spot_id.astype('int32')
    spots['cobra_id'] = spots.cobra_id.astype('int16')
    return spots[SPOT_COLUMNS], pd.DataFrame(frames, columns=FRAME_COLUMNS)


def spotFiles(spotsDir):
    """Spot files of a directory: ``visits/<visit>_spots.parquet`` (stage 20), or
    ``spots_<visit>.parquet``."""
    spotsDir = pathlib.Path(spotsDir)
    if (spotsDir / 'visits').is_dir():
        return sorted((spotsDir / 'visits').glob('*_spots.parquet'))
    return sorted(spotsDir.glob('spots_*.parquet'))


def readSpots(spotsDir, columns):
    """The given columns of every spot file of `spotsDir` (`spotFiles`), one table."""
    return ds.dataset(spotFiles(spotsDir), format='parquet').to_table(columns=columns).to_pandas()


def framePeaks(spotsDir):
    """Median peak of the cobra spots (cobra_id >= 0) of every frame, `pandas.Series` named framePeak."""
    t = readSpots(spotsDir, ['mcs_frame_id', 'cobra_id', 'peakvalue'])
    return t[t.cobra_id >= 0].groupby('mcs_frame_id').peakvalue.median().rename('framePeak')
