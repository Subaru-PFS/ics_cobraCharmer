"""QA, read only: the dot file's reproducibility, from two independent halves of its data.

    ./recipe.sh <config.yaml> stages/q27_splitHalf.py <visit|night>

The stage 20 spots and the stage 25 dark points are split in two by visit parity (``visit``) or by
alternate HST nights (``night``, noon to noon, taken_at of the pixel snapshot frames); each half is edge
fitted (`recalib.dotedge.fleet`, from the stage 24 dot file, as stage 26) and made into a dot file
(`recalib.dotedge.edgeFile`, as stage 27).  Per dot used by the edge in both halves: |A - B| (um); half
of it estimates the full file's error.  Writes <run>/q27_splitHalf_<mode>.csv: spotId, xA, yA, xB, yB
(mm), dUm, sourceA, sourceB, and the full file's offset and sigma.
"""
import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer.recalib import dotedge, dotspots, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
mode = sys.argv[2]
ecfg, fcfg = cfg['dots']['edge'], cfg['dots']['file']
spotsDir = stageInputs.resolve(cfg, 'dots', 'spots', {'stage': '20_dotSpots', 'file': '.'})
peakCsv = stageInputs.resolve(cfg, 'dots', 'framePeak', {'stage': '21_framePeak', 'file': 'framePeak.csv'})
dotCsv = stageInputs.resolve(cfg, 'dots', 'dotFrame', {'stage': '24_dotFrame', 'file': 'dotFrame.csv'})
darkCsv = stageInputs.resolve(cfg, 'dots', 'darkPoints', {'stage': '25_darkPoints', 'file': 'darkPoints.csv.gz'})
fullDir = layout.requireComplete(layout.stageDir(cfg, '27_dotFile'))


def nightOf(visits):
    """HST night (noon to noon) of each visit, from the first frame of the pixel snapshot."""
    out = {}
    for v in visits:
        f = pd.read_parquet(layout.pixelsDir(cfg) / 'visits' / f'{v}_frames.parquet', columns=['taken_in_hst_at'])
        out[v] = (pd.to_datetime(f.taken_in_hst_at.iloc[0]) - pd.Timedelta(hours=12)).date()
    return pd.Series(out)


if __name__ == '__main__':
    spots = dotspots.readSpots(spotsDir, ['mcs_frame_id', 'cobra_id', 'xXml', 'yXml', 'peakvalue'])
    peak = pd.read_csv(peakCsv).set_index('mcs_frame_id').framePeak
    frame = pd.read_csv(dotCsv).set_index('spotId')
    dark = pd.read_csv(darkCsv)
    spotVisit = spots.mcs_frame_id // 100
    if mode == 'visit':
        halfOfSpot, halfOfDark = spotVisit % 2, dark.visit % 2
    elif mode == 'night':
        visits = np.union1d(spotVisit.unique(), dark.visit.unique())
        night = nightOf(visits)
        index = {n: i for i, n in enumerate(sorted(night.unique()))}
        half = night.map(index) % 2
        halfOfSpot, halfOfDark = spotVisit.map(half), dark.visit.map(half)
    else:
        raise ValueError(f'mode {mode}: visit or night')

    files = {}
    for h in (0, 1):
        s, d = spots[halfOfSpot.to_numpy() == h], dark[halfOfDark.to_numpy() == h]
        print(f'half {h}: {len(s)} spots of {s.mcs_frame_id.nunique()} frames, {len(d)} dark points', flush=True)
        edge = dotedge.fleet(s, peak, frame, d, ecfg['nearMm'], ecfg['farMm'], ecfg['darkMm'], ecfg['radiiDots'],
                             ecfg['seed'], int(cfg['dots'].get('workers', 8)), log=lambda m: None)
        files[h] = dotedge.edgeFile(frame, edge, fcfg['minEdgePoints'], fcfg['maxMoveUm'])

    (a, pa), (b, pb) = files[0], files[1]
    a, b = a.set_index('spotId'), b.set_index('spotId')
    full = pd.read_csv(fullDir / 'edgeProvenance.csv', index_col=0)
    t = pd.DataFrame(dict(xA=a.x, yA=a.y, xB=b.x, yB=b.y, sourceA=pa.source, sourceB=pb.source))
    t['dUm'] = 1000 * np.abs((t.xA - t.xB) + 1j * (t.yA - t.yB))
    t = t.join(full[['source', 'offsetXUm', 'offsetYUm', 'sigmaXUm', 'sigmaYUm']])
    both = (t.sourceA == 'edge') & (t.sourceB == 'edge')
    d = t.dUm[both]
    sig = np.hypot(t.sigmaXUm, t.sigmaYUm)[both]
    print(f'{mode} split: {both.sum()} dots edge-fitted in both halves (of {len(t)}); |A - B| p50 {d.median():.1f} '
          f'p90 {d.quantile(.9):.1f} max {d.max():.1f} um; implied error of the full file p50 {d.median() / 2:.1f} um; '
          f'the fit\'s own sigma (full) p50 {sig.median():.1f} um')
    print('largest |A - B|:', ', '.join(f'{int(i)} {v:.0f}' for i, v in d.sort_values(ascending=False).head(10).items()))
    path = layout.runDir(cfg) / f'q27_splitHalf_{mode}.csv'
    t.to_csv(path)
    print(f'wrote {path}')
