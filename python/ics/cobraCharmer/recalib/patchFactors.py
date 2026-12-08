"""QA, read only: what the 2026-11-25 slow-map patch did per cobra and map, and where the 7.4.51 run's maps sit.

    ./recipe.sh <config.yaml> patchFactors.py <cobraId ...>

Per cobra and slow map (S1Pm, S1Nm, S2Pm, S2Nm): median over bins of _25_01 / _23_01 (the patch) and of the run's
17_xmlAnchors map / _23_01, with their 16-84 % spread over bins.
"""
import pathlib
import sys

import numpy as np

from ics.cobraCharmer import pfiDesign

ALL = pathlib.Path('/software/devel/alefur/pfs_instdata/data/pfi/modules/ALL')
RUN = pathlib.Path('/home/alefur/devel/claude/fps-recalib-data/runs/2026-12-07_7451_boresightFilled/17_xmlAnchors/ALL.xml')
ids = [int(c) for c in sys.argv[2:]]
old = pfiDesign.PFIDesign(ALL / 'ALL_20261123_01.xml')
pat = pfiDesign.PFIDesign(ALL / 'ALL_20261125_01.xml')
new = pfiDesign.PFIDesign(RUN)
for c in ids:
    i = c - 1
    parts = []
    for m in ('S1Pm', 'S1Nm', 'S2Pm', 'S2Nm'):
        o, p, n = getattr(old, m)[i], getattr(pat, m)[i], getattr(new, m)[i]
        with np.errstate(all='ignore'):
            rp, rn = p / o, n / o
        rp, rn = rp[np.isfinite(rp)], rn[np.isfinite(rn)]
        parts.append(f'{m} patch {np.median(rp):.3f}' + (f' (+-{(np.percentile(rp, 84) - np.percentile(rp, 16)) / 2:.3f})' if np.ptp(rp) > 1e-6 else '')
                     + f' new {np.median(rn):.3f}')
    print(f'{c:5d}: ' + ' | '.join(parts))
