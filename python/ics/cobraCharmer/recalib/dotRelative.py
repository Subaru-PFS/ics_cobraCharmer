"""QA, read only: black dots relative to their own cobra centre, and the centres' non-affine change, between two runs.

    ./recipe.sh <config.yaml> dotRelative.py <run A> <run B> [cobraId ...]

For each run: 17_xmlAnchors/ALL.xml centres and 27_dotFile/black_dots_mm.csv.  Prints |(dot - centre)_B - (dot -
centre)_A| (um) and the centre difference after a similarity and after a 2nd-order map (working cobras), and the
per-cobra S1/S2 slow-map change for the listed cobras (from q17_vs_<run A>.csv of run B).
"""
import pathlib
import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer import pfiDesign

R = pathlib.Path('/home/alefur/devel/claude/fps-recalib-data/runs')
runA, runB = sys.argv[2], sys.argv[3]
watch = [int(c) for c in sys.argv[4:]]


def load(run):
    des = pfiDesign.PFIDesign(R / run / '17_xmlAnchors' / 'ALL.xml')
    ok = (des.status & des.COBRA_OK_MASK) != 0
    dots = pd.read_csv(R / run / '27_dotFile' / 'black_dots_mm.csv')
    return des.centers, ok, dots


def basis(z, order):
    x, y = z.real / 200, z.imag / 200
    return np.column_stack([x ** a * y ** b for n in range(order + 1) for a in range(n + 1) for b in [n - a]])


cA, okA, dA = load(runA)
cB, okB, dB = load(runB)
ok = okA & okB
print('dot file columns:', list(dA.columns))
xcol, ycol = [c for c in dA.columns if c.lower().startswith('x')][0], [c for c in dA.columns if c.lower().startswith('y')][0]
idcol = [c for c in dA.columns if 'cobra' in c.lower() or c.lower() in ('id', 'index')]
n = min(len(dA), len(cA))
dotA = (dA[xcol] + 1j * dA[ycol]).to_numpy()[:n]
dotB = (dB[xcol] + 1j * dB[ycol]).to_numpy()[:n]
rel = 1000 * np.abs((dotB - cB[:n]) - (dotA - cA[:n]))
print(f'dot relative to its own centre, {runB} vs {runA}: p50 {np.median(rel[ok[:n]]):.1f} p90 {np.percentile(rel[ok[:n]], 90):.1f} '
      f'max {rel[ok[:n]].max():.1f} um (working cobras)')
for order in (1, 2):
    if order == 1:
        A = np.column_stack([np.ones(ok.sum()), cA[ok]])
        c, *_ = np.linalg.lstsq(A, cB[ok], rcond=None)
        res = cB[ok] - A @ c
        lab = 'similarity'
    else:
        B = basis(cA[ok], 2)
        cx, *_ = np.linalg.lstsq(B, cB[ok].real, rcond=None)
        cy, *_ = np.linalg.lstsq(B, cB[ok].imag, rcond=None)
        res = cB[ok] - (B @ cx + 1j * (B @ cy))
        lab = '2nd order'
    r = 1000 * np.abs(res)
    print(f'centres {runB} vs {runA} after a {lab}: p50 {np.median(r):.1f} p90 {np.percentile(r, 90):.1f} um')
q = R / runB / f'q17_vs_{runA}.csv'
if watch and q.exists():
    t = pd.read_csv(q)
    key = [c for c in t.columns if 'cobra' in c.lower()][0]
    cols = [key] + [c for c in t.columns if c.startswith('S1') or c.startswith('S2') or c in ('centreUm', 'status')]
    print(t[t[key].isin(watch)][cols].round(2).to_string(index=False))
