"""QA, read only: a run's calibration XML and dot file against a reference calibration.

    ./recipe.sh <config.yaml> stages/q17_compare.py <reference XML> <reference dot file> [out.csv]

Per working cobra of the run's XML (17_xmlAnchors/ALL.xml) against the reference XML: centre (um),
L1, L2 (um), phiIn, phiOut, tht0, tht1 (deg), status, the four slow maps (median over the map's bins
of |new / reference - 1|, %) and FIBER_REFERENCE (um); per dot of the run's dot file
(27_dotFile/<dots.file.name>) against the reference dot file: centre (um) and radius (um).  Prints the
distributions; with out.csv, writes the per-cobra table.
"""
import pathlib
import sys
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.recalib import layout

cfg = layout.loadConfig(sys.argv[1])
refXml, refDots = sys.argv[2], sys.argv[3]
outCsv = sys.argv[4] if len(sys.argv) > 4 else None
runXml = layout.requireComplete(layout.stageDir(cfg, cfg['maps']['xml']['anchors']['stage'])) / 'ALL.xml'
runDots = layout.requireComplete(layout.stageDir(cfg, '27_dotFile')) / cfg['dots']['file']['name']


def fiberReference(path):
    """cobraId -> complex mm of the XML's FIBER_REFERENCE entries."""
    out = {}
    for i, c in enumerate(ElementTree.parse(path).getroot().iter('ARM_DATA_CONTAINER'), 1):
        node = c.find('FIBER_REFERENCE')
        if node is not None:
            out[i] = float(node.find('Global_pos_x').text) + 1j * float(node.find('Global_pos_y').text)
    return pd.Series(out, dtype=complex)


def dangle(a, b):
    return np.rad2deg(np.angle(np.exp(1j * (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))))


new, ref = pfiDesign.PFIDesign(runXml), pfiDesign.PFIDesign(pathlib.Path(refXml))
ids = np.arange(1, new.nCobras + 1)
ok = (new.status & new.COBRA_OK_MASK) > 0
t = pd.DataFrame(dict(cobraId=ids, working=ok, statusChanged=new.status != ref.status,
                      centreUm=1e3 * np.abs(new.centers - ref.centers), dL1Um=1e3 * (new.L1 - ref.L1),
                      dL2Um=1e3 * (new.L2 - ref.L2), dPhiInDeg=dangle(new.phiIn, ref.phiIn),
                      dPhiOutDeg=dangle(new.phiOut, ref.phiOut), dTht0Deg=dangle(new.tht0, ref.tht0),
                      dTht1Deg=dangle(new.tht1, ref.tht1)))
for name in ('S1Pm', 'S1Nm', 'S2Pm', 'S2Nm'):
    a, b = getattr(new, name), getattr(ref, name)
    with np.errstate(divide='ignore', invalid='ignore'):
        t[f'{name}Pct'] = 100 * np.nanmedian(np.abs(a / b - 1), axis=1)
fr = fiberReference(runXml) - fiberReference(refXml)
t['fiberReferenceUm'] = 1e3 * np.abs(fr.reindex(ids).to_numpy())

pd.set_option('display.width', 200)
w = t[t.working]
print(f'run XML {runXml}\nreference {refXml}')
print(f'{len(w)} working cobras; status changed for {int(t.statusChanged.sum())}: '
      f'{list(t.cobraId[t.statusChanged])[:20]}')
cols = ['centreUm', 'dL1Um', 'dL2Um', 'dPhiInDeg', 'dPhiOutDeg', 'dTht0Deg', 'dTht1Deg', 'S1PmPct', 'S1NmPct',
        'S2PmPct', 'S2NmPct']
q = w[cols].abs().quantile([0.5, 0.9, 0.99, 1.0]).T
q.columns = ['|.| p50', 'p90', 'p99', 'max']
q['identical'] = (w[cols].abs() == 0).sum()
print(q.round(4).to_string())
for name in ('S1Pm', 'S1Nm', 'S2Pm', 'S2Nm'):
    print(f'{name}: maps differing (median bin change > 0.1 %): {int((w[f"{name}Pct"] > 0.1).sum())}')
f = t.fiberReferenceUm.dropna()
print(f'FIBER_REFERENCE: {len(f)} anchors, |new - reference| p50 {f.median():.2f} max {f.max():.2f} um')

nd, rd = pd.read_csv(runDots).set_index('spotId'), pd.read_csv(refDots).set_index('spotId')
dc = 1e3 * np.hypot(nd.x - rd.x, nd.y - rd.y)
dr = 1e3 * (nd.r - rd.r)
print(f'\ndots {runDots}\nreference {refDots}')
print(f'{len(dc)} dots: centre |new - reference| p50 {dc.median():.2f} p90 {dc.quantile(0.9):.2f} '
      f'max {dc.max():.2f} um, identical {(dc == 0).sum()}; radius p50 {dr.median():+.2f} '
      f'max |.| {dr.abs().max():.2f} um')
if outCsv:
    t.join(pd.DataFrame(dict(dotCentreUm=dc, dotRadiusUm=dr)), on='cobraId').to_csv(outCsv, index=False)
    print(f'wrote {outCsv}')
