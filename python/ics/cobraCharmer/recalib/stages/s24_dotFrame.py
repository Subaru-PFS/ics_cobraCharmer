"""Stage 24: the nominal dot file in the frame of the XML centres, and its checks.

    ./recipe.sh <config.yaml> stages/s24_dotFrame.py

The nominal dots ``dots.nominal`` through the mean, over the crossing pairs of stage 23, of K = A^-1 o D
(`recalib.dotframe`).  The XML ``dots.xml`` serves the checks only (theta-axis tie, reach).  Reads nights.csv
and centres.csv.gz of stage 23 (``dots.inputs.nights``, ``dots.inputs.centres``) and the crossing data of
stage 22 (``dots.inputs.crossings``).  Writes ``24_dotFrame/``: dotFrame.csv (the dot file), ties.csv (per
pair), leaveOneOut.csv, qaDots.csv (per pair and dot: residual to the file, XML frame) and report.txt.
"""

import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.recalib import dotframe, layout, stageInputs

cfg = layout.loadConfig(sys.argv[1])
dcfg, fcfg = cfg['dots'], cfg['dots']['frame']
dataDir = stageInputs.resolve(cfg, 'dots', 'crossings', {'stage': '22_crossings', 'file': '.'})
nightsCsv = stageInputs.resolve(cfg, 'dots', 'nights', {'stage': '23_dotNights', 'file': 'nights.csv'})
centresCsv = stageInputs.resolve(cfg, 'dots', 'centres', {'stage': '23_dotNights', 'file': 'centres.csv.gz'})
xmlPath = layout.resolveInput(cfg, dcfg['xml'])
stage = layout.Stage(layout.stageDir(cfg, '24_dotFrame'))
stage.open()
report = []


def say(text):
    print(text, flush=True)
    report.append(text)


model = pfiDesign.PFIDesign(xmlPath)
working = (model.status & model.COBRA_OK_MASK) > 0
xmlCentres = pd.Series(model.centers, index=np.arange(1, model.nCobras + 1))
nights = dotframe.complexColumns(
    pd.read_csv(nightsCsv).dropna(subset=['dotA', 'ancA']), ['dotA', 'dotB', 'ancA', 'ancB']
)
centres = dotframe.complexColumns(pd.read_csv(centresCsv), ['centre'])
dots = pd.read_csv(layout.resolveInput(cfg, dcfg['nominal'])).set_index('spotId')
nominal = dots.x + 1j * dots.y

rows, perDot = dotframe.frameTies(
    nights, centres, dataDir, xmlCentres, working, fcfg['axisClipMm'], fcfg['minSpanDeg'], fcfg['maxRmsUm']
)
t = dotframe.tieTable(rows, nominal)
pd.set_option('display.width', 200)
say(t.drop(columns=['kCA', 'kCB']).round(1).to_string(index=False))
kA, kB = t.kCA.mean(), t.kCB.mean()
new = kA + kB * nominal
say(
    f'\nmean K (via the anchors): shift {1e3 * kA.real:.1f} / {1e3 * kA.imag:.1f} um, rotation '
    f'{np.rad2deg(np.angle(kB)) * 3600:.1f} arcsec, scale {1e6 * (abs(kB) - 1):.1f} ppm'
)
loo = dotframe.leaveOneOut(t, perDot, nominal)
say(
    '\nleave one pair out, median per-dot distance measured - file (um):\n'
    + loo.round(1).to_string(index=False)
)

perDot['resid'] = perDot.measured - new.reindex(perDot.cobraId).to_numpy()
perDot['residX'], perDot['residY'] = perDot.resid.apply(lambda v: v.real), perDot.resid.apply(
    lambda v: v.imag
)
for name, f in (('nominal', nominal), ('new', new)):
    d, out, phi = dotframe.reach(f, xmlCentres, model, working)
    say(
        f'{name} file: dot to centre median {d:.3f} mm, working cobras with the dot centre out of reach '
        f'{out}, '
        f'dot-centre phi median {phi:.1f} deg'
    )

out = dots.copy()
out['x'], out['y'] = new.to_numpy().real, new.to_numpy().imag
stage.writeCsv('dotFrame.csv', out.reset_index())
stage.writeCsv('ties.csv', t)
stage.writeCsv('leaveOneOut.csv', loo)
stage.writeCsv('qaDots.csv', perDot.drop(columns=['resid', 'measured']))
(stage.path('report.txt')).write_text('\n'.join(report) + '\n')
done = stage.finish(
    cfg,
    extra=dict(
        nights=str(nightsCsv),
        xml=str(xmlPath),
        nominal=str(dcfg['nominal']),
        K=dict(
            shiftXUm=float(1e3 * kA.real),
            shiftYUm=float(1e3 * kA.imag),
            rotArcsec=float(np.rad2deg(np.angle(kB)) * 3600),
            scalePpm=float(1e6 * (abs(kB) - 1)),
        ),
    ),
)
print(f'wrote {done}')
