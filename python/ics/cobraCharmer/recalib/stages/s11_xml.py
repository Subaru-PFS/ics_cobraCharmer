"""Stages 11, 12, 16, 17: a calibration XML from a base model, with slow maps, status changes, speeds
matched to another model, parked fibres and FIBER_REFERENCE (`recalib.xmlwrite`).

    ./recipe.sh <config.yaml> stages/s11_xml.py <name>

<name> is an entry of ``maps.xml``::

    xml:
      final:                                              # <name>
        stage: 16_xml
        base: {stage: 06_geometry, file: geometry.xml}    # or a path
        profiles: {stage: 15_select, file: profiles.npz}  # optional: slow maps
        statusChanges: [[839, brokenTheta], [1726, [invisible, brokenFiberC]]]    # optional
        matchSpeed:                                       # optional: level of these maps from another XML
          xml: <path>
          maps: {1798: [theta_forward, theta_reverse], 866: [phi_forward, phi_reverse]}
        parkedCentres: {stage: 18_homeReference, file: homeReference.csv}         # optional
        fiberReference: {stage: 18_homeReference, file: homeReference.csv}        # optional
        file: ALL.xml                                     # name of the XML written

parkedCentres sets the Geometry_center of every non-working cobra of the table (after the status changes)
seen on at least ``minNights`` nights (default 5).
Everything not named stays as in the base model.  Writes <file>.
"""
import sys

import numpy as np
import pandas as pd

from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.recalib import layout, xmlwrite

cfg = layout.loadConfig(sys.argv[1])
name = sys.argv[2]
xcfg = cfg['maps']['xml'][name]
stage = layout.Stage(layout.stageDir(cfg, xcfg['stage']))
stage.open()
base = layout.resolveInput(cfg, xcfg['base'])
model = pfiDesign.PFIDesign(base)
extra = dict(xml=name, base=str(base))
if xcfg.get('profiles'):
    p = np.load(layout.resolveInput(cfg, xcfg['profiles']))
    changes = [(int(c), [f] if isinstance(f, str) else [str(x) for x in f]) for c, f in xcfg.get('statusChanges') or []]
    extra['mapsReplaced'] = xmlwrite.withMaps(model, {k: p[k] for k in p.files}, statusChanges=changes)
    extra['statusChanges'] = [list(c) for c in changes]
    for cobraId, flags in changes:
        print(f'cobra {cobraId}: status {model.status[cobraId - 1]:#06x} ({"|".join(flags)})')
elif xcfg.get('statusChanges'):
    raise ValueError(f'maps.xml.{name}: statusChanges need profiles')
if xcfg.get('matchSpeed'):
    other = pfiDesign.PFIDesign(layout.resolveInput(cfg, xcfg['matchSpeed']['xml']))
    factors = xmlwrite.withSpeedOf(model, other, xcfg['matchSpeed']['maps'])
    extra['matchSpeed'] = dict(xml=str(layout.resolveInput(cfg, xcfg['matchSpeed']['xml'])),
                               factors={f'{c} {k}': round(f, 4) for (c, k), f in factors.items()})
    for (c, k), f in factors.items():
        print(f'cobra {c} {k}: steps x {f:.3f}')
if xcfg.get('parkedCentres'):
    t = pd.read_csv(layout.resolveInput(cfg, xcfg['parkedCentres']))
    notOk = (model.status & model.COBRA_OK_MASK) == 0
    t = t[notOk[t.cobraId - 1] & (t.nNights >= int(xcfg.get('minNights', 5)))]
    xmlwrite.withParkedCentres(model, t)
    extra['parkedCentres'] = sorted(int(c) for c in t.cobraId)
    print(f'parked centres of {len(t)} non-working cobras; not seen: '
          f'{sorted(set(np.flatnonzero(notOk) + 1) - set(t.cobraId))}')
if xcfg.get('fiberReference'):
    ref = pd.read_csv(layout.resolveInput(cfg, xcfg['fiberReference']))
    invisible = (model.status & model.COBRA_INVISIBLE_MASK) != 0
    dropped = sorted(int(c) for c in ref.cobraId[invisible[ref.cobraId - 1]])
    ref = ref[~invisible[ref.cobraId - 1]]
    xmlwrite.withFiberReference(model, ref)
    extra['fiberReference'] = len(ref)
    extra['fiberReferenceInvisibleDropped'] = dropped
    print(f'FIBER_REFERENCE of {len(ref)} cobras; invisible, dropped: {dropped}')
model.createCalibrationFile(str(stage.path(xcfg.get('file', 'ALL.xml'))))
print(extra)
print('->', stage.finish(cfg, extra=extra))
