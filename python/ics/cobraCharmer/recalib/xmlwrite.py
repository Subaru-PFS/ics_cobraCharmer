"""Calibration XMLs from a base model: accepted slow maps, status changes, speeds matched to another model,
parked fibres of non-working cobras, FIBER_REFERENCE."""
import xml.etree.ElementTree as ElementTree

import numpy as np

STATUS_FLAGS = ('brokenTheta', 'brokenPhi', 'invisible', 'brokenFiberA', 'brokenFiberB', 'brokenFiberC')


def _index(model, cobraId):
    """Zero-based index of a one-based cobraId of `model`."""
    if not 1 <= int(cobraId) <= model.nCobras:
        raise ValueError(f'cobraId {cobraId} outside 1..{model.nCobras}')
    return int(cobraId) - 1


MAP_NAMES = dict(theta_forward='S1Pm', theta_reverse='S1Nm', phi_forward='S2Pm', phi_reverse='S2Nm')


def withMaps(model, profiles, statusChanges=()):
    """Write accepted slow maps and status changes into `model` (modified in place).

    Every cobra's four slow maps: the profile where it is finite, the model's map otherwise; written
    with pfiDesign.updateMotorMaps (radians per step).  Fast maps, geometry and everything else are
    unchanged.

    Parameters
    ----------
    model : `ics.cobraCharmer.pfiDesign.PFIDesign`
    profiles : `dict`
        cobraIds and, per axis_direction, steps per degree per bin (NaN rows: model's map kept).
    statusChanges : iterable of (`int`, `str` or `list` of `str`)
        cobraId and its pfiDesign.setCobraStatus flags (STATUS_FLAGS): its whole status becomes those
        flags, not OK.

    Returns
    -------
    `dict`
        axis_direction -> number of maps replaced.
    """
    statusChanges = list(statusChanges)
    ids = [int(c) for c, _ in statusChanges]
    repeated = sorted({c for c in ids if ids.count(c) > 1})
    if repeated:
        raise ValueError(f'cobras {repeated} have several status changes: give one list of flags each')
    index = {c: i for i, c in enumerate(profiles['cobraIds'])}
    current = dict(theta_forward=model.S1Pm, theta_reverse=model.S1Nm, phi_forward=model.S2Pm,
                   phi_reverse=model.S2Nm)
    speeds, changed = {}, {}
    for key, stepsPerBin in current.items():
        v = model.angularSteps[:, None] / stepsPerBin                                    # rad/step
        n = 0
        for c, i in index.items():
            s = profiles[key][i]
            if np.all(np.isfinite(s)):
                v[c - 1] = np.deg2rad(1.0 / s)
                n += 1
        speeds[key], changed[key] = v, n
    model.updateMotorMaps(thtFwd=speeds['theta_forward'], thtRev=speeds['theta_reverse'],
                          phiFwd=speeds['phi_forward'], phiRev=speeds['phi_reverse'], useSlowMaps=True)
    for cobraId, flags in statusChanges:
        flags = [flags] if isinstance(flags, str) else list(flags)
        unknown = set(flags) - set(STATUS_FLAGS)
        if unknown or not flags:
            raise ValueError(f'cobra {cobraId}: status {flags} not from {STATUS_FLAGS}')
        i = _index(model, cobraId)
        model.setCobraStatus(int(model.positionerIds[i]), moduleId=int(model.moduleIds[i]),
                             **dict.fromkeys(flags, True))
    return changed


def withSpeedOf(model, other, maps):
    """Scale slow maps of `model` so that a full sweep takes as many steps as on `other`'s map, in place.

    The shape of each map stays `model`'s; its level becomes `other`'s.

    Parameters
    ----------
    model, other : `ics.cobraCharmer.pfiDesign.PFIDesign`
    maps : `dict`
        cobraId -> list of axis_direction (MAP_NAMES keys).

    Returns
    -------
    `dict`
        (cobraId, axis_direction) -> factor applied to the steps per bin.
    """
    if not np.allclose(model.angularSteps, other.angularSteps):
        raise ValueError('the two models bin their maps differently')
    steps = {k: getattr(model, a).copy() for k, a in MAP_NAMES.items()}
    factors = {}
    for cobraId, keys in maps.items():
        i = _index(model, cobraId)
        for key in keys:
            f = getattr(other, MAP_NAMES[key])[i].sum() / steps[key][i].sum()
            steps[key][i] = steps[key][i] * f
            factors[(int(cobraId), key)] = float(f)
    speeds = {k: model.angularSteps[:, None] / v for k, v in steps.items()}
    model.updateMotorMaps(thtFwd=speeds['theta_forward'], thtRev=speeds['theta_reverse'],
                          phiFwd=speeds['phi_forward'], phiRev=speeds['phi_reverse'], useSlowMaps=True)
    return factors


def withParkedCentres(model, parked):
    """Set Geometry_center of non-working cobras to where their fibre is parked, in place.

    Parameters
    ----------
    parked : `pandas.DataFrame`
        cobraId, x, y (mm, frame of the model's centres).  Every cobra must be non-working in `model`.
    """
    for r in parked.itertuples():
        i = _index(model, r.cobraId)
        if model.status[i] & model.COBRA_OK_MASK:
            raise ValueError(f'cobra {r.cobraId} is working: its Geometry_center stays unset')
        kinematics = model.dataContainers[i].find('KINEMATICS')
        for name, value in (('Geometry_center_x', r.x), ('Geometry_center_y', r.y), ('Geometry_center_z', 0.0)):
            node = kinematics.find(name)
            if node is None:
                node = ElementTree.SubElement(kinematics, name)
            node.text = f'{float(value):.4f}'
        model.geoCenters[i] = complex(r.x, r.y)
        model.hasGeomCenter[i] = True


def withFiberReference(model, reference):
    """Add each listed cobra's FIBER_REFERENCE (its fibre position, mm, in the frame of the model's
    centres) to `model`'s ARM_DATA_CONTAINER, in place.

    Parameters
    ----------
    reference : `pandas.DataFrame`
        cobraId, x, y; optional nNights (nights averaged) and scatterUm (median distance of a night
        from the reference, um), written as Nights and Scatter_um.  Every cobra must be visible in
        `model`.
    """
    for r in reference.itertuples():
        i = _index(model, r.cobraId)
        if model.status[i] & model.COBRA_INVISIBLE_MASK:
            raise ValueError(f'cobra {r.cobraId} is invisible: it has no FIBER_REFERENCE')
        container = model.dataContainers[i]
        if container.find('FIBER_REFERENCE') is not None:
            raise RuntimeError(f'cobra {r.cobraId} already has a FIBER_REFERENCE')
        node = ElementTree.SubElement(container, 'FIBER_REFERENCE')
        for name, value in (('Global_pos_x', r.x), ('Global_pos_y', r.y)):
            ElementTree.SubElement(node, name).text = repr(float(value))
        if hasattr(r, 'nNights'):
            ElementTree.SubElement(node, 'Nights').text = str(int(r.nNights))
        if hasattr(r, 'scatterUm'):
            ElementTree.SubElement(node, 'Scatter_um').text = f'{float(r.scatterUm):.1f}'
