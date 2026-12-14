import os
import pathlib
import types
import xml.etree.ElementTree as ElementTree

import numpy as np
import pandas as pd
import pytest

from ics.cobraCharmer import homeReference as hr
from ics.cobraCharmer import pfiDesign
from ics.cobraCharmer.recalib import xmlwrite

OK, INVISIBLE = int(pfiDesign.PFIDesign.COBRA_OK_MASK), int(pfiDesign.PFIDesign.COBRA_INVISIBLE_MASK)


def frameMap():
    """A 2nd-order map close to the identity: shift, scale, rotation, small distortion."""
    coeffX = np.array([0.3, 0.02, 200.04, 0.01, -0.02, 0.015])
    coeffY = np.array([-0.2, 199.97, -0.03, 0.012, 0.01, -0.01])
    return hr.PolyTransform(coeffX, coeffY, 2)


def fakeModel(n=400, seed=1):
    """Cobras on a 8 mm grid, fibre at home 2 mm off the centre; every one working and visible."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n)))
    centers = np.array([8.0 * (i % side - side / 2) + 8j * (i // side - side / 2) for i in range(n)])
    home = centers + 2.0 * np.exp(1j * rng.uniform(0, 2 * np.pi, n))
    return types.SimpleNamespace(
        nCobras=n, status=np.full(n, OK, dtype='u2'), COBRA_OK_MASK=OK, COBRA_INVISIBLE_MASK=INVISIBLE,
        centers=centers, L1=np.full(n, 2.4), L2=np.full(n, 2.4),
        fiberReference=home.copy(), hasFiberReference=np.ones(n, dtype=bool),
        geoCenters=np.full(n, np.nan + 1j * np.nan), hasGeomCenter=np.zeros(n, dtype=bool),
        modelInfo={pathlib.Path('/x/ALL_20261208_03.xml'): {}})


def spotsOf(model, positions, seed=2, noiseMm=0.015):
    rng = np.random.default_rng(seed)
    z = frameMap()(positions)
    return z + noiseMm * (rng.normal(size=len(z)) + 1j * rng.normal(size=len(z)))


def testIdentityAndFit():
    z = np.array([10 + 20j, -50 + 3j, np.nan])
    np.testing.assert_allclose(hr.PolyTransform.identity()(z[:2]), z[:2])
    assert np.isnan(hr.PolyTransform.identity()(z)[2])

    rng = np.random.default_rng(0)
    src = rng.uniform(-200, 200, 500) + 1j * rng.uniform(-200, 200, 500)
    dst = frameMap()(src)
    dst[:5] += 0.5                                          # five outliers
    T, used, rmsUm = hr.PolyTransform.fit(src, dst, maxResidual=0.06)
    assert not used[:5].any() and used[5:].all()
    assert rmsUm < 1e-3
    np.testing.assert_allclose(T(src[5:]), dst[5:], atol=1e-6)


def testIdentifyHomeFrame():
    model = fakeModel()
    parked, invisible, away = 10, 20, 30
    model.status[parked] = 0
    model.status[invisible] = INVISIBLE
    model.hasFiberReference[invisible] = False
    model.fiberReference[invisible] = np.nan

    truth = model.fiberReference.copy()
    truth[parked] += 0.2                                    # pushed by a neighbour
    truth[away] = model.centers[away] - 3.0                 # working, not at home, within reach
    truth[invisible] = model.centers[invisible] + 1.0       # an invisible fibre that lights up
    spots = spotsOf(model, truth)

    ident = hr.identify(model, spots)
    expected = np.arange(model.nCobras)
    expected[invisible] = -1
    np.testing.assert_array_equal(ident.spotIndex, expected)
    assert ident.stage[parked] == 2 and ident.stage[away] == 2 and ident.stage[invisible] == 0
    assert ident.nSpotsLeft == 1 and ident.nLeftover == 2
    assert ident.nWorking == model.nCobras - 2 and ident.nMatched == ident.nWorking - 1
    assert 15 < ident.rmsUm < 30
    assert ident.failures() == []


def testIdentifyRejectsPartialHome():
    model = fakeModel()
    truth = model.fiberReference.copy()
    truth[::2] = model.centers[::2] + 2.0j * np.exp(1j * np.arange(len(truth[::2])))   # half not at home
    ident = hr.identify(model, spotsOf(model, truth))
    assert ident.failures()[0].startswith(f'{ident.nMatched}/{ident.nWorking} working cobras matched')


class FakeDb:
    def __init__(self, ref, match):
        self.ref, self.match = ref, match

    def query_dataframe(self, sql, params=None):
        return self.ref if 'mcs_home_reference' in sql else self.match


def testHomeReference():
    model = fakeModel(n=50)
    model.status[[3, 4]] = 0
    model.hasGeomCenter[[3, 4]] = True
    model.geoCenters[[3, 4]] = model.centers[[3, 4]] + 1.0
    home = hr.HomeReference(model)
    assert home.name == 'ALL_20261208_03'

    empty = pd.DataFrame(columns=['mcs_frame_id', 'poly_order', 'coeff_x', 'coeff_y', 'taken_at'])
    assert home.refresh(FakeDb(empty, None)) is None
    np.testing.assert_allclose(home.centers(), model.centers)
    np.testing.assert_allclose(home.parkedPositions()[[3, 4]], model.geoCenters[[3, 4]])

    T = frameMap()
    ref = pd.DataFrame(dict(mcs_frame_id=[123400], poly_order=[2], coeff_x=[list(T.coeffX)],
                            coeff_y=[list(T.coeffY)], taken_at=[pd.Timestamp('2026-12-09')]))
    match = pd.DataFrame(dict(cobra_id=[1, 4], x=[1.0, 5.0], y=[2.0, 6.0]))       # cobra 1 is working
    assert home.refresh(FakeDb(ref, match)) == 123400
    np.testing.assert_allclose(home.centers(), T(model.centers))
    np.testing.assert_allclose(home.fiberReference(), T(model.fiberReference))
    parked = home.parkedPositions()
    assert np.isnan(parked[0]) and parked[3] == 5 + 6j
    np.testing.assert_allclose(parked[4], T(model.geoCenters[[4]])[0])


def testFiberReferenceRoundTrip(tmp_path):
    """FIBER_REFERENCE written by recalib.xmlwrite reads back in PFIDesign; an invisible cobra has none."""
    source = pathlib.Path(os.environ['PFS_INSTDATA_DIR']) / 'data/pfi/modules/ALL/ALL.xml'
    root = ElementTree.parse(source).getroot()
    for container in root.findall('ARM_DATA_CONTAINER')[3:]:
        root.remove(container)
    for container in root.findall('ARM_DATA_CONTAINER'):
        for node in container.findall('FIBER_REFERENCE'):
            container.remove(node)
    root.findall('ARM_DATA_CONTAINER')[2].find('DATA_HEADER').find('Status').text = str(INVISIBLE)
    small = tmp_path / 'ALL_test.xml'
    ElementTree.ElementTree(root).write(small)

    model = pfiDesign.PFIDesign(small)
    xmlwrite.withFiberReference(model, pd.DataFrame(dict(cobraId=[1, 2], x=[1.5, 2.5], y=[-1.0, -2.0])))
    with pytest.raises(ValueError, match='invisible'):
        xmlwrite.withFiberReference(model, pd.DataFrame(dict(cobraId=[3], x=[0.0], y=[0.0])))
    out = tmp_path / 'ALL_out.xml'
    model.createCalibrationFile(str(out))

    back = pfiDesign.PFIDesign(out)
    np.testing.assert_array_equal(back.hasFiberReference, [True, True, False])
    np.testing.assert_allclose(back.fiberReference[:2], [1.5 - 1j, 2.5 - 2j])
    assert hr.calibModelName(back) == 'ALL_out'


def testRowIsPlainPython():
    model = fakeModel(n=100)
    row = hr.identify(model, spotsOf(model, model.fiberReference)).row(np.int64(1234500), 'ALL_x', validated=True)
    assert row['mcs_frame_id'] == 1234500 and row['validated'] is True and row['poly_order'] == 2
    for key, value in row.items():
        assert type(value) in (int, float, str, bool, list), key
    assert all(type(c) is float for c in row['coeff_x'] + row['coeff_y'])


def testMatchNearestSkipsNaN():
    spots = np.array([np.nan, 1.05 + 0j, 5 + 0j])
    np.testing.assert_array_equal(hr.matchNearest(np.array([1 + 0j, np.nan, 5.02 + 0j]), spots, 0.1), [1, -1, 2])
    np.testing.assert_array_equal(hr.matchNearest(np.array([1 + 0j]), np.array([np.nan + 0j]), 0.1), [-1])


def testParkedCobraBoundInStageB():
    """A non-working cobra takes a free spot within reach only near where it is expected."""
    model = fakeModel()
    parked, noRef = 10, 11
    model.status[[parked, noRef]] = 0
    model.hasFiberReference[noRef] = False
    model.fiberReference[noRef] = np.nan
    truth = model.fiberReference.copy()
    truth[parked] = model.centers[parked] + 3.5           # within reach, ~1.5 mm or more from its reference
    truth[noRef] = model.centers[noRef] + 1.0             # no reference, no Geometry_center
    ident = hr.identify(model, spotsOf(model, truth))
    assert ident.spotIndex[parked] == -1 and ident.spotIndex[noRef] == -1
    assert ident.nSpotsLeft == 2

    model.hasGeomCenter[noRef] = True
    model.geoCenters[noRef] = model.centers[noRef] + 1.1  # 0.1 mm from its fibre
    ident = hr.identify(model, spotsOf(model, truth))
    assert ident.spotIndex[noRef] == noRef and ident.stage[noRef] == 2


def testInitialTransform():
    """A frame that drifted 0.8 mm from the model frame is found from the previous reference's transform."""
    model = fakeModel()
    T = frameMap()
    previous = hr.PolyTransform(T.coeffX + np.array([0.8, 0, 0, 0, 0, 0]), T.coeffY, 2)    # x + 0.8 mm
    spots = previous(model.fiberReference) + 0.02
    assert hr.identify(model, spots).nMatched == 0
    ident = hr.identify(model, spots, initial=previous)
    assert ident.nMatched == ident.nWorking and ident.failures() == []


def testMatchedPositionsAndMapping():
    model = fakeModel(n=50)
    home = hr.HomeReference(model)
    assert np.isnan(home.matchedPositions()).all()
    T = frameMap()
    ref = pd.DataFrame(dict(mcs_frame_id=[123400], poly_order=[2], coeff_x=[list(T.coeffX)],
                            coeff_y=[list(T.coeffY)], taken_at=[pd.Timestamp('2026-12-09')]))
    match = pd.DataFrame(dict(cobra_id=[1, 4, 99], x=[1.0, 5.0, 0.0], y=[2.0, 6.0, 0.0]))     # 99: not a cobra
    home.refresh(FakeDb(ref, match))
    m = home.matchedPositions()
    assert m[0] == 1 + 2j and m[3] == 5 + 6j and np.isnan(m[[1, 2]]).all()
    np.testing.assert_allclose(home.toReference(model.centers[:3]), T(model.centers[:3]))
