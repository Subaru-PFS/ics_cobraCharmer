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
    """Answers every query with `ref`; records the queries."""

    def __init__(self, ref):
        self.ref, self.sql, self.params = ref, [], []

    def query_dataframe(self, sql, params=None):
        self.sql.append(sql)
        self.params.append(params)
        return self.ref


def referenceRow(T):
    return pd.DataFrame(dict(poly_order=[2], coeff_x=[list(T.coeffX)], coeff_y=[list(T.coeffY)]))


NO_ROW = pd.DataFrame(columns=['poly_order', 'coeff_x', 'coeff_y'])


def testReadHomeReference():
    model = fakeModel(n=50)
    T = frameMap()
    db = FakeDb(referenceRow(T))
    transform = hr.readHomeReference(db, model, 123400)
    np.testing.assert_allclose(transform(model.centers), T(model.centers))
    assert 'validated' in db.sql[0]
    assert db.params[0] == dict(frameId=123400, name='ALL_20261208_03')
    assert hr.readHomeReference(FakeDb(NO_ROW), model, 123500) is None


def testParkedPositions():
    model = fakeModel()
    found, notFound, noGeometry = 10, 11, 12
    model.status[[found, notFound, noGeometry]] = 0
    model.hasGeomCenter[[found, notFound]] = True
    model.geoCenters[[found, notFound]] = model.fiberReference[[found, notFound]]
    truth = model.fiberReference.copy()
    truth[found] += 0.2                                     # pushed by a neighbour
    spots = spotsOf(model, truth)
    keep = np.ones(len(spots), dtype=bool)
    keep[[notFound, noGeometry]] = False                    # their fibres are not lit
    spots = spots[keep]

    ident = hr.identify(model, spots)
    parked = hr.parkedPositions(model, ident, spots)
    assert parked[found] == spots[ident.spotIndex[found]]
    np.testing.assert_allclose(parked[notFound], ident.transform(model.geoCenters[[notFound]])[0])
    assert np.isnan(parked[noGeometry])
    assert np.isnan(np.delete(parked, [found, notFound, noGeometry])).all()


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


def similarity(shift, rotation, scale):
    """The PolyTransform z -> shift + scale exp(i rotation) z."""
    c, s = 200 * scale * np.cos(rotation), 200 * scale * np.sin(rotation)
    return hr.PolyTransform([shift.real, -s, c, 0, 0, 0], [shift.imag, c, s, 0, 0, 0], 2)


def smallModel(tmp_path):
    source = pathlib.Path(os.environ['PFS_INSTDATA_DIR']) / 'data/pfi/modules/ALL/ALL.xml'
    root = ElementTree.parse(source).getroot()
    for container in root.findall('ARM_DATA_CONTAINER')[20:]:
        root.remove(container)
    small = tmp_path / 'ALL_test.xml'
    ElementTree.ElementTree(root).write(small)
    return pfiDesign.PFIDesign(small)


def testCarryGeometry(tmp_path):
    model = smallModel(tmp_path)
    xml = {name: getattr(model, name).copy() for name in model.HOME_REFERENCE_GEOMETRY}
    centers = model.centers
    T = similarity(0.05 - 0.03j, 2e-3, 1.0005)

    model.setHomeReference(T)
    assert model.centers is centers
    np.testing.assert_allclose(model.centers, T(xml['centers']), atol=1e-12)
    np.testing.assert_allclose(model.tht0, xml['tht0'] + 2e-3, atol=1e-9)
    np.testing.assert_allclose(model.tht1, xml['tht1'] + 2e-3, atol=1e-9)
    np.testing.assert_allclose(model.L1, xml['L1'] * 1.0005, rtol=1e-9)
    np.testing.assert_allclose(model.L2, xml['L2'] * 1.0005, rtol=1e-9)
    np.testing.assert_allclose(model.toCurrentFrame([1 + 2j]), T(np.array([1 + 2j])))

    other = similarity(-0.02j, -1e-3, 0.9998)
    model.setHomeReference(other)                       # from the XML, not on top of T
    np.testing.assert_allclose(model.centers, other(xml['centers']), atol=1e-12)
    np.testing.assert_allclose(model.L1, xml['L1'] * 0.9998, rtol=1e-9)

    model.resetHomeReference()
    for name in model.HOME_REFERENCE_GEOMETRY:
        np.testing.assert_array_equal(getattr(model, name), xml[name])
    assert model.homeReferenceTransform is None
    np.testing.assert_array_equal(model.toCurrentFrame([1 + 2j]), [1 + 2j])
    model.resetHomeReference()


def testCarryRefusesShear(tmp_path):
    model = smallModel(tmp_path)
    xml = {name: getattr(model, name).copy() for name in model.HOME_REFERENCE_GEOMETRY}
    shear = hr.PolyTransform([0, 0, 200, 0, 0, 0], [0, 200, 200 * 0.01, 0, 0, 0], 2)   # y += 0.01 x
    with pytest.raises(ValueError, match='arm error'):
        model.setHomeReference(shear)
    for name in model.HOME_REFERENCE_GEOMETRY:
        np.testing.assert_array_equal(getattr(model, name), xml[name])
    assert model.homeReferenceTransform is None


def testCarryModel(tmp_path):
    model = smallModel(tmp_path)
    xmlCenters = model.centers.copy()
    T = similarity(0.05 - 0.03j, 2e-3, 1.0005)
    hr.carryModel(model, FakeDb(referenceRow(T)), 123400)
    np.testing.assert_allclose(model.centers, T(xmlCenters), atol=1e-12)
    model.resetHomeReference()

    with pytest.raises(ValueError, match='not a validated home reference'):
        hr.carryModel(model, FakeDb(NO_ROW), 123500)
    np.testing.assert_array_equal(model.centers, xmlCenters)
