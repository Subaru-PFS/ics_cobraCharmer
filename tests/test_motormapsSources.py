"""Tests of ics.cobraCharmer.motormaps.sources against transforms built with pfs_utils, the stored
positions written at the float32 precision opdb keeps them at."""
import types

import numpy as np
import pandas as pd
import pytest

import pfs.utils.coordinates.transform as transformUtils
from ics.cobraCharmer.motormaps import sources

BORESIGHT = (4458.2, 2807.5)
POSE = types.SimpleNamespace(altitude=60.0, insrot=12.0)


def onlineTransform():
    t = transformUtils.fromCameraName(sources.CAMERA, altitude=POSE.altitude, insrot=POSE.insrot)
    t.mcs_boresight_x_pix, t.mcs_boresight_y_pix = BORESIGHT
    return t


def paramRow(t, camera=sources.CAMERA, boresight=BORESIGHT):
    x0, y0, theta, dscale, scale2 = t.mcsDistort.getArgs()
    return types.SimpleNamespace(camera_name=camera, x0=x0, y0=y0, theta=theta, dscale=dscale, scale2=scale2,
                                 mcs_boresight_x_pix=boresight[0], mcs_boresight_y_pix=boresight[1])


def matchedSpots(t, n=60, seed=0):
    rng = np.random.default_rng(seed)
    px, py = rng.uniform(1000, 8000, n), rng.uniform(800, 5000, n)
    x, y = t.mcsToPfi(px, py)
    return pd.DataFrame(dict(px=px, py=py, x=np.float32(x), y=np.float32(y)))


class TestFrameTransform:

    def testReproduced(self):
        t = onlineTransform()
        out, info = sources.frameTransform(POSE, paramRow(t), matchedSpots(t))
        assert out is not None and info['refused'] is None and info['residualUm'] < 0.05
        x, y = out.mcsToPfi(np.array([4000.0]), np.array([3000.0]))
        assert np.allclose((x, y), t.mcsToPfi(np.array([4000.0]), np.array([3000.0])))

    def testOtherCamera(self):
        t = onlineTransform()
        out, info = sources.frameTransform(POSE, paramRow(t, camera='rmod_71m'), matchedSpots(t))
        assert out is None and 'rmod_71m' in info['refused']

    def testNoStoredBoresight(self):
        t = onlineTransform()
        out, info = sources.frameTransform(POSE, paramRow(t, boresight=(np.nan, np.nan)), matchedSpots(t))
        assert out is None and info['refused'] == 'no stored boresight'

    def testNoMatchedFiducial(self):
        t = onlineTransform()
        out, info = sources.frameTransform(POSE, paramRow(t), matchedSpots(t).iloc[:0])
        assert out is None and 'no matched fiducial' in info['refused']

    @pytest.mark.parametrize('shiftUm', [0.2, 5.0])
    def testStoredPositionsNotReproduced(self, shiftUm):
        t = onlineTransform()
        m = matchedSpots(t)
        m['x'] += shiftUm * 1e-3
        out, info = sources.frameTransform(POSE, paramRow(t), m)
        assert out is None and info['residualUm'] == pytest.approx(shiftUm, rel=0.05)

    def testWrongBoresight(self):
        """A boresight off by one pixel moves PFI positions far beyond the guard."""
        t = onlineTransform()
        out, info = sources.frameTransform(POSE, paramRow(t, boresight=(BORESIGHT[0] + 1, BORESIGHT[1])),
                                           matchedSpots(t))
        assert out is None and info['residualUm'] > 10


class FakeDb:
    """Answers OpdbSource's queries for two frames: 1 reproduced, 2 with another camera."""

    def __init__(self):
        t = onlineTransform()
        self.matched = pd.concat([matchedSpots(t).assign(frame=f) for f in (1, 2)], ignore_index=True)
        p = paramRow(t)
        self.params = pd.DataFrame([dict(vars(p), mcs_frame_id=1), dict(vars(p), mcs_frame_id=2, camera_name='rmod_71m')])
        self.data = pd.DataFrame(dict(frame=[1, 1, 1, 2], spot=[1, 2, 3, 1], px=[4000.0, 5000, 6000, 4000],
                                      py=[3000.0, 3000, 3000, 3000]))

    def query_dataframe(self, sql, params=None):
        if 'FROM mcs_data WHERE' in sql:
            return self.data.copy()
        if 'FROM fiducial_fiber_match WHERE' in sql:
            return pd.DataFrame(dict(frame=[1], spot=[3]))
        if 'FROM mcs_exposure' in sql:
            return pd.DataFrame(dict(frame=[1, 2], altitude=POSE.altitude, insrot=POSE.insrot))
        if 'FROM mcs_pfi_transformation' in sql:
            return self.params.copy()
        if 'fiducial_fiber_match m JOIN mcs_data' in sql:
            return self.matched.copy()
        raise AssertionError(sql)


class TestOpdbSource:

    def testSpots(self):
        """Fiducial spots are left out, refused frames dropped, the rest through their transform."""
        src = sources.OpdbSource(FakeDb())
        scan = types.SimpleNamespace(run='r', roles=pd.DataFrame(dict(frame=[1, 2])))
        spots = src.spots(scan)
        assert spots.frame.tolist() == [1, 1] and spots.spot.tolist() == [1, 2]
        x, y = onlineTransform().mcsToPfi(np.array([4000.0, 5000]), np.array([3000.0, 3000]))
        assert np.allclose(spots.x, x) and np.allclose(spots.y, y)
        assert src.frameInfo[1]['refused'] is None and 'rmod_71m' in src.frameInfo[2]['refused']
        assert src.pose(scan)['refused'] == 1
