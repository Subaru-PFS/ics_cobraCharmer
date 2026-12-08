"""Tests of ics.cobraCharmer.motormaps.pipeline."""
import types

import numpy as np
import pandas as pd

from ics.cobraCharmer.motormaps import pipeline

CATALOGUE = pd.Series([0j, 10 + 0j, 20 + 0j], index=[1, 2, 3])


def thetaResult(run, cobraId, xc, yc, ok):
    """A ScanResult carrying only what measuredCentres reads."""
    fits = pd.DataFrame(dict(cobraId=cobraId, xc=xc, yc=yc, ok=ok))
    return pipeline.ScanResult(types.SimpleNamespace(run=run), 0, fits, pd.DataFrame())


class TestMeasuredCentres:

    def testNoThetaScans(self):
        """Phi scans only: every centre is the catalogue's, complex, none measured."""
        centres, measured = pipeline.measuredCentres([], CATALOGUE)
        assert centres.dtype == complex and (centres == CATALOGUE).all() and not measured.any()

    def testMedianOfOkFits(self):
        results = [thetaResult('a', [1, 2], [0.1, 10.0], [0.0, 0.5], [True, False]),
                   thetaResult('b', [1, 2], [0.3, 10.2], [0.2, 0.0], [True, True])]
        centres, measured = pipeline.measuredCentres(results, CATALOGUE)
        assert np.isclose(centres[1], 0.2 + 0.1j) and np.isclose(centres[2], 10.2 + 0j) and centres[3] == 20
        assert measured.tolist() == [True, True, False] and centres.dtype == complex

    def testCatalogueNotModified(self):
        before = CATALOGUE.copy()
        pipeline.measuredCentres([thetaResult('a', [1], [5.0], [5.0], [True])], CATALOGUE)
        assert (CATALOGUE == before).all()
