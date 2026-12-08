"""Per-cobra exceptions to the motormaps rules, named in the configuration."""
import contextlib

from ics.cobraCharmer.motormaps import theta


@contextlib.contextmanager
def partialArcAccepted(cobraIds):
    """Within the block, a theta fit of one of `cobraIds` whose only fault is a partial arc is 'ok'.

    A cobra whose theta is blocked by a neighbour sweeps less than ``theta.MIN_ARC_DEG`` in every scan;
    accepted, its fits give its theta centre and the moves over the arc it does sweep.  Every other
    outcome ('noMovingSpot', 'fewPoints', 'radiusOff') still refuses the fit.

    Parameters
    ----------
    cobraIds : iterable of `int`, or None
    """
    ids = {int(c) for c in cobraIds or []}
    original = theta._outcomes

    def outcomes(fits, reach, nFrames):
        out = original(fits, reach, nFrames)
        out[(out == 'partialArc') & fits.cobraId.isin(ids)] = 'ok'
        return out

    theta._outcomes = outcomes
    try:
        yield
    finally:
        theta._outcomes = original
