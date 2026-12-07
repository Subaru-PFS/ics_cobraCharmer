""" The on-time to speed model of a cobra motor.

    speed = p0 * ((t**p2 + p1**p2)**(1/p2) - p1)

With p2 = 2 the speed rises as t**2/(2*p1) well below the knee p1 and linearly well
above it.  Most callers only ask what on-time changes the speed by some ratio; p0
cancels out of that, so the knee p1 is the parameter that matters.

This module is the one place the fleet-wide default knees are defined.  Every user of
the model (CobraCoach, PFI, engineer) builds its SpeedModel through `forMotor`.
"""

import logging
import numpy as np
from scipy import optimize

# Fleet-wide knee (seconds) of the on-time to speed curve, per motor.  These were
# CobraCoach's values; PFI, engineer and moduleTest used 0.09/0.07 before they shared
# this definition.
THETA_P1 = 0.088
PHI_P1 = 0.072
DEFAULT_P1 = dict(theta=THETA_P1, phi=PHI_P1)


class SpeedModel():
    def __init__(self, p0=1.0, p1=0.08, p2=2, logLevel=logging.INFO):
        self.logger = logging.getLogger('speedModel')
        self.logger.setLevel(logLevel)
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2

    @classmethod
    def forMotor(cls, motor, **kwargs):
        """ A model with the fleet-wide default knee of a motor, 'theta' or 'phi'. """
        if motor not in DEFAULT_P1:
            raise ValueError(f"motor must be 'theta' or 'phi', not {motor}")
        return cls(p1=DEFAULT_P1[motor], **kwargs)

    def __repr__(self):
        return f'SpeedModel(p0={self.p0}, p1={self.p1}, p2={self.p2})'

    def toSpeed(self, ontime, p0=None, p1=None, p2=None):
        """ convert ontime to speed """
        if p0 is None:
            p0 = self.p0
        if p1 is None:
            p1 = self.p1
        if p2 is None:
            p2 = self.p2
        return speedFunc(ontime, p0, p1, p2)

    def toOntime(self, speed, p0=None, p1=None, p2=None):
        """ convert speed to ontime """
        if p0 is None:
            p0 = self.p0
        if p1 is None:
            p1 = self.p1
        if p2 is None:
            p2 = self.p2
        return invSpeedFunc(speed, p0, p1, p2)

    def scalingSpeed(self, ontime, scaling):
        """ The on-time that runs the motor `scaling` times as fast as `ontime` does.

        Independent of p0.  NaN when no on-time gives that speed.
        """
        return self.toOntime(self.toSpeed(ontime) * scaling)

    def speedRatio(self, ontime, newOntime):
        """ How many times faster `newOntime` runs the motor than `ontime`.  Independent of p0. """
        return self.toSpeed(newOntime) / self.toSpeed(ontime)

    def getOntimeFromData(self, speed, lastSpeed, lastOntime):
        """ calculate ontime for a given speed from last data
            only update the p0 parameter
        """
        p0 = lastSpeed / self.toSpeed(lastOntime, p0=1)
        return self.toOntime(speed, p0=p0)

    def buildModel(self, speed_data, ontime_data):
        """ Fit p0 and p1 to measured speeds at the given on-times; p2 is kept.

        On success the model is updated and False is returned; on failure the model is
        left unchanged and True is returned.  The input arrays are not modified.
        """
        s = np.array(speed_data, dtype=float)
        t = np.array(ontime_data, dtype=float)

        def fit(s):
            # speedFunc's p2 keeps its default (2); only p0 and p1 are fitted.
            params, _ = optimize.curve_fit(speedFunc, t, s, p0=[10, 0.06])
            return params

        try:
            params = fit(s)
            if params[0] < 0 or params[1] < 0:
                # As before: replace the speeds measured at the longest on-time with
                # their largest value and try again.
                self.logger.warning('Building model failed, trying again')
                longest = t == np.max(t)
                s[longest] = np.max(s[longest])
                params = fit(s)
        except (RuntimeError, ValueError, optimize.OptimizeWarning) as e:
            self.logger.warning(f'Building model failed: {e}')
            return True

        if params[0] < 0 or params[1] < 0 or not np.all(np.isfinite(params)):
            self.logger.warning(f'Building model failed: unphysical parameters {params}')
            return True

        self.p0, self.p1 = params
        return False


def speedFunc(x, p0, p1, p2=2):
    """ map ontime to speed """
    return p0 * (np.power(np.power(x, p2) + np.power(p1, p2), 1.0/p2) - p1)

def invSpeedFunc(x, p0, p1, p2=2):
    """ map speed to ontime """
    return np.power(np.power(x/p0+p1, p2) - np.power(p1, p2), 1.0/p2)
