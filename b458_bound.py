"""Sharp uniform displacement threshold for deterministic Euclidean localization errors."""
from math import pi, sin, cos, asin, sqrt, isfinite
import operator


def constants(n,spacing,error):
    if operator.index(n)<2 or not isfinite(spacing) or not isfinite(error) or spacing<=0 or error<0:
        raise ValueError('at least two points, positive spacing, nonnegative bounded error required')
    theta = pi/n
    s = sin(theta)
    critical = spacing/(4*cos(theta/2))
    if error>=critical:
        return critical,0.,None
    u = 2*(error/spacing)
    v = sqrt(1-(u*s)**2)
    # Compute sin(theta/2-delta) by factoring the difference of the squares.
    gap_sine = (2*(critical-error)/spacing)*s*(sin(theta/2)+u*s)/(sin(theta/2)*v+cos(theta/2)*u*s)
    c = asin(max(0.,min(1.,gap_sine)))/s
    return critical,c,v


def limit(n,spacing,error=0.):
    """Motion cap times duration must be strictly less than this value."""
    return constants(n,spacing,error)[1]*spacing


def cost_gap(n,spacing,error,travel):
    """Lower bound per changed identity. A nonpositive value is inconclusive."""
    _,c,v = constants(n,spacing,error)
    if c==0 or travel<0 or not isfinite(travel):
        raise ValueError('positive coefficient and finite nonnegative motion budget required')
    return v*v*(c*spacing-travel)*(c*spacing+travel)/c
