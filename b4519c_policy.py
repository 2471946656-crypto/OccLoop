"""B45.19c decision rules. Only paid measurements, no true labels or camera tables."""
import numpy as np

from b4519_policy import turns
from b4519b_reader import angles, read

SCALE = .02
MIN = .008
MAX = .105
NEAR = .358*np.pi/1.864
STRATA = ('Disagree', 'Single', 'Conflict', 'Other')


def clean(x):
    return SCALE/(np.pi*(SCALE**2+x*x))


def moved(x):
    """Cauchy measurement error plus either sign of a uniform angular offset."""
    a, b = MIN, MAX
    area = (np.arctan((x-a)/SCALE)-np.arctan((x-b)/SCALE)
            + np.arctan((x+b)/SCALE)-np.arctan((x+a)/SCALE))
    return area/(2*np.pi*(b-a))


def clocks(speed, start, sixth):
    """Return D6/A6 choices (0 early, 1 late) before a seventh frame exists."""
    x = turns(speed, start, sixth)
    u = np.clip(abs(np.asarray(speed)), .8, 1.1)
    common = np.zeros(len(u))
    for p in (.80+.12*(u-.95), 1.60+.15*(u-.95)):
        common += clean(x-.358*p[:, None]).prod(1)
    phase = (clean(x-NEAR).prod(1)+clean(x+NEAR).prod(1))/2
    hazard = ((moved(x-NEAR)+moved(x+NEAR))*.5).prod(1)
    score = np.column_stack([phase, hazard, common])
    if not np.isfinite(score).all() or not (score > 0.).all():
        raise ArithmeticError('Invalid clock scores')
    return (score[:, :2] < score[:, 2:]).astype('i1'), score


def combine(ang, late, mask, decisions, stages):
    """Compare the inherited V and Rnet, a residual-only test D, and Mix."""
    fixed = stages[:, 1]
    both = fixed == late
    same_phase = stages[:, 0] == fixed
    near = np.where(fixed[:, None], ang[:, 2], ang[:, 0])
    conflict = (near*ang[:, 1] < 0.).all(1)
    strata = np.select([~same_phase, ~both, conflict], [0, 1, 2], default=3).astype('i1')
    reverse = (~both & (near.prod(1) > 0.) &
               (abs(abs(near)-NEAR) > SCALE).all(1))
    simple, learned = decisions[:, 0], decisions[:, -1]
    d = simple ^ (reverse & (mask == 3))
    mix = np.where(strata == 1, learned, simple)
    result = np.column_stack([d, mix]).astype('i1')
    if not ((mask[:, None] & (1 << result)) > 0).all():
        raise ArithmeticError('Physical set violated')
    return result, strata


def readers(speed, start, finish, eyes, late, mask, spec):
    """Standalone final decisions. Return V, Rnet, D, Mix in that order."""
    values, _, stages = read(speed, start, finish, eyes, late, mask, spec)
    a = angles(speed, start, finish, eyes, late)[0]
    added, strata = combine(a, late, mask, values, stages)
    return np.column_stack([values[:, [0, -1]], added]), strata
