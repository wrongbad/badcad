"""Check the fit of a fillet where two solids meet at a random angle.

Explore other seeds with `python -m tests.joints FIRST COUNT`.
"""
import pytest

from .joints import misfit


RIGHT = [1, 6, 7, 10, 11, 18, 19, 21, 23, 27, 35, 39, 44, 50, 54, 62, 79, 84]
WRONG = 30, 45

KNOWN_FAILURE = pytest.mark.xfail(strict=True, reason='the ball does not fit everywhere yet')


@pytest.mark.parametrize('seed', RIGHT + [pytest.param(seed, marks=KNOWN_FAILURE) for seed in WRONG])
def test_joint(seed):
    m = misfit(seed)
    assert m < .01, f'the ball does not fit on {m:.1%} of the new surface'
