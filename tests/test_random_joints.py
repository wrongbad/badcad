"""Check the fit of a fillet where two solids meet at a random angle.

Explore other seeds with `python -m tests.joints FIRST COUNT`.
"""
import pytest

from .joints import misfit


SEEDS = [1, 6, 7, 10, 11, 18, 19, 21, 23, 27, 30, 35, 39, 44, 45, 50, 54, 62, 79, 84]

@pytest.mark.parametrize('seed', SEEDS)
def test_joint(seed):
    m = misfit(seed)
    assert m < .01, f'the ball does not fit on {m:.1%} of the new surface'
