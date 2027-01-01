"""Round and bevel all edges of parts where corners are so near to each other that little or nothing is left between them"""
import random

import pytest

from badcad import cube
from .joints import joint
from .test_fillets import no_fins, shape


def steps(seed):
    """A block with two others added to it or cut off"""
    rand = random.Random(seed).uniform
    part = cube(rand(20, 30), rand(20, 30), rand(8, 14))
    for _ in range(2):
        other = cube(rand(8, 16), rand(8, 16), rand(8, 16)).move(rand(0, 14), rand(0, 14), rand(4, 9))
        part = part + other if rand(0, 1) < .6 else part - other
    return part, rand(.4, 1.5)

def rounds(part, r, how):
    new = getattr(part, how)(part.faces.sharp(), r, fn=32)
    assert shape(new) == shape(part)
    assert 0 < abs(new.volume() - part.volume()) < .1*part.volume()
    no_fins(new, r, .03)

@pytest.mark.parametrize('how', ['fillet', 'chamfer'])
@pytest.mark.parametrize('seed', [5037, 5087, 5135, 5166, 5233])
def test_steps(seed, how):
    rounds(*steps(seed), how)

@pytest.mark.parametrize('seed, how', [(5046, 'fillet'), (5111, 'fillet'), (5342, 'fillet'), (5025, 'chamfer'), (5264, 'chamfer'), (5302, 'chamfer')])
def test_edges_at_sharp_angles(seed, how):
    part, _, r = joint(seed)
    rounds(part, .7*r, how)
