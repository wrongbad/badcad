"""Explore a range of seeds with `python -m tests.joints 0 80`."""
import random
import sys

from badcad import cube, cylinder

from .fillet_helpers import ball_fits, volume


def joint(seed):
    """The part, the edges where its two solids meet, and a radius"""
    rand = random.Random(seed).uniform
    a = cube(rand(12, 20), rand(12, 20), rand(6, 12), center=True)
    if rand(0, 1) < .6:
        b = cube(rand(6, 12), rand(6, 12), rand(12, 20), center=True)
    else:
        b = cylinder(r=rand(3, 6), h=rand(12, 20), center=True, fn=48)
    b = b.rotate(rand(0, 360), rand(0, 360), rand(0, 360)).move(rand(-8, 8), rand(-8, 8), rand(-6, 6))
    return a + b, a.faces & b.faces, rand(.4, 1.6)

def misfit(seed):
    """How much of the new surface the ball does not fit on, from 0 to 1"""
    part, edges, r = joint(seed)
    new = part.fillet(edges, r, fn=64)
    more, less = volume(new - part), volume(part - new)
    assert less < 1e-3*more, f'it added {more} and removed {less}'
    return ball_fits(part, new, r)

if __name__ == '__main__':
    first, count = map(int, sys.argv[1:] or (0, 80))
    right = 0
    for seed in range(first, first + count):
        try:
            m = misfit(seed)
            right += m < .01
            print(seed, f'{m:.2%} misfit', flush=True)
        except Exception as e:
            print(seed, type(e).__name__, str(e).split('\n')[0], flush=True)
    print(f'{right} of {count} are right')
