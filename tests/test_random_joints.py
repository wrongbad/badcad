"""
Fillets where a block meets another block or a post at a random angle. They are right if the ball fits everywhere on the
new surface

Run with pytest, or as `python tests/test_random_joints.py 0 80` to see how many of the first 80 are right
"""
import os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from badcad import *
from test_fillets import ball_fits, todo, volume


RIGHT = 6, 18, 19, 21, 23, 39, 62, 84
WRONG = 1, 7, 10, 11, 27, 30, 35, 44, 45, 50, 54, 79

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

def case(seed):
    def test():
        m = misfit(seed)
        assert m < .01, f'the ball does not fit on {m:.1%} of the new surface'
    return todo('the ball does not fit everywhere yet')(test) if seed in WRONG else test

globals().update({f'test_joint_{seed}': case(seed) for seed in RIGHT + WRONG})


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
