import warnings
import numpy as np
import pytest

from badcad import (
    Manifold, NameNotFound, Solid, circle, conic, cube, cylinder, fillets,
    get_circular_segments, names, polygon, sphere, square, sweep,
)

from badcad.fillets import FilletError
from .fillet_helpers import ball_fits, nearest, volume


def shape(solid):
    """pieces, and tunnels through them"""
    n = len(solid.manifold.decompose())
    return n, solid.manifold.genus() + n - 1

def fins(solid, r, wide=.01):
    """
    Where the surface folds straight back on itself, as at the rim of a fin or a crack that is thinner than paper. These
    have no volume, so nothing else notices them. Where a ball meets the strips there are folds too, but narrower than
    `wide` radii, and far too shallow to see
    """
    s = names.Surfaces(solid.manifold, solid.names)
    corners = s.verts[s.tris]
    sides = np.linalg.norm(corners - np.roll(corners, 1, 1), axis=2).max(1)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    broad = area > wide*r*sides
    start, _, _, left, right, ok = s.half_edges
    back = ok & broad[left] & broad[right] & ((s.normals[left]*s.normals[right]).sum(1) < -.9)
    return s.verts[start[back]]

def no_fins(solid, r, wide=.01):
    found = fins(solid, r, wide)
    assert not len(found), f'{len(found)//2} folds, as at {found[0].round(3)}'
    return solid

def rounded(part, query, r, change=None, within=.02, how='fillet', **choices):
    """The part with a fillet, that did not change in any other way"""
    new = getattr(part, how)(query, r, **{'fn': 64, **choices})
    assert shape(new) == shape(part), f'pieces and tunnels went from {shape(part)} to {shape(new)}'
    more, less = (new.manifold - part.manifold).volume(), (part.manifold - new.manifold).volume()
    assert min(more, less) < 1e-4*(r or 3)**3, f'it added {more} and also removed {less}'
    assert max(more, less) > 0, 'nothing changed'
    if change is not None:
        assert abs(more - less - change) < within*abs(change), f'changed by {more - less:.4f}, not {change:.4f}'
    return new

def flattened(part, query, r=None, change=None, within=1e-3, **choices):
    return rounded(part, query, r, change, within, 'chamfer', **choices)

CORNER = 1 - np.pi/4    # what is missing from a rounded square corner, for r = 1

def ring(R, r, out):
    """The volume of an inside fillet round a post with radius R (out=1), or of the rim that is cut off it (out=-1)"""
    x = (np.arange(4000) + .5)/4000*r
    return float(np.sum((r - np.sqrt(r*r - (r-x)**2))*2*np.pi*(R + out*x)))*r/4000

def layers(r, area, flat=False):
    """
    The volume of the r beside a flat face, where all edges round that face were done. `area` is that of a layer whose
    walls stand back by a given distance
    """
    x = (np.arange(4000) + .5)/4000*r
    back = x if flat else r - np.sqrt(r*r - x*x)
    return float(sum(area(b) for b in back))*r/4000

def plan(a, b, r, back, flat=False):
    """The area of an a x b rectangle with corners done by r, and then with all its walls moved out by `back`"""
    if flat and back > 0: return a*b - 2*r*r + (2*(a + b) - (8 - 4*2**.5)*r)*back + np.pi*back**2    # round its corners
    if flat: return (a + 2*back)*(b + 2*back) - 2*(r + (2 - 2**.5)*back)**2
    return (a + 2*back)*(b + 2*back) - (4 - np.pi)*(r + back)**2

def coarse(a, b, h, r, n):
    """The volume of a block of a x b x h with a foot and a rim and its uprights rounded by r, with n flats to each"""
    t = np.linspace(0, np.pi/2, n+1)
    back = np.interp((np.arange(4000) + .5)/4000*r, r*(1 - np.cos(t)), r*(1 - np.sin(t)))
    area = lambda x: (a + 2*x)*(b + 2*x) - (4 - 2*n*np.sin(np.pi/2/n))*(r + x)**2
    return float(sum(area(x) + area(-x) for x in back))*r/4000 + (h - 2*r)*area(0)

def outline(points, h):
    """A post with this outline"""
    return polygon(np.asarray(points).tolist()).extrude(h)

def bean(size=1, n=90):
    """A closed curve that bends both ways"""
    t = np.arange(n)*2*np.pi/n
    d = size*(8 + 1.5*np.cos(2*t) + np.sin(3*t))
    return np.c_[d*np.cos(t), d*np.sin(t)]

def teardrop(R=8, L=16, n=48):
    a = np.arccos(R/L)
    t = np.linspace(a, 2*np.pi - a, n)
    return np.vstack(([L, 0], np.c_[R*np.cos(t), R*np.sin(t)]))

def pipes(r1, r2, fn=64):
    """One pipe that ends inside another"""
    a = cylinder(r=r1, h=60, center=True, fn=fn)
    b = cylinder(r=r2, h=30, fn=fn).rotate(y=90)
    return a + b, a.faces.side & b.faces.side

def crumpled(edge, fn1, fn2, bend):
    """
    Two pipes that were bent as coarse triangles, so that neighbours are folded by up to 100 degrees against each other
    """
    def move(p):
        x, y, z = p.T
        return np.c_[x + 3*bend*np.sin(z/9), y*(1 + .02*bend*x) + .02*bend*x**2, z + .8*bend*np.sin(x/3)]
    a = cylinder(r=10, h=60, center=True, fn=fn1)
    b = cylinder(r=6, h=30, center=True, fn=fn2).rotate(y=90).move(15)
    return (a + b).refine_to_length(edge).warp_batch(move), a.faces.side & b.faces.side


# flat faces

def test_one_edge():
    box = cube(40, 30, 20)
    rounded(box, box.faces.top & box.faces.front, 3, -CORNER*9*40)

def test_all_edges_of_a_box():
    a, b, c, r = 40., 30., 20., 3.
    box = cube(a, b, c)
    x, y, z = a-2*r, b-2*r, c-2*r
    want = x*y*z + 2*r*(x*y + x*z + y*z) + np.pi*r*r*(x + y + z) + 4/3*np.pi*r**3
    rounded(box, box.faces.sharp(), r, want - a*b*c)

def test_two_and_three_edges_at_a_corner():
    box = cube(40, 30, 20).rotate(20, 30, 40)
    f = box.faces
    two = (f.top & f.front) | (f.top & f.left)
    a, b = rounded(box, two, 3), rounded(box, two | (f.front & f.left), 3)
    assert volume(b) < volume(a)

def test_inside_edges():
    floor, wall, side = cube(40, 30, 6), cube(40, 6, 30), cube(6, 30, 30)
    part = floor + wall + side
    seam = floor.faces.top & wall.faces.back
    rounded(part, seam, 3, CORNER*9*34)
    rounded(part, seam | (floor.faces.top & side.faces.right) | (wall.faces.back & side.faces.right), 3)

def test_inside_and_outside_edges_at_one_corner():
    plate, boss = cube(40, 30, 6), cube(16, 12, 14).move(12, 9, 0)
    part = plate + boss
    foot = plate.faces.top & boss.faces
    rounded(part, foot, 2)
    # the foot is filled and the uprights are cut, so this one both adds and removes
    new = part.fillet(foot | part.faces(boss.faces).sharp(), 2, fn=64)
    assert shape(new) == (1, 0) and new.bounding_box() == part.bounding_box()

def test_a_block_on_a_plate():
    """All round a block, in one go. Where an upright, the foot and the edge of the plate meet there is a patch"""
    plate, boss = cube(40, 30, 6), cube(16, 12, 14).move(12, 9, 0)
    part = plate + boss
    edges = plate.faces.top & boss.faces | part.faces(boss.faces).sharp()
    for how, flat, corner in (('fillet', False, -.0404), ('chamfer', True, .0569)):    # of each patch, for a size of 1
        for r in (1, 2, 2.5):
            for fn in (64, 128):
                new = no_fins(getattr(part, how)(edges, r, fn=fn), r)
                want = (layers(r, lambda b: plan(16, 12, r, b, flat), flat) + layers(r, lambda b: plan(16, 12, r, -b, flat), flat)
                    + (8 - 2*r)*plan(16, 12, r, 0, flat) - 16*12*8 + 4*corner*r**3)
                assert shape(new) == (1, 0)
                assert np.isclose(volume(new) - volume(part), want, rtol=.006), (how, r, fn, volume(new) - volume(part), want)

def test_all_edges_of_a_pocket():
    """The same from inside: the ball stays in place in the corners of the floor"""
    box, r = cube(40, 30, 20), 2
    part = box - cube(20, 16, 10).move(10, 7, 10)
    for how, flat in (('fillet', False), ('chamfer', True)):
        for fn in (64, 128):
            new = no_fins(getattr(part, how)(part.faces.sharp(), r, fn=fn), r, .02)
            outside = volume(getattr(box, how)(box.faces.sharp(), r, fn=fn))
            hole = (layers(r, lambda b: plan(20, 16, r, b, flat), flat) + layers(r, lambda b: plan(20, 16, r, -b, flat), flat)
                + (10 - 2*r)*plan(20, 16, r, 0, flat))
            assert shape(new) == (1, 0)
            assert np.isclose(outside - volume(new), hole, rtol=1e-3), (how, fn, outside - volume(new), hole)

def test_coarse_corners():
    """With few flats, or a low `sharp`, the bends of a fillet are as sharp as an edge. It has to follow them all the same"""
    plate, boss = cube(40, 30, 6), cube(16, 12, 14).move(12, 9, 0)
    block = plate + boss
    edges = plate.faces.top & boss.faces | block.faces(boss.faces).sharp()
    box = cube(40, 30, 20)
    pocket = box - cube(20, 16, 10).move(10, 7, 10)
    for r in (1, 2.5):
        for fn, sharp in ((6, 40), (8, 40), (8, 20), (12, 40), (16, 15)):
            n = max(2, fn//4)
            new = block.fillet(edges, r, fn=fn, sharp=sharp)
            assert shape(new) == (1, 0)
            assert abs(volume(new) - volume(plate) - coarse(16, 12, 8, r, n)) < .15*r**3, (r, fn, sharp)
            new = pocket.fillet(pocket.faces.sharp(), r, fn=fn, sharp=sharp)
            outside = volume(box.fillet(box.faces.sharp(), r, fn=fn, sharp=sharp))
            assert shape(new) == (1, 0)
            assert abs(outside - volume(new) - coarse(20, 16, 10, r, n)) < .15*r**3, (r, fn, sharp)

def test_all_edges_of_a_cross():
    """However it is turned. Rounding leaves some corners twice after the first half of the edges"""
    def cross(size, length):
        x = cube(length, size, size, center=True)
        return x + x.rotate(0, 0, 90) + x.rotate(0, 90, 0)
    for size, r, how in (8, 1.5, 'chamfer'), (6.3, 1, 'chamfer'), (8, .7, 'fillet'), (7, 2, 'fillet'):
        part = cross(size, 4.5*size)
        volumes = []
        for turn in (0, 0, 0), (45, 0, 0), (10, 20, 30):
            turned = part.rotate(*turn).move(turn[0]/3, .1, 0)
            new = no_fins(getattr(turned, how)(turned.faces.sharp(), r, fn=32), r, .03)
            assert shape(new) == (1, 0)
            volumes.append(new.volume())
        assert np.ptp(volumes) < .02*r**3, f'{size} {how} {volumes}'

def test_all_edges_of_a_star():
    """The top of a fillet in a wide corner is so slim that its edges look like folds"""
    points = [((12 if i % 2 else 7)*np.array([np.cos(a), np.sin(a)])).tolist() for i, a in enumerate(np.arange(10)*np.pi/5)]
    plate = cube(40, 40, 6, center=True)
    part = plate + polygon(points).extrude(10)
    volumes = []
    for fn in 16, 32, 64, 128:
        new = no_fins(part.fillet(part.faces.sharp(), 1.5, fn=fn), 1.5, .03)
        assert shape(new) == (1, 0)
        if fn > 16: volumes.append(new.volume())
    assert np.ptp(volumes) < 4, volumes

def test_the_ball_turns_round_a_sharp_corner():
    """At the foot of a box it leaves one wall, turns round the upright, and goes on along the next"""
    plate, boss = cube(60, 50, 6), cube(16, 12, 14).move(22, 19, 0)
    part, foot = plate + boss, plate.faces.top & boss.faces
    for r in (1, 2, 4):
        for fn, within in ((64, .008), (128, .002)):
            no_fins(rounded(part, foot, r, CORNER*r*r*56 + ring(0, r, 1), within, fn=fn), r)
    # the same for the rim of a pocket, and a chamfer turns as a cone
    box = cube(40, 30, 20)
    hole = cube(20, 16, 10).move(10, 7, 10)
    no_fins(rounded(box - hole, box.faces.top & hole.faces, 2, -CORNER*4*72 - ring(0, 2, 1), .008), 2)
    flattened(part, foot, 2, 2*56 + np.pi*8/3)

def test_the_ball_turns_round_uneven_corners():
    plate = cube(40, 40, 6, center=True).move(0, 0, -3)
    def leaning(k):
        q = [[x*(7 - i*k), y*(6 - i*k), 10*i] for x in (-1, 1) for y in (-1, 1) for i in (0, 1)]
        return Solid(Manifold.hull_points(np.array(q, float))).as_original()
    nubs = dict(
        leaning_in=leaning(4), leaning_out=leaning(-3),
        triangle=polygon([(-8, -5), (9, -4), (0, 9)]).extrude(10),
        knife=polygon([(-9, -1), (9, 0), (-9, 1)]).extrude(10),
        with_inside_corner=polygon([(-7, -7), (7, -7), (7, -1), (-1, -1), (-1, 7), (-7, 7)]).extrude(10),
        lower_than_the_ball=cube(14, 12, 1, center=True).move(0, 0, .5),
        half_round=(cylinder(r=7, h=10, fn=64) & cube(20, 20, 40, center=True).move(10, 0, 0)).as_original(),
        near_the_rim=cube(14, 12, 10, center=True).move(-12.2, 0, 5),
        skew=cube(12, 10, 16, center=True).rotate(12, 17, 30).move(0, 0, 3))
    for name, nub in nubs.items():
        part = plate + nub
        new = part.fillet(plate.faces.top & nub.faces, 2, fn=64)
        assert shape(new) == shape(part), name
        assert len(fins(new, 2)) <= len(fins(part, 2)), name      # the knife has a sharp one of its own
        assert ball_fits(part, new, 2) < 1e-3, (name, ball_fits(part, new, 2))
    # and on round faces
    for base in (cylinder(r=16, h=40, center=True, fn=96).rotate(x=90), sphere(r=16, fn=64)):
        nub = cube(12, 10, 30, center=True).move(0, 0, 15)
        no_fins(rounded(base + nub, base.faces & nub.faces, 2, fn=48), 2)
    # and along edges that are not straight
    x = np.linspace(-16, 16, 60)
    snake = sweep(circle(d=9), np.stack([x, 5*np.sin(x/7), 0*x], axis=1))
    new = no_fins(rounded(plate + snake, plate.faces.top & snake.faces, 2), 2)
    assert ball_fits(plate + snake, new, 2) < 1e-3

def test_all_edges_of_blocks_that_lie_flush():
    """An L of two blocks has two faces in one plane on each side. It gets the same fillets as an L of one piece"""
    outline = lambda *points: polygon(points).extrude(20).rotate(x=90).move(0, 20, 0)
    foot, wall = cube(40, 20, 8), cube(8, 20, 24)
    for two, one in (
            (foot + wall, outline((0, 0), (40, 0), (40, 8), (8, 8), (8, 24), (0, 24))),
            (foot + wall.move(16), outline((0, 0), (40, 0), (40, 8), (24, 8), (24, 24), (16, 24), (16, 8), (0, 8))),
            (foot + wall + wall.move(32), outline((0, 0), (40, 0), (40, 24), (32, 24), (32, 8), (8, 8), (8, 24), (0, 24)))):
        for how in ('fillet', 'chamfer'):
            a, b = (no_fins(getattr(x, how)(x.faces.sharp(), 2, fn=32), 2) for x in (two, one))
            assert shape(a) == shape(b) == (1, 0)
            assert (a.manifold - b.manifold).volume() + (b.manifold - a.manifold).volume() < .01

def test_a_star_with_uneven_corners():
    star = polygon([(0, 0), (20, -12), (14, 4), (22, 20), (4, 14), (-12, 22), (-4, 5)]).extrude(12)
    for how in ('fillet', 'chamfer'):
        new = no_fins(getattr(star, how)(star.faces.sharp(), 1, fn=64), 1, .03)    # wider, as its corners are more acute
        assert shape(new) == (1, 0) and volume(new) < volume(star)

def test_all_edges_of_an_l_plate():
    """An inside edge that ends in outside edges"""
    plate = polygon([[0, 0], [30, 0], [30, 12], [12, 12], [12, 25], [0, 25]]).extrude(10)
    for r, change in ((1, -54.31), (2, -209.98), (4, -781.8)):
        for part in (plate, plate.rotate(20, 30, 40)):
            new = no_fins(part.fillet(part.faces.sharp(), r, fn=64), r)
            assert shape(new) == (1, 0)
            assert np.isclose(volume(new) - volume(part), change, rtol=1e-3), (r, volume(new) - volume(part))

def test_all_edges_of_uneven_pyramids():
    rng = np.random.default_rng(1)
    for i in range(8):
        n = 3 + i % 4
        a = (np.arange(n) + rng.uniform(-.2, .2, n))*2*np.pi/n
        base = np.c_[25*np.cos(a), 25*np.sin(a), 0*a]
        top = rng.uniform(-4, 4, 3) + [0, 0, 20]
        part = Solid(Manifold.hull_points(np.vstack((top, base)))).as_original()
        rounded(part, part.faces.sharp(), 1.5)

def test_all_edges_of_leaning_pyramids():
    """With all edges round, no point is further than r from the pyramid that is smaller by r on all sides, or closer"""
    for seed, n, r in ((21, 4, 1.5), (186, 4, 1.5), (60, 3, 1.3), (172, 5, 1.5), (134, 7, 1.5)):
        rng = np.random.default_rng(1000 + seed)
        a = (np.arange(n) + rng.uniform(-.4, .4, n))*2*np.pi/n
        top = rng.uniform(-1, 1, 3)*(14, 14, 4) + [0, 0, rng.uniform(8, 30)]
        part = Solid(Manifold.hull_points(np.vstack((top, np.c_[25*np.cos(a), 25*np.sin(a), 0*a])))).as_original()
        s, inner = names.Surfaces(part.manifold, part.names), part.manifold
        for normal, tri in zip(s.normals, s.tris):
            inner = inner.trim_by_plane((-normal).tolist(), r - normal @ s.verts[tri[0]])
        if r < 1.5:     # one of its sides is too narrow
            with pytest.raises(FilletError, match='largest radius that fits there is about 1.32'): part.fillet(part.faces.sharp(2), 1.5, sharp=2)
        new = rounded(part, part.faces.sharp(2), r, sharp=2)
        # thin films and slits show in the area
        area, want = new.manifold.surface_area(), inner.minkowski_sum(sphere(r=r).manifold).surface_area()
        assert abs(area - want) < 2e-3*want, (seed, area, want)
        inner, new = (names.Surfaces(m, part.names) for m in (inner, new.manifold))
        away = [nearest(inner.verts[inner.tris], x)[0].min() for x in new.verts[new.tris].mean(1)]
        assert .97*r < min(away) and max(away) < 1.04*r, (seed, min(away)/r, max(away)/r)

def test_all_edges_inside_a_cavity():
    box = cube(50, 50, 50)
    part = box - cube(30, 24, 20).move(10, 10, 10)
    inner = part.faces.sharp().near(20, 10, 10)
    rounded(part, inner, 3)

def test_edges_one_after_the_other():
    box = cube(40, 30, 20)
    f = box.faces
    one = rounded(box, f.top & f.front, 3)
    two = rounded(one, f.top & f.left, 6)
    assert two.faces.fillet.names == ['fillet.side']
    # the order does not matter, even where the first fillet meets the box at less than a degree
    for fn in (16, 32, 64, 256):
        after = rounded(rounded(box, f.top & f.front, 3, fn=fn), f.top & f.left, 3, fn=fn)
        both = rounded(box, f.top & f.front | f.top & f.left, 3, fn=fn)
        assert np.isclose(volume(after), volume(both), rtol=1e-6), (fn, volume(after), volume(both))


# round faces

def test_foot_and_rim_of_a_post():
    for r in (.5, 2, 5):
        plate, post = cube(60, 60, 6, center=True), cylinder(r=8, h=20, fn=64)
        rounded(plate + post, plate.faces.top & post.faces.side, r, ring(8, r, 1), .03)
        rounded(plate + post, post.faces.top & post.faces.side, r, -ring(8, r, -1), .03)

def test_mouth_of_a_hole():
    plate, hole = cube(60, 60, 12, center=True), cylinder(r=8, h=60, fn=64, center=True)
    rounded(plate - hole, plate.faces.top & hole.faces.side, 3, -ring(8, 3, 1), .03)

def dome(r, R=5, n=64):
    """What a rim fillet takes off a post with n flats, also if r is larger than the post"""
    a = R*np.cos(np.pi/n)
    d = (np.arange(4000) + .5)/4000*r
    w = np.maximum(0, a - r + np.sqrt(r*r - (r - d)**2))
    return n*np.tan(np.pi/n)*float((a*a - w*w).sum())*r/4000

def test_a_radius_as_large_as_the_post():
    """The ball stays in place or goes backwards, which once cut off most of the post"""
    post = cylinder(d=10, h=20)
    block, pocket = cube(40, 40, 20), cylinder(d=10, h=30).move(20, 20, 5)
    top, bottom = post.faces.top & post.faces.side, pocket.faces.bottom & pocket.faces.side
    for r in (4.9, 4.99):
        rounded(post, top, r, -dome(r), .002, fn=128)
        rounded(block - pocket, bottom, r, dome(r), .002, fn=128)
    for r in (5, 5.5, 6):   # its flat sides are a bit nearer than 5
        for part, edge in (post, top), (block - pocket, bottom):
            with pytest.raises(FilletError, match='largest radius that fits there is about 4.99'): part.fillet(edge, r, fn=128)

def test_an_oversized_radius_is_an_error():
    """It once took the top off, and left the box lower"""
    box = cube(60, 40, 25)
    with pytest.raises(FilletError, match='cube.top.*largest radius that fits there is about 19.9'): box.fillet(box.faces.top, 50)
    with pytest.raises(FilletError, match='nothing is left'): box.chamfer(box.faces.top, 50)
    for r in (5, 19.9, 20): assert np.isclose(box.fillet(box.faces.top, r).bounding_box()[5], 25)

@pytest.mark.parametrize('wide, turn, lean, fits, most', [(14, 0, 0, 2, 2.49), (13, 30, 25, 1, 1.55)])
def test_a_wall_thinner_than_the_ball(wide, turn, lean, fits, most):
    """It slipped over to the edge on the other side of the wall and came home along that one, which cut the rod in two"""
    rod = cylinder(d=24, h=44, center=True).rotate(x=90)
    hole = cube(wide, wide, 60, center=True).rotate(z=turn).rotate(y=lean)
    part, mouths = rod - hole, rod.faces.side & hole.faces
    new = part.fillet(mouths, fits)
    assert len(new.manifold.decompose()) == 1
    with pytest.raises(FilletError, match=f'too thin for a ball.*largest radius that fits there is about {most}'): part.fillet(mouths, 2.5)

@pytest.mark.parametrize('wide, turn, lean, r', [(13, 30, 25, 1.1), (13, 30, 25, 1.5), (14, 45, 0, 1), (14, 45, 30, 1)])
def test_no_loose_slivers(wide, turn, lean, r):
    """Where the ball only just cuts through the wall, it left pieces without a volume along that line"""
    rod = cylinder(d=24, h=44, center=True).rotate(x=90)
    hole = cube(wide, wide, 60, center=True).rotate(z=turn).rotate(y=lean)
    part = rod - hole
    new = part.fillet(rod.faces.side & hole.faces, r)
    assert len(new.manifold.decompose()) == 1 and new.manifold.genus() == part.manifold.genus() == 1
    assert 0 < part.volume() - new.volume() < .05*part.volume()
    again = new.fillet(new.faces.top & new.faces.side, 1)     # the faces still go by their names
    assert again.volume() < new.volume()

@pytest.mark.parametrize('turns, at', [((13, 18, 41), (-14, -13, 11)), ((2, 28, 41), (-13.7, -6.3, 10)), ((-3, -11, -33), (-9.1, -13.9, 8))])
def test_a_crack_narrower_than_the_ball(turns, at):
    """A corner of the box hangs over the drum, so the ball rests on the edge of the box instead of its face"""
    drum = cylinder(d=24, h=24, center=True).rotate(x=90)
    box = cube(26, 20, 16, center=True).rotate(*turns).move(*at)
    part = drum + box
    for r in (1.5, 2.5, 4):
        new = rounded(part, drum.faces & box.faces, r, fn=0)
        no_fins(new, r, .03)
        assert ball_fits(part, new, r) < 1e-3

def test_fillets_that_just_touch():
    for box in cube(40, 30, 20), cube(30, 20, 20):
        for fn in (16, 32, 64): rounded(box, box.faces.sharp(), 10, fn=fn)

def test_cube_to_ball():
    box = cube(20, 20, 20)
    ball = rounded(box, box.faces.sharp(), 10, fn=64)
    points = names.Surfaces(ball.manifold, ball.names).verts
    np.testing.assert_allclose(np.linalg.norm(points-10, axis=1), 10, atol=1e-8)


@pytest.mark.parametrize('lengths', [(20, 30, 40), (20, 20, 40)])
def test_collapsed_sweeps(lengths):
    box = cube(*lengths, center=True).rotate(10, 20, 30)
    new = rounded(box, box.faces.sharp(), 10, fn=64)
    x, y, z = np.subtract(lengths, 20)
    want = 20*(x*y+y*z+z*x) + 100*np.pi*(x+y+z) + 4000*np.pi/3
    assert np.isclose(volume(new), want, rtol=.005)


@pytest.mark.parametrize('delta', [-.5, .5, 2])
def test_sweep_roundoff(delta):
    box = cube(20 + delta*1e-5, 20, 20, center=True)
    new = box.fillet(box.faces.sharp(), 10, fn=32)
    points = names.Surfaces(new.manifold, new.names).verts
    span = np.ptp(points[:, 0])
    assert abs(span - 20 - delta*1e-5) < 1e-8     # the sides stay where they are

def test_pipes():
    for r1, r2, r, change in ((10, 10, 2, 21.52), (10, 10, 5, 132.1), (10, 6, 2, 17.3), (10, 6, 5, 105.6), (10, 9.9, 5, 132.2), (10, 9.5, 2, 21.06)):
        part, joint = pipes(r1, r2)
        no_fins(rounded(part, joint, r, change), r)

def test_equal_pipes_are_smooth():
    """The fillet runs out to nothing on both sides, and never dips below the pipes"""
    for fn, change in (32, 135.8), (64, 132.5), (128, 131.6):      # the ball rolls on the flat sides of the pipes
        part, joint = pipes(10, 10, fn)
        new = rounded(part, joint, 5, change, .005, fn=fn)
        x, y, z = new.faces.fillet.triangles.mean(1).T
        lowest = np.minimum(10 - np.hypot(x, y), 10 - np.hypot(y, z))
        assert lowest.max() < 10*(1 - np.cos(np.pi/fn)) + 1e-6

def test_round_on_round():
    ball = sphere(r=9, fn=48)
    other = sphere(r=7, fn=40).rotate(10, 20, 30).move(11, 1, .5)
    no_fins(rounded(ball + other, ball.faces & other.faces, 2), 2)
    pipe = cylinder(r=10, h=60, center=True, fn=64)
    ball = sphere(r=7, fn=48).rotate(12, 7, 0).move(10.5, 0, .7)
    no_fins(rounded(pipe + ball, pipe.faces.side & ball.faces, 2), 2)
    cone = conic(h=30, r1=8, r2=4, fn=50).rotate(y=90)
    rounded(pipe + cone, pipe.faces.side & cone.faces.side, 2)

def test_free_outlines():
    plate = cube(60, 60, 8, center=True).move(z=-4)
    post = outline(bean(), 20)
    foot, rim = plate.faces.top & post.faces.side, post.faces.top & post.faces.side
    rounded(plate + post, foot, 2)
    rounded(plate + post, rim, 1.5)
    hole = outline(bean(.8), 40).move(z=-20)
    rounded(plate - hole, plate.faces.top & hole.faces.side, 2)
    lean = post.warp_batch(lambda p: p + np.c_[.3*p[:, 2], 0*p[:, 2], 0*p[:, 2]])
    rounded(plate + lean, plate.faces.top & lean.faces.side, 1.5)

def test_an_edge_that_comes_back_to_one_corner():
    """What cuts the end to shape must not cut the rest of it"""
    points = teardrop()
    length = np.linalg.norm(points - np.roll(points, 1, 0), axis=1).sum()
    plate, post = cube(70, 70, 5, center=True).move(z=-2.5), outline(points, 20)
    foot = rounded(plate + post, plate.faces.top & post.faces.side, 2, length*4*CORNER, .1)
    part = plate - post.move(z=-10)
    mouth = rounded(part, plate.faces.top & post.faces.side, 2, -length*4*CORNER, .1)
    assert np.isclose(volume(foot) - volume(plate + post), volume(part) - volume(mouth), rtol=1e-3)


# chamfers

def test_chamfer_of_a_box():
    box = cube(40, 30, 20)
    f = box.faces
    one = flattened(box, f.top & f.front, 3, -4.5*40)
    assert one.faces.chamfer.names == ['chamfer.side']
    # each of the 8 corners keeps a sixth of a 3 mm cube, behind a flat triangle
    for part in (box, box.rotate(20, 30, 40)):
        new = flattened(part, f.sharp(), 3, -4.5*4*(34 + 24 + 14) - 8*27*5/6, 1e-3)
        area = 2*(34*24 + 34*14 + 24*14) + 3*2**.5*4*(34 + 24 + 14) + 8*18*3**.5/4
        assert abs(new.manifold.surface_area() - area) < .05    # no film is left on the faces

def test_chamfer_measures_along_the_faces():
    """From the edge, whatever its angle is"""
    for angle in (30, 60, 90, 120, 135):
        t = np.radians(angle)
        wedge = outline([[0, 0], [40, 0], [40*np.cos(t), 40*np.sin(t)]], 10)
        edge = wedge.faces.side.sharp().near(0, 0, 5)
        flattened(wedge, edge, 3, -3**2*np.sin(t)/2*10)
        assert abs(volume(wedge.chamfer(edge @ 3)) - volume(wedge.chamfer(edge, 3))) < 1e-9

def test_chamfer_of_round_faces():
    plate, post = cube(60, 60, 6, center=True), cylinder(r=8, h=20, fn=64)
    flattened(plate + post, plate.faces.top & post.faces.side, 2, 2*np.pi*(8 + 2/3)*2, 2e-3)
    flattened(plate + post, post.faces.top & post.faces.side, 2, -2*np.pi*(8 - 2/3)*2, 2e-3)
    # equal pipes, where the edge fades into a smooth face at both sides
    sin = np.sin((np.arange(1000) + .5)*np.pi/500)
    length_by_bend = 20*np.pi*np.mean(np.sqrt(1 - sin**4)*np.sqrt(1 + sin**2))
    for d, within in (2, .05), (5, .15): no_fins(flattened(*pipes(10, 10), d, d*d/2*length_by_bend, within), d)
    flattened(*pipes(10, 6), 2)
    flattened(*pipes(10, 9.5), 2)
    for points in (bean(), teardrop()):
        post = outline(points, 20)
        flattened(plate + post, plate.faces.top & post.faces.side, 2)

def test_chamfer_of_uneven_corners():
    plate = polygon([[0, 0], [30, 0], [30, 12], [12, 12], [12, 25], [0, 25]]).extrude(10)
    new = no_fins(plate.chamfer(plate.faces.sharp(), 2), 2)
    assert shape(new) == (1, 0) and volume(new) < volume(plate)
    rng = np.random.default_rng(1)
    for n in (3, 4, 5, 6):
        a = (np.arange(n) + rng.uniform(-.2, .2, n))*2*np.pi/n
        base = np.c_[25*np.cos(a), 25*np.sin(a), 0*a]
        part = Solid(Manifold.hull_points(np.vstack(([1, 2, 20], base)))).as_original()
        flattened(part, part.faces.sharp(), 1.5)
    flattened(*crumpled(2.5, 48, 40, .5), 2)


def test_chamfers_leave_no_points_or_dents():
    """A part that bulges out everywhere still does with all its edges cut off, however uneven its corners are"""
    stone = [(20, 2, 0), (4, 20, 0), (-18, 9, 0), (-14, -16, 0), (11, -17, 0), (13, 3, 15), (-3, 11, 18), (-8, -8, 13)]
    shapes = [stone]
    for seed in range(4):
        rng = np.random.default_rng(seed)
        a = (np.arange(3 + seed) + rng.uniform(-.2, .2, 3 + seed))*2*np.pi/(3 + seed)
        shapes.append([(*(rng.uniform(-6, 6, 2)), 20), *np.c_[25*np.cos(a), 25*np.sin(a), 0*a].tolist()])
    for points in shapes:
        part = Solid(Manifold.hull_points(np.array(points, float))).as_original()
        for turn in (0, 0, 0), (20, 30, 40):
            turned = part.rotate(*turn)
            new = no_fins(flattened(turned, turned.faces.sharp(5), 1.5, sharp=5), 1.5)
            assert (new.manifold.hull() - new.manifold).volume() < 1e-6

def test_chamfer_reaches_no_further_into_sharp_corners():
    """Round a wedge, as a foot or as a hole, the flat is as wide at the corners as along the walls, however sharp they are"""
    plate, round_ = cube(80, 80, 8, center=True), cylinder(r=20, h=60, center=True).rotate(x=90)
    for angle in (10, 30, 60, 90, 120):
        t = np.radians(angle)
        points = np.array([[0, 0], [25, 0], [25*np.cos(t), 25*np.sin(t)]])
        around = np.linalg.norm(points - np.roll(points, 1, 0), axis=1).sum()
        wedge = polygon(points).extrude(40, center=True)
        rim, want = plate.faces.top & wedge.faces.side, 2*around + np.pi*8/3
        new = flattened(plate - wedge, rim, 2, -want)
        tip = np.array([np.cos(t/2), np.sin(t/2)])
        assert new.contains((*(-2.02*tip), 3.99)) and not new.contains((*(-1.96*tip), 3.99)) and new.contains((*(-1.1*tip), 2.99))
        flattened(plate + wedge, rim, 2, want)
    # also where the walls lean, and on a round face, without any crumbs left at the corners
    for angle in (30, 60, 90):
        t = np.radians(angle)
        wedge = polygon([[0, 0], [20, 0], [20*np.cos(t), 20*np.sin(t)]]).rotate(-angle/2).move(-8)
        post, nail = wedge.extrude(40, center=True).rotate(x=15), wedge.extrude(40)
        for base, tool, top in (plate, post, plate.faces.top), (round_, nail, round_.faces.side):
            for part in (base - tool, base + tool):
                no_fins(flattened(part, top & tool.faces.side, 1.5), 1.5)


def test_mitered_chamfers():
    """The flats meet, unless that is further out than a limit"""
    ell = polygon([(0, 0), (40, 0), (40, 12), (14, 12), (14, 30), (0, 30)]).extrude(10)
    flattened(ell, ell.faces.top @ 3 & ell.faces.side @ 1.5, None, -(140*1.5*3/2 - (5-1)*1.5*3**2/3), 1e-6, join_type='miter')
    plate, block = cube(60, 60, 6, center=True), square(20, 16, center=True).extrude(14)
    flattened(plate + block, plate.faces.top @ 5 & block.faces.side @ 2, None, 72*5 + 4*2*5**2/3, 1e-5, join_type='miter')
    for angle, limit, crisp in (20, None, True), (40, None, True), (40, 2, False), (59, 2, False), (61, 2, True), (40, 3, True), (90, 1.4, False), (90, 1.5, True):
        t = np.radians(angle/2)
        wedge = polygon([[0, 0], [25, -25*np.tan(t)], [25, 25*np.tan(t)]]).extrude(40, center=True)
        new = (plate - wedge).chamfer(plate.faces.top & wedge.faces.side, 2, join_type='miter', miter_limit=limit)
        assert new.contains((-2.05, 0, 2.99)) == (not crisp)
    with pytest.raises(ValueError, match='join_type'): ell.chamfer(ell.faces.top, 1, join_type='square')
    with pytest.raises(ValueError, match='miter_limit'): ell.chamfer(ell.faces.top, 1, join_type='miter', miter_limit=.5)


# chamfers with two sizes. Some of these are by Johnathon Selstad, from #24

def test_two_sizes_on_one_edge():
    box = cube(40, 30, 20)
    f = box.faces
    for query in (f.top @ 5 & f.front @ 2, f.front @ 2 & f.top @ 5, (f.top & f.front) @ 2 & f.top @ 5):
        new = flattened(box, query, None, -40*5*2/2, 1e-6)
        assert not new.contains((20, 3, 19.5)) and new.contains((20, .5, 17))
    assert flattened(box, f.top @ 2 & f.front @ 5, None, -200, 1e-6).contains((20, 3, 19.5))
    # 90 degrees is not special
    wedge = cube(30, 30, 20).trim_by_plane(x=-1, y=-1, offset=-30/2**.5)
    flattened(wedge, wedge.faces.front @ 6 & wedge.faces.cut @ 4, None, -20*6*4/2*np.sin(np.pi/4), 1e-6)

def test_two_sizes_on_round_faces():
    plate, post = cube(60, 60, 6, center=True), cylinder(r=10, h=20, fn=256)
    for out, up in ((5, 2), (2, 5)):
        foot = plate.faces.top @ out & post.faces.side @ up
        flattened(plate + post, foot, None, np.pi*out*up*(10 + out/3))
        flattened(post, post.faces.top @ out & post.faces.side @ up, None, -np.pi*out*up*(10 - out/3))
        flattened(plate - post.move(z=-10), foot, None, -np.pi*out*up*(10 + out/3))
    part, joint = pipes(10, 6)
    for a, b in ((3, 1.5), (1.5, 3)): no_fins(flattened(part, joint @ a & joint._a @ b), 1.5)

def test_chamfers_of_round_faces_are_clean():
    """No folds, and not many more triangles than it takes: a rim bends only where it goes over a crease"""
    plate, turned = cube(60, 60, 8, center=True), cylinder(r=10, h=40, center=True, fn=64).rotate(x=15)
    straight, ball = cylinder(r=10, h=40, fn=256), sphere(r=14, fn=96)
    for part, query, most in (
            (plate + turned, plate.faces.top & turned.faces.side, 500), (plate - turned, plate.faces.top & turned.faces.side, 500),
            (plate + straight, plate.faces.top & straight.faces.side, 600), (plate + ball, plate.faces.top & ball.faces, 900),
            (*pipes(10, 6), 1000), (*pipes(10, 9.5), 1500), (*pipes(10, 10), 450)):
        new = no_fins(flattened(part, query, 2), 2)
        assert new.num_tri() - part.num_tri() < most

def test_two_sizes_at_corners():
    box = cube(40, 30, 20)
    f = box.faces
    three = f.top @ 4 | f.front @ 1.5
    new = flattened(box, (f.top & f.front | f.top & f.right | f.front & f.right) & (f.right @ 1.5 | three))
    assert not new.contains((20, 1, 19.9)) and new.contains((20, .1, 18.4))
    ell = polygon([(0, 0), (40, 0), (40, 12), (14, 12), (14, 30), (0, 30)]).extrude(10)
    flattened(ell, ell.faces.top @ 3 & ell.faces.side @ 1.5, None, -(140*1.5*3/2 - (5 - np.pi/4)*1.5*3**2/3), 1e-4)
    block, plate = square(20, 16, center=True).extrude(14), cube(60, 60, 6, center=True)
    foot = plate.faces.top @ 5 & block.faces.side @ 2
    flattened(plate + block, foot, None, 72*5 + np.pi*2*5**2/3, 1e-3)

def test_sizes_where_outside_and_inside_edges_meet():
    """The short edges round the corners of the block have the same sizes as the long ones, each on the right side"""
    block, plate = square(20, 16, center=True).extrude(14), cube(60, 60, 6, center=True)
    walls = block.faces.side
    new = (plate + block).chamfer(walls.sharp() @ 2 | plate.faces.top @ 4 & walls @ 1)
    assert shape(new) == (1, 0)
    x, z, d = 9*np.array([1, 0]) + [0, 7], 3, np.array([1, 1])/2**.5     # the middle of a corner, on the floor
    at = lambda out, up: (*(x + out*d), z + up)
    assert new.contains(at(.1, .9)) and not new.contains(at(.1, 1.1))
    assert new.contains(at(3.9, .01)) and not new.contains(at(5, .01)) and not new.contains(at(2, .6))

def test_sizes_on_the_edges_of_a_box():
    """Every edge gets the sizes that the query says, on the right sides"""
    box = cube(40, 30, 20)
    f = box.faces
    caps, walls, front = f.top | f.bottom, f.left | f.right | f.front | f.back, f.top & f.front
    def cuts(new):
        """How far back from the edge at the front of the top, on the top and on the front, and at the front and left"""
        go = lambda *p: next(x for x in np.arange(.05, 9, .1) if new.contains(p[0](x)))
        found = go(lambda x: (20, x, 19.999)), go(lambda x: (20, .001, 20 - x)), go(lambda x: (x, .001, 10)), go(lambda x: (.001, x, 10))
        return tuple(int(round(x - .05)) for x in found)
    for query, r, want in (
        (f.sharp(), 2, (2, 2, 2, 2)),
        (f.sharp() @ 5 | (caps & walls) @ 2, None, (2, 2, 5, 5)),
        (f.sharp() @ 5 & (caps & walls) @ 2, None, (2, 2, 0, 0)),
        (f.sharp() @ 5 | caps & walls @ 2, None, (5, 2, 5, 5)),
        (caps @ 5 & walls @ 2, None, (5, 2, 0, 0)),
        (caps @ 5 | walls @ 2, None, (5, 2, 2, 2)),
        (f.sharp() | caps @ 5, 3, (5, 3, 3, 3)),
        (f.sharp() @ 3 | caps @ 5 | (f.left | f.right) @ 3 | (f.front | f.back) @ 2, None, (5, 2, 2, 3)),
        (f.top, 3, (3, 3, 0, 0)), (f.top @ 3, None, (3, 3, 0, 0)), (f.top @ 3, 1, (3, 1, 0, 0)),
        (front & f.top @ 4, 1, (4, 1, 0, 0)), (front & f.top @ 4, None, (4, 4, 0, 0)),
    ):
        assert cuts(flattened(box, query, r)) == want, query
    # an edge that is found from both faces is only one
    assert len(box.edges(f.top)) == len(box.edges(f.top @ 3)) == 1 and len(box.edges(f.sharp() & caps)) == 2


# choices

def test_sharp_bends_or_round_faces():
    """Eight flats are an octagon if you say so, or a round post"""
    plate, post = cube(60, 60, 6, center=True), cylinder(r=10, h=20, fn=8)
    foot = plate.faces.top & post.faces.side
    for sharp in (30, 50): rounded(plate + post, foot, 2, sharp=sharp)
    box = cube(20, 20, 20)
    with pytest.raises(NameNotFound):
        box.fillet(box.faces.sharp(100), 2)

def test_fn():
    box = cube(20, 20, 20)
    edge = box.faces.top & box.faces.front
    assert box.fillet(edge, 4, fn=8).num_tri() < box.fillet(edge, 4, fn=32).num_tri() < box.fillet(edge, 4, fn=128).num_tri()
    default = box.fillet(edge, 4)
    assert default.num_tri() == box.fillet(edge, 4, fn=get_circular_segments(4)).num_tri()
    for fn in (4, 6, 9, 12, 20, 50): rounded(*pipes(10, 6), 3, fn=fn)

def test_the_same_at_any_size():
    """There are no lengths inside, so a part that is a thousand times smaller has the same fillet"""
    for size in (.01, 1, 100):
        a = cylinder(r=10*size, h=60*size, center=True, fn=48)
        b = cylinder(r=6*size, h=60*size, center=True, fn=48).rotate(y=90)
        new = rounded(a + b, a.faces.side & b.faces.side, 2*size)
        added = (volume(new) - volume(a + b))/size**3
        if size == .01: first = added
        assert np.isclose(added, first, rtol=1e-3), (size, added, first)

def test_margins_do_not_matter(monkeypatch):
    """The numbers at the top of fillets.py are only for rounding errors. The shape must not depend on them"""
    def all_of_them():
        part, joint = pipes(10, 6)
        yield volume(rounded(part, joint, 2)) - volume(part)
        box = cube(40, 30, 20)
        yield volume(rounded(box, box.faces.sharp(), 3)) - volume(box)
        plate, post = cube(60, 60, 8, center=True).move(z=-4), outline(teardrop(), 20)
        part = plate + post
        yield volume(rounded(part, plate.faces.top & post.faces.side, 2)) - volume(part)
    want = list(all_of_them())
    for name in ('EPS', 'ON', 'SAME', 'EXACT'):
        old = getattr(fillets, name)
        for times in (.5, 2):
            with monkeypatch.context() as patch:
                patch.setattr(fillets, name, old*times)
                got = list(all_of_them())
            assert np.allclose(got, want, rtol=1e-3), (name, times, np.subtract(got, want))


# long edges

def test_long_edges_need_few_triangles():
    """Only where something is near the edge. The shape is the same as from a mesh that is fine all along"""
    for length in (100, 1000):
        long = cube(length, 60, 30)
        assert long.fillet(long.faces.top & long.faces.front, 1, fn=64).num_tri() < 120
    board = cube(300, 60, 30)
    edge = board.faces.top & board.faces.front
    def drill(y, z=0): return cylinder(d=1.5, h=100, center=True, fn=24).move(150.3, y, z)
    wall = cylinder(r=30, h=60, fn=64).move(120, 33, 0)
    plate = square(194, 94, center=True).offset(3, 'round').extrude(12)
    for part, query, most in (
            (board - drill(1), edge, 160), (board - drill(3.9), edge, 110), (board - drill(6.5), edge, 110), (board - drill(9), edge, 110),
            (board - drill(0).rotate(x=90).move(0, 0, 26), edge, 110),
            (board - cube(3, 90, 4).move(77.7, -5, 28), edge, 220),
            (board + wall, edge, 220),
            (plate, plate.faces.top & plate.faces.side, 550)):
        for how in ('fillet', 'chamfer'):
            new, same = (getattr(x, how)(query, 3, fn=64) for x in (part, Solid(part.manifold.refine_to_length(25), part.names)))
            assert new.num_tri() - part.num_tri() < (most if how == 'fillet' else most/4), (how, new.num_tri() - part.num_tri())
            assert (new.manifold - same.manifold).volume() + (same.manifold - new.manifold).volume() < .005, how     # of some 580
            assert shape(new) == shape(same)

def test_rolling_rims():
    """The ball runs off the top of a box onto its rim and back onto a face."""
    from .joints import joint
    part, seam, r = joint(10)
    for scale in (.1, 10):
        moved = part.scale(scale, scale, scale).move(2, 3, 4)
        new = no_fins(rounded(moved, seam, scale*r), scale*r)
        for faces in (seam._a, seam._b):
            rim, = new.edges(faces & new.faces.fillet)
            assert rim.closed
        with pytest.raises(NameNotFound, match='do not touch'): new.edges(seam)


def test_names():
    plate, post = cube(40, 40, 6, center=True).named('plate'), cylinder(r=8, h=20, fn=48).named('post')
    part = rounded(plate + post, plate.faces.top & post.faces.side, 2)
    assert part.faces.names == sorted(['fillet.side', 'post.cylinder.side', 'post.cylinder.top',
        *('plate.cube.' + n for n in ('back', 'bottom', 'front', 'left', 'right', 'top'))])
    assert len(part.edges(plate.faces.top & part.faces.fillet)) == 1
    rounded(part, post.faces.top & post.faces.side, 2)
    # the part can be moved, and the queries still find their faces
    rounded((plate + post).rotate(10, 20, 30), plate.faces.top & post.faces.side, 2)


# what cannot be done

def test_errors():
    box = cube(20, 20, 20)
    with pytest.raises(TypeError, match='fillet needs a query for edges'):
        box.fillet('top', 2)
    with pytest.raises(ValueError, match='over 0'):
        box.fillet(box.faces.top & box.faces.front, 0)
    with pytest.raises(ValueError, match='over 0'):
        box.fillet(box.faces.top & box.faces.front, -1)
    with pytest.raises(NameNotFound):
        box.fillet(box.faces.top & box.faces.bottom, 1)
    with pytest.raises(ValueError, match='without a size'):
        box.fillet(box.faces.top)
    with pytest.raises(ValueError, match='without a size'):
        box.chamfer(box.faces.sharp() | box.faces.top @ 2)
    with pytest.raises(TypeError, match='one number'):
        box.chamfer(box.faces.top & box.faces.front, (2, 3))

def test_what_is_not_implemented():
    box = cube(20, 20, 20)
    f = box.faces
    with pytest.raises(NotImplementedError, match='elliptic'):
        box.fillet(f.top @ 3 & f.front @ 2)
    with pytest.raises(NotImplementedError, match='one radius at a time'):
        box.fillet((f.top & f.front) @ 3 | (f.bottom & f.back) @ 2)
    a, b = cube(20, 20, 10), cube(20, 20, 10).move(20)
    with pytest.raises(NotImplementedError, match='smooth run'):
        (a + b).chamfer((a.faces.top & a.faces.front) @ 1 | (b.faces.top & b.faces.front) @ 2)
    a, b = cube(40, 12, 10), cube(14, 30, 10)
    notch = lambda x, y: (a + b).chamfer((a.faces.top & a.faces.back) @ x | (b.faces.top & b.faces.right) @ y)
    assert abs(volume(a + b) - volume(notch(2, 2)) - (26 + 18)*2 - np.pi*2/3) < .01
    # where the sizes turn away from each other the cone goes from one to the other
    assert abs(volume(a + b) - volume(notch(2, 3)) - 26*2 - 18*4.5 - np.pi*(4 + 6 + 9)/18) < .9
    # one size is not refused, however it is written
    for x, y in ((f.top @ 3 & f.front @ 3, None), ((f.top & f.front) @ 3, None), (f.top @ 3 & f.front, 3), (f.top & f.front, 3)):
        assert abs(volume(box.fillet(x, y)) - volume(box.fillet(f.top & f.front, 3))) < 1e-9

# crumpled faces

def test_crumpled_faces():
    for (edge, fn1, fn2, bend), r in (((2.5, 48, 40, .5), 2), ((3, 24, 64, 1), 1.5), ((8, 16, 16, 1), 2)):
        rounded(*crumpled(edge, fn1, fn2, bend), r)

def test_crumpled_faces_are_never_skipped():
    """The fillet round this joint was once lost without a word, since each end of it cut away all the rest"""
    rounded(*crumpled(2.5, 64, 64, 1), 1, 5.7, .05)

def test_crumpled_faces_other_way():
    rounded(*crumpled(2.5, 64, 64, -1), 2)

def test_crumpled_faces_with_deep_folds():
    rounded(*crumpled(5, 32, 24, 1.5), 2)
