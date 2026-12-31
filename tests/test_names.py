import numpy as np
import pytest

from badcad import (
    NameConflict, NameNotFound, circle, conic, cube, cylinder, difference, hull,
    intersection, level_set, load_stl, loft, mesh, sphere, square, sweep, threads, union,
)


def names(solid):
    return ' '.join(solid.faces.names)

def area(corners):
    n = np.cross(corners[:,1] - corners[:,0], corners[:,2] - corners[:,0])
    return np.linalg.norm(n, axis=1).sum() / 2

def plate(w=40, fn=32, boss=8):
    return (cube(w, 30, 6, center=True).named('plate')
        + cylinder(d=2*boss, h=20, fn=fn).named('boss')
        - cylinder(d=6, h=60, fn=fn, center=True).named('bore'))


# primitives

def test_cube_faces_are_where_they_say():
    c = cube(2, 4, 6)
    want = dict(left=(0, 0), right=(0, 2), front=(1, 0), back=(1, 4), bottom=(2, 0), top=(2, 6))
    assert c.faces.names == sorted('cube.' + n for n in want)
    for n, (axis, at) in want.items():
        assert np.allclose(c.faces[n].triangles[..., axis], at), n

def test_round_sides_are_one_face():
    for fn in (3, 7, 64, 301):
        for kind, s in dict(cylinder=cylinder(h=5, d=4, fn=fn), conic=conic(h=5, d1=4, d2=2, fn=fn)).items():
            assert names(s) == f'{kind}.bottom {kind}.side {kind}.top'
            assert np.allclose(s.faces.top.triangles[..., 2], 5)
            assert np.allclose(s.faces.bottom.triangles[..., 2], 0)
    assert names(sphere(d=4, fn=20)) == 'sphere.side'

def test_extrude():
    ring = circle(d=10) - circle(d=4)
    for s in (ring.extrude(3), ring.extrude(3, fn=5, twist=40, center=True), 
            circle(d=5).extrude_to(circle(d=3), 4)):
        assert names(s) == 'extrude.bottom extrude.side extrude.top'
    s = ring.extrude(3, fn=5, twist=40)
    assert np.isclose(area(s.faces.extrude.top.triangles), ring.area())
    # to a point, so there is no top
    assert names(square(2, 2, center=True).extrude(3, scale_top=(0, 0))) == 'extrude.bottom extrude.side'

def test_revolve():
    assert names(circle(d=2).move(x=5).revolve()) == 'revolve.side'
    for shape in (circle(d=2, fn=24).move(x=5), square(3, 2)): # the square touches the axis
        for z in (30, 90, 180, 270, 359):
            s = shape.revolve(z)
            assert names(s) == 'revolve.end revolve.side revolve.start', z
            for n, a in (('start', 0), ('end', np.radians(z))):
                f = s.faces[n].triangles
                assert np.isclose(area(f), shape.area()), (z, n)
                assert np.allclose(f[..., 1] * np.cos(a), f[..., 0] * np.sin(a), atol=1e-6)

def test_threads():
    t = threads(d=8, h=10, pitch=1)
    assert names(t) == 'threads.bottom threads.side threads.top'
    assert np.allclose(t.faces.threads.top.triangles[..., 2], 10)
    assert np.allclose(t.faces.threads.bottom.triangles[..., 2], 0)
    n = t.named('screw').move(z=3) + cube(20, 20, 3, center=True)
    assert np.allclose(n.faces.screw.threads.top.triangles[..., 2], 13)


# names through operations

def test_names_survive():
    c = cube(4, 4, 4).named('c')
    six = ' '.join(sorted(f'c.cube.{n}' for n in 'left right front back bottom top'.split()))
    for s in (c.move(1, 2, 3), c.rotate(10, 20, 30), c.scale(1, 2, 3), c.mirror(x=1), c.refine(3), 
            c.align(x=0), c.refine_to_length(1), c.warp_batch(lambda p: p * 2), 
            c.warp(lambda p: (p[0] + 1, p[1], p[2])), c.calculate_curvature(0, 1), 
            *(c + cube(1, 1, 1).move(9)).decompose()[:1]):
        assert names(s) == six
    with pytest.raises(ValueError):
        c.named('a.b')
    with pytest.raises(ValueError):
        c.named('')

def test_names_nest_and_copies_differ():
    c = cube(4, 4, 4)
    a, b = c.named('left'), c.named('right').move(10)
    pair = (a + b).named('pair')
    assert 'pair.left.cube.top' in pair.faces.names and 'pair.right.cube.top' in pair.faces.names
    assert np.allclose(pair.faces.pair.right.cube.left.triangles[..., 0], 10)
    assert names(c) == names(cube(1, 1, 1)) # the solid itself is unchanged

def test_named_keeps_the_shape():
    s = plate()
    n = s.named('x')
    assert n.num_tri() == s.num_tri()
    assert np.isclose(n.manifold.volume(), s.manifold.volume(), rtol=1e-12)

def test_warp_follows_the_surface():
    s = (cube(10, 10, 10) - cylinder(d=4, h=30, fn=16).move(5, 5, -5)).refine(4)
    def bend(p):
        p[:, 0] += p[:, 2] ** 2 / 10
        return p
    w = s.warp_batch(bend)
    assert w.faces.names == s.faces.names
    f = w.faces.cube.right.triangles
    assert np.allclose(f[..., 0], 10 + f[..., 2] ** 2 / 10)
    assert np.allclose(w.faces.cube.top.triangles[..., 2], 10)

def test_refine_to_length_keeps_the_solid():
    s = plate().rotate(20, 0, 0).move(1, 2, 3)
    r = s.refine_to_length(2)
    assert r.faces.names == s.faces.names
    for n in s.faces.names:
        assert np.isclose(area(r.faces[n].triangles), area(s.faces[n].triangles), rtol=1e-4), n
    r + s # it is still the same solid in the same place, so no conflict

def test_made_by_cuts_hulls_and_files():
    c = cube(4, 4, 4).named('c')
    a, b = c.split_by_plane(z=1, offset=1)
    assert 'cut.face' in a.faces.names and 'c.cube.top' in a.faces.names
    assert 'c.cube.top' not in b.faces.names
    assert np.allclose(a.faces.cut.face.triangles[..., 2], 1)
    assert 'cut.face' in c.trim_by_plane(x=1, offset=1).faces.names
    assert names(c.hull(sphere(d=1).move(9))) == names(hull(c, c.move(9))) == 'hull.side'
    assert names(load_stl(data=c.stl())) == 'stl.side'
    assert names(c.as_original()) == 'solid.side'
    assert names(a.named('half')).startswith('half.c.cube.back')
    assert 'half.cut.face' in a.named('half').faces.names


# conflicts

def test_two_places_conflict():
    c = cube(4, 4, 4).named('c')
    for f in (lambda: c + c.move(10), lambda: c - c.move(1), lambda: c & c.move(1), 
            lambda: c.move(10) + c.move(10).mirror(x=1), 
            lambda: c + cube(4, 4, 4).named('c').move(10),   # one name, two solids
            lambda: c + c.move(10).warp_batch(lambda p: p),  
            lambda: c + c.warp_batch(lambda p: p + 10)):
        with pytest.raises(NameConflict, match="'c'"):
            f()
    c + c.named('d').move(10)

def test_same_solid_in_place_is_fine():
    c = cube(10, 10, 10).named('c')
    (c - cylinder(d=1, h=30)) + (c - cylinder(d=1, h=30).move(3))
    a, b = c.move(1).split_by_plane(x=1, offset=5)
    assert 'c.cube.top' in (a + b).faces.names
    c.move(1, 2, 3).rotate(z=30) + c.move(1, 2, 3).rotate(z=30)
    c.move(0.1).move(0.2) + c.move(0.3) # equal but for rounding

def test_surfaces_that_are_gone_do_not_conflict():
    c = cube(4, 4, 4).named('c')
    far = cube(4, 4, 4).named('c').move(20)
    c - far                                   # misses, so nothing of it is left
    left = c + c.named('d').move(20)
    left = left.trim_by_plane(x=-1, offset=-10)  # d is cut away
    left + c.named('d').move(40)
    with pytest.raises(NameConflict):
        c + far

def test_unnamed_never_conflicts():
    s = cube(50, 50, 5).named('plate')
    hole = cylinder(d=2, h=20, fn=12, center=True)
    for x in range(5, 50, 10):
        s -= hole.move(x, 10)
        s -= cylinder(d=2, h=20, fn=12, center=True).move(x, 30)
    assert len(s.edges(s.faces.plate.top & s.faces.cylinder.side)) == 10
    assert len(s.edges(s.faces.plate.top & hole.faces.side)) == 5
    # and naming the whole afterwards does not set its holes against each other
    p = s.named('part')
    p - hole.move(25, 45)
    with pytest.raises(NameConflict, match="'part'"):
        p + p.move(100)

def test_inner_names_conflict():
    a = cube(1, 1, 1).named('a')
    p = (a + cube(1, 1, 1).move(5)).named('p')
    p + a.move(20) # p.a is not a
    with pytest.raises(NameConflict, match="'a'"):
        a + (a.move(3) + sphere())


# selectors

def test_edges_hold_when_sizes_change():
    for w, fn, r in ((40, 16, 8), (40, 64, 8), (70, 200, 11)):
        base, boss = cube(w, 30, 6, center=True), cylinder(r=r, h=20, fn=fn)
        bore = cylinder(d=6, h=60, fn=fn, center=True)
        foot, rim = base.faces.top & boss.faces.side, boss.faces.top & bore.faces.side
        part = base + boss - bore
        for s in (part, part.rotate(20, 30, 40).move(5, 5, 5), part.scale(2), part.mirror(x=1),
                part.warp_batch(lambda p: p + 1), part.named('x'), part.refine_to_length(9), part.refine(2)):
            for e in (foot, rim):
                path, = s.edges(e)
                assert path.closed and len(path) >= fn
        path, = part.edges(foot)
        assert len(path) == fn and np.isclose(path.length(), 2 * r * fn * np.sin(np.pi / fn))

def test_edge_direction_and_corners():
    c = cube(4, 6, 8)
    f = c.faces
    sides = f.left | f.right | f.front | f.back
    turn = lambda p: np.sum(p[:,0] * np.roll(p[:,1], -1) - p[:,1] * np.roll(p[:,0], -1))
    path, = c.edges(f.top & sides)
    assert path.closed and len(path) == 4 and np.isclose(path.length(), 20)
    # the first faces are on the left, so round a top it goes counterclockwise
    assert turn(path.points) > 0
    path, = c.edges(sides & f.top)
    assert turn(path.points) < 0
    path, = c.edges(f.top & f.left)
    assert not path.closed and np.isclose(path.length(), 6)
    every = c.edges(f & f) # once each
    assert len(every) == 12 and np.isclose(sum(e.length() for e in every), 4 * 18)
    both = c.edges((f.top & f.left) | (f.left & f.top) | (f.top & f.right))
    assert len(both) == 2 and np.isclose(sum(e.length() for e in both), 12)

def test_moved_copies_are_told_apart():
    base, boss = cube(60, 30, 6, center=True), cylinder(d=10, h=20, fn=24)
    left, right = boss.move(-15), boss.move(15)
    s = (base + left + right).rotate(10, 20, 30).move(1, 2, 3)
    foot = lambda b: s.edges(base.faces.top & b.faces.side)
    assert len(foot(boss)) == 2 and len(foot(left)) == len(foot(right)) == 1
    middle = lambda b: foot(b)[0].points.mean(0)
    assert np.isclose(np.linalg.norm(middle(left) - middle(right)), 30)
    with pytest.raises(NameNotFound, match='never joined'):
        foot(boss.move(1))
    # a copy of all of it is still told apart
    far = s.move(200)
    assert len((s + far).edges(base.faces.top & boss.faces.side)) == 4
    assert len((s + far).edges(far.faces.cube.top & left.faces.side)) == 1

def test_tracked_places_are_those_of_manifold():
    solids = [cube(center=True), cylinder(center=True), conic(d2=2, center=True, outer=True), sphere(),
        circle().extrude(2, center=True), circle().move(3).revolve(180), threads(h=2), threads(h=2, lefty=True),
        circle().extrude_to(circle(d=2), 1, center=True), load_stl(data=cube().stl()), hull(cube(), cube().move(3))]
    for s in solids:
        m = np.array(((1, 0, 0, 4), (0, 0, -1, 5), (0, 1, 0, 6)), float)
        s = s.move(1, 2, 3).rotate(20, 30, 40).scale(1, 2, 3).mirror(1, 2, 0).transform(m).align(x=3)
        mesh = s.manifold.to_mesh64()
        for id, t in zip(mesh.run_original_id, np.array(mesh.run_transform)):
            assert any(i == id and np.allclose(t, p, atol=1e-9) for (i, _), p in s.names.pieces.items())

def test_equal_names_of_two_solids_can_meet():
    a = cylinder(d=4, h=20, center=True, fn=32)
    b = cylinder(d=3, h=20, center=True, fn=32).rotate(y=90)
    s = a + b
    assert [e.closed for e in s.edges(s.faces.side & s.faces.side)] == [True, True]
    assert len(s.edges(a.faces.side & b.faces.side)) == 2

def test_edges_of_faces():
    """Faces stand for the edges round them, but not for those that hardly bend"""
    b = cube(20, 10, 4)
    f = b.faces
    length = lambda solid, query: sum(e.length() for e in solid.edges(query))
    assert np.isclose(length(b, f.top), 60) and np.isclose(length(b, f.top | f.front), 88)
    assert np.isclose(length(b, f.top & f.sharp()), 60) and np.isclose(length(b, f.sharp() & (f.top & f.front)), 20)
    assert np.isclose(length(b, f.top & f.front | f.left), 48)
    assert repr(f.top @ 5 & f.front @ 2.5) == '<query (faces.top @ 5 & faces.front @ 2.5)>'
    with pytest.raises(NameNotFound, match='no edge is in both'):
        b.edges(f.sharp() & f.top & f.bottom)
    round_ = b.fillet(f.top & f.front, 1)
    assert np.isclose(length(round_, f.top), 38, atol=.1)               # the seam with the fillet is no edge
    assert len(round_.edges(f.top & round_.faces.fillet)) == 1          # unless one asks for it
    assert len(round_.edges(f.top @ 1 & round_.faces.fillet @ 1)) == 1

def test_sums_with_sizes_need_brackets():
    """@ comes before / and + in python. That must never give a wrong size without a word"""
    from fractions import Fraction
    f = cube(4, 3, 2).faces
    r = 2
    for q in (f.top, f.top & f.front, f.sharp()):
        for size in (5, 2.5, np.float64(5), np.int64(5), Fraction(5, 2)):
            for other in (2, 2.5, np.float64(2), np.int64(2), np.array([1., 2.]), Fraction(1, 2)):
                for sum_ in ('q @ size + other', 'q @ size - other', 'q @ size * other', 'q @ size / other', 
                        'q @ size // other', 'q @ size % other', 'q @ size << other', 'q @ size >> other'):
                    with pytest.raises(TypeError, match='in brackets'):
                        eval(sum_, None, dict(q=q, size=size, other=other))
                with pytest.raises(TypeError):
                    q @ size @ other
        assert (q @ (r/2))._size == 1 and (q @ r**2)._size == 4
        with pytest.raises(ValueError, match='over 0'):
            q @ -r
        with pytest.raises(TypeError):
            r @ q
        with pytest.raises(TypeError, match='already has a size'):
            (q @ 1 | f.top) @ 2

def test_sharp():
    for fn in (12, 24, 100): # the round hole has no sharp edges in its side
        b = (square(20, 10) - circle(d=4, fn=fn).move(10, 5)).extrude(5)
        corners = b.edges(b.faces.side.sharp())
        assert len(corners) == 4 and all(np.isclose(e.length(), 5) for e in corners)
        assert np.isclose(sum(e.length() for e in corners), 20)
        every = b.edges(b.faces.sharp())
        assert len(every) == 14 and sum(e.closed for e in every) == 2
    # in another part, some of them cut away
    s = b.move(1).rotate(z=20)
    s = s - cube(4, 40, 40, center=True).move(1).rotate(z=20)
    assert len(s.edges(b.faces.side.sharp())) == 2
    e, = b.edges(b.faces.side.sharp().near(20, 10, 2))
    assert np.allclose(e.points[:, :2], (20, 10))
    tri = circle(d=5, fn=12).extrude(2)
    with pytest.raises(NameNotFound, match='30 degrees'):
        tri.edges(tri.faces.side.sharp(30))
    assert len(tri.edges(tri.faces.side.sharp(29))) == 12
    h = hull(cube(), cube().move(3))
    assert len(h.edges(h.faces.sharp())) == 12

def test_near():
    c = cube(30, 10, 10)
    slot = cube(4, 20, 4).move(13, -5, 8)
    s = c - slot
    top, walls = s.faces.top, slot.faces
    assert np.isclose(area(s.faces(c.faces.top).triangles), 260)
    top = c.faces.top
    assert s.faces(top.near(0, 5, 10)).triangles[..., 0].max() <= 13 + 1e-6
    assert s.faces(top.near(30, 5, 10)).triangles[..., 0].min() >= 17 - 1e-6
    assert len(s.edges(top & walls)) == 2
    e, = s.edges(top.near(30, 5, 10) & walls)
    assert np.allclose(e.points[:, 0], 17)
    e, = s.edges((top & walls).near(12, 5, 10))
    assert np.allclose(e.points[:, 0], 13)

def test_errors_say_what_there_is():
    s = plate()
    with pytest.raises(NameNotFound) as exc:
        s.faces.plate.tpo.names
    assert 'faces.plate.tpo' in str(exc.value)
    assert 'plate.cube.top' in str(exc.value)
    assert 'boss.cylinder.side' in str(exc.value)
    with pytest.raises(NameNotFound, match='do not touch'):
        s.edges(s.faces.plate.left & s.faces.plate.right)
    with pytest.raises(NameNotFound, match='no faces'):
        (cube() - cube(9, 9, 9, center=True)).faces.top.names
    c = cube()
    with pytest.raises(NameNotFound, match='never joined'):
        s.edges(s.faces.top & c.faces.left)
    with pytest.raises(NameNotFound) as exc:
        s.edges(s.faces.top & c.faces.lfet)
    assert 'lfet' in str(exc.value)
    assert 'cube.left' in str(exc.value)
    for bad in ('near', 'a.b', '', '_x', '2x', 'names'):
        with pytest.raises(ValueError):
            c.named(bad)
    assert 'cube.top' in repr(c.faces) and 'none' in repr(c.faces.tpo) # never fail to print
    assert not hasattr(c.faces, '_repr_html_') and {'top', 'cube', 'sharp'} <= set(dir(c.faces))

def test_a_query_is_only_a_query():
    base, boss = cube(40, 30, 6, center=True), cylinder(d=16, h=20)
    foot, both = base.faces.top & boss.faces.side, base.faces.top | boss.faces.side
    with pytest.raises(AttributeError, match=r'part\.edges\(query\)'):
        foot.edges
    with pytest.raises(AttributeError, match=r'part\.edges\(query\)'):
        (base.faces.top & base.faces.left).edges
    with pytest.raises(TypeError, match=r'part\.faces\(query\)'):
        both.triangles
    assert repr(foot) == '<query (faces.top & faces.side)>' and 'query' in repr(both)
    with pytest.raises(NameNotFound, match='never joined'):
        base.edges(foot) # boss is not in base
    s = base + boss
    assert len(s.edges(foot)) == 1 and s.faces(both).names == ['cube.top', 'cylinder.side']
    assert len((s.move(3)).edges(s.faces(base.faces.top) & boss.faces.side)) == 1

def test_words():
    s = plate()
    n = lambda f: len(f.triangles)
    assert n(s.faces) == s.num_tri() == n(s.faces.plate) + n(s.faces.boss) + n(s.faces.bore)
    assert n(s.faces.plate.cube) == n(s.faces.cube) == n(s.faces.plate)
    assert n(s.faces.top) == n(s.faces.plate.top) + n(s.faces.boss.top)
    assert s.faces.plate.top.names == s.faces['plate.top'].names == ['plate.cube.top']


def volume_change(part, query, r):
    return part.fillet(query, r).volume() - part.volume()

def test_union_difference_intersection():
    plate, boss, hole = cube(40, 30, 6, center=True), cylinder(d=16, h=20), cylinder(d=6, h=60, center=True)
    foot = plate.faces.top & boss.faces.side
    part = difference(union(plate, boss), [hole])
    assert part.faces.names == (plate + boss - hole).faces.names
    assert volume_change(part, foot, 2) > 0
    assert intersection(plate, boss).faces.names == (plate & boss).faces.names
    a, b = plate.named('a'), plate.move(50).named('a')
    with pytest.raises(NameConflict, match="'a'"):
        union(a, boss, b)

def test_orient_and_rotate_about_a_point():
    post = cylinder(d=8, h=20)
    rim = post.faces.top & post.faces.side
    for moved in (post.orient((1, 1, 0), origin=(5, 0, 2)), post.rotate(x=90, origin=(1, 2, 3))):
        assert len(moved.edges(rim)) == 1
        assert np.isclose(volume_change(moved, rim, 1), volume_change(post, rim, 1), rtol=1e-3)
    assert np.allclose(post.orient((1, 0, 0)).edges(rim)[0].points[:, 0], 20)

def test_loft_and_sweep():
    tower = loft([square(20, 20, center=True), circle(d=12)], [0, 15])
    assert tower.faces.names == ['loft.bottom', 'loft.side', 'loft.top']
    assert len(tower.edges(tower.faces.top & tower.faces.side)) == 1
    for turn in (np.pi/2, np.pi):    # with ends in two planes, and in one
        t = np.linspace(0, turn, 24)
        tube = sweep(circle(d=6), np.c_[20*np.cos(t), 20*np.sin(t), 0*t])
        assert tube.faces.names == ['sweep.end', 'sweep.side', 'sweep.start']
        start, end = tube.edges(tube.faces.start & tube.faces.side)[0], tube.edges(tube.faces.end & tube.faces.side)[0]
        assert np.allclose(start.points.mean(0), (20, 0, 0), atol=.3)
        assert np.allclose(end.points.mean(0), (20*np.cos(turn), 20*np.sin(turn), 0), atol=.3)
    ring = np.linspace(0, 2*np.pi, 24, endpoint=False)
    ring = sweep(circle(d=6), np.c_[20*np.cos(ring), 20*np.sin(ring), 0*ring], closed=True)
    assert ring.faces.names == ['sweep.side']

def test_solids_from_data():
    box = cube(10, 10, 10)
    m = box.to_mesh()
    assert mesh(m.vert_properties, m.tri_verts).faces.names == ['mesh.side']
    ball = level_set(lambda x, y, z: 4 - np.sqrt(x*x + y*y + z*z), (-5, -5, -5, 5, 5, 5), 1)
    assert ball.faces.names == ['level_set.side']
    assert box.minkowski_sum(cube(1, 1, 1)).faces.names == ['minkowski.side']
    copy = mesh(m.vert_properties, m.tri_verts)
    assert volume_change(copy, copy.faces.sharp(), 1) < 0

def test_simplify_prune_and_smooth():
    plate, post = cube(40, 30, 6, center=True), cylinder(d=16, h=20)
    part = plate + post
    foot = plate.faces.top & post.faces.side
    fine = part.refine(3)
    for solid in (fine.simplify(.001), fine.rotate(10, 20, 30).move(5).simplify(), (fine - cube(9, 9, 99)).simplify(.001)):
        assert solid.num_tri() < fine.num_tri()/4
        assert len(solid.edges(foot)) == 1
        assert volume_change(solid, foot, 1) > 0
    crumb = cube(.01, .01, .01).move(100)
    assert (part + crumb).prune().faces.names == part.faces.names
    assert len((part + crumb).prune(largest_only=True).edges(foot)) == 1
    assert part.smooth(2).faces.names == part.faces.names

def test_extrude_edges():
    from badcad.contrib import extrude_edges
    soft = extrude_edges(square(20, 10), 8, 1, top=False)
    assert soft.faces.names == ['extrude.bottom', 'extrude.side', 'extrude.top']
