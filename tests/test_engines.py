"""The opencascade engine: exact shapes, names on real faces, and the same answers as manifold"""
import warnings
import numpy as np
import pytest
pytest.importorskip('OCP')
import badcad
from badcad import *
from badcad.contrib import extrude_edges
from badcad.path import radpoly
from badcad.engines.opencascade import NearlyParallel

pi = np.pi

@pytest.fixture(autouse=True)
def exact():
    before = badcad.engine('opencascade')
    yield
    badcad.engine(before)

def near(a, b): return a == pytest.approx(b, rel=1e-9, abs=1e-9)

def drilled():
    plate, pin = cube(40, 30, 5), cylinder(20, 8).move(10, 10, -5)
    return plate - pin, plate, pin


def test_flat_shapes():
    ring = circle(10) - circle(6)
    assert near(ring.area(), 16*pi) and near(ring.offset(-.5).area(), pi*(4.5**2 - 3.5**2))
    assert near(square(6, 6).offset(2, 'round').area(), 36 + 48 + 4*pi)
    assert near(square(6, 6).offset(-1).area(), 16)
    assert near(hull2d(circle(4), circle(4).move(10)).area(), 40 + 4*pi)
    assert near(hull2d(square(1, 1), square(1, 1).move(3, 3)).area(), 7)
    assert near(polygon([(0, 0), arc((10, 0), (0, 10), 10)]).area(), 25*pi)
    assert polygon(radpoly([(0, 0, 0), (40, 0, 5), (40, 30, 5), (0, 30, 0)])).area() == pytest.approx(1200 - 2*25*(1 - pi/4), rel=1e-6)

def test_arcs_agree_between_engines():
    outline = [(0, 0), (20, 0), arc((20, 10), (10, 20), 10), (0, 20)]
    exact = polygon(outline).area()
    badcad.engine('manifold')
    assert polygon(outline).area() == pytest.approx(exact, rel=1e-3)

def test_solids():
    assert near(polygon([(0, 0), (3, 0), (3, 5), (0, 5)]).revolve().volume(), 45*pi)
    a, _, _ = drilled()
    assert near(a.volume(), 6000 - 80*pi) and a.genus() == 1 and near(a.mirror(x=1).volume(), a.volume())
    c = conic(3, 8, 4)
    assert near(hull(c, c.move(5)).volume(), c.volume() + 5*18)
    assert near(hull(cube(1, 1, 1), cube(1, 1, 1).move(3)).volume(), 4)
    box = cube(10, 10, 10)
    assert near(box.trim_by_plane(x=1, z=1, offset=10).volume(), 500)
    assert near(box.min_gap(box.move(13, 14)), 5)
    assert box.contains((5, 5, 5)) and not box.contains((11, 5, 5))
    assert near(a.section((1, 0, 0), (10, 0, 0)).area(), 22*5)

def test_prune():
    box = cube(10, 10, 10)
    hollow = box - cube(2, 2, 2).move(4, 4, 4)
    part = hollow + cube(1, 1, 1).move(20)
    assert near(part.prune(2).volume(), 992) and near(part.prune(largest_only=True).volume(), 992) and near(part.prune().volume(), 993)
    assert part.prune(2).faces.names and part.prune(5000).is_empty()

def test_names_are_on_curved_faces():
    part, plate, pin = drilled()
    wall, = part.faces(pin.faces.side).surfaces
    assert wall['kind'] == 'cylinder' and near(wall['radius'], 4) and near(wall['area'], 40*pi)
    rim, = part.edges(plate.faces.top & pin.faces.side)
    kind, center, axis, r = rim.curves[0]
    assert len(rim) == 1 and rim.closed and kind == 'circle' and near(r, 4) and np.allclose(center, (10, 10, 5))
    assert near(rim.length(), 8*pi)

def test_names_follow_moves():
    part, plate, pin = drilled()
    moved = part.rotate(x=30, z=70).move(5, 6, 7).mirror(y=1) + cube(3, 3, 3).move(100)
    assert len(moved.edges(plate.faces.top & pin.faces.side)) == 1
    copies = part.named('one') + part.move(50).named('two')
    assert 'one.cylinder.side' in copies.faces.names and 'two.cylinder.side' in copies.faces.names

def test_near():
    plate = cube(40, 10, 5)
    pins = [cylinder(20, 4).move(x, 5, -5) for x in (10, 30)]
    part = difference(plate, pins)
    hole, = part.faces.cylinder.side.near(30, 5, 0).surfaces
    assert near(hole['center'][0], 30)
    rim, = part.edges((plate.faces.top & part.faces.cylinder.side).near(10, 5, 5))
    assert near(rim.curves[0][1][0], 10)

def test_fillets():
    part, plate, pin = drilled()
    f = part.fillet(plate.faces.top & pin.faces.side, 1)
    assert near(part.volume() - f.volume(), 2*pi*(4.5 - pi/4*(5 - 4/(3*pi))))
    torus, = f.faces.fillet.surfaces
    assert torus['kind'] == 'torus' and np.allclose(torus['radii'], (5, 1))
    c = cube(10, 10, 10)
    assert near(c.fillet(c.faces.sharp(30), 2).volume(), 6**3 + 6*36*2 + 3*pi*4*6 + 4/3*pi*8)
    assert near(1000 - c.chamfer(c.faces.top & c.faces.right, 2).volume(), 20)
    with pytest.raises(badcad.FilletError): c.fillet(c.faces.top & c.faces.right, 30)

def test_radius_that_changes():
    """OpenCascade goes smoothly from one radius to the next, which is not quite exact"""
    box = cube(40, 30, 20)
    for edge in (box.faces.top & box.faces.front, box.faces.bottom & box.faces.back):
        assert 24000 - box.fillet(edge, lambda p: 2 + p[0]*6/40).volume() == pytest.approx((1 - pi/4)*40*84/3, rel=1e-3)
    def both(make):
        found = [make().volume()]
        badcad.engine('manifold')
        found.append(make().volume())
        badcad.engine('opencascade')
        return found
    def post():
        plate, post = cube(60, 60, 6, center=True), cylinder(20, 10)
        return (plate + post).fillet(plate.faces.top & post.faces.side, lambda p: 4 + 2*np.cos(np.arctan2(p[1], p[0]) - 1))
    def rim():      # one contour of eight edges, and not all of them go the same way round
        plate = square(40, 24).offset(4, 'round').extrude(10)
        return plate.fillet(plate.faces.top & plate.faces.side, lambda p: 1.5 + p[0]*.03 + p[1]*.02)
    for make in (post, rim):
        exact, flats = both(make)
        assert exact == pytest.approx(flats, rel=1e-3)

def test_two_distances():
    box = cube(40, 30, 20)
    f = box.faces
    for edge, high in ((f.top & f.front, False), (f.front & f.top, True)):
        new = box.chamfer(edge, (5, 2))
        assert near(24000 - new.volume(), 200) and new.contains((20, 3, 19.5)) == high
    assert near(24000 - box.chamfer(f.top & f.front | f.top & f.right | f.front & f.right, (4, 1.5)).volume(), 259)
    plate, post = cube(60, 60, 6, center=True), cylinder(20, 10)
    part = plate + post
    assert near(part.chamfer(plate.faces.top & post.faces.side, (5, 2)).volume() - part.volume(), pi*5*2*(5 + 5/3))
    with pytest.raises(badcad.EngineError, match='changes along'): box.chamfer(f.top & f.front, lambda p: 2 + p[0]/10)
    rounded = extrude_edges(square(20, 10), 5, 1, bottom=False)
    assert rounded.faces.names == ['extrude.bottom', 'extrude.side', 'extrude.top']

def test_no_triangles_until_asked():
    part, plate, _ = drilled()
    assert repr(part) == 'Solid(x 0..40, y 0..30, z 0..5, volume 5748.67, 7 faces)'
    for ask in (lambda: part.num_tri(), lambda: part.warp(lambda p: p), lambda: part.faces.top.triangles, lambda: part.project(),
                lambda: hull(cylinder(3, 3), sphere(3).move(9))):
        with pytest.raises(EngineError): ask()
    mesh = part.meshed()
    assert mesh.engine == 'manifold' and mesh.faces.names == part.faces.names
    assert mesh.volume() == pytest.approx(part.volume(), rel=1e-3)
    assert len(mesh.edges(plate.faces.top & mesh.faces.cylinder.side)) == 1
    with pytest.raises(EngineError): part + mesh

def test_step(tmp_path):
    part, _, _ = drilled()
    part.step(tmp_path / 'part.step')
    text = (tmp_path / 'part.step').read_text()
    assert text.count('ADVANCED_FACE') == 7 and text.count('CYLINDRICAL_SURFACE') == 1
    with pytest.raises(EngineError): part.meshed().step(tmp_path / 'no.step')

def test_warns_where_opencascade_goes_wrong():
    a = cylinder(40, 9, center=True)
    def tilted(t): return a.rotate(y=float(np.degrees(t))).move(6)
    with pytest.warns(NearlyParallel): a & tilted(1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert (a & tilted(0)).volume() == pytest.approx((a & tilted(.01)).volume(), rel=1e-2)

def test_measures_of_free_curves():
    a = np.linspace(0, 2*pi, 54, endpoint=False)
    r = 100 + 15*np.sin(5*a) + 6*np.sin(11*a)
    points = np.stack((r*np.cos(a), r*np.sin(a)), 1)
    star = polygon([spline([*points, points[0]])])
    x, y = star.to_polygons()[0].T
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    assert star.area() == pytest.approx(area, rel=1e-4)
    assert star.extrude(100).volume() == pytest.approx(100*area, rel=1e-4)
    assert near(cylinder(10, 10).scale(1, 2, 1).volume(), 500*pi)

def test_broken_fillets_are_errors():
    # opencascade says that these are done, but what it makes is not a closed solid
    box, post = cube(20, 20, 20, center=True), conic(30, r1=6.2, r2=4.6).rotate(14, 8).move(-3.3, -5.2)
    with pytest.raises(badcad.FilletError): (box + post).fillet(box.faces.top & post.faces.side, 3.8)
    pin = cylinder(30, r=5.3).rotate(15, -20).move(-2, 4.7)
    with pytest.raises(badcad.FilletError): (box - pin).fillet(box.faces.top & pin.faces.side, 2.5)

def test_rounded_matrices_keep_round_faces():
    c, s = np.cos(pi/6), np.sin(pi/6)
    turn = np.array([[c, -s, 0, 1], [s, c, 0, 2], [0, 0, 1, 3]])
    for digits in (6, 8, 15):
        for size in (1, 2):
            m = turn.round(digits) * [size, size, size, 1]
            wall, = cylinder(10, 6).transform(m).faces.cylinder.side.surfaces
            assert wall['kind'] == 'cylinder' and wall['radius'] == pytest.approx(3*size, rel=1e-5)
    squashed, = cylinder(10, 6).scale(1, 1.001, 1).faces.cylinder.side.surfaces
    assert squashed['kind'] == 'curved'
