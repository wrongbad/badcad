"""The opencascade engine: exact shapes, names on real faces, and the same answers as manifold"""
import warnings
import numpy as np
import pytest
pytest.importorskip('OCP')
import badcad
from badcad import (
    EngineError, arc, circle, conic, cube, cylinder, difference, hull, hull2d, load_step_parts, loft,
    polygon, save_step, sphere, spline, square,
)
from badcad.path import radpoly
from badcad.engines.opencascade import NearlyParallel

pi = np.pi

pytestmark = pytest.mark.usefixtures('opencascade')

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

def test_sizes_on_edges():
    """The same queries as on the manifold engine"""
    box = cube(40, 30, 20)
    def cut(solid, query, r=None): return solid.volume() - solid.chamfer(query, r).volume()
    f = box.faces
    caps, walls = f.top | f.bottom, f.left | f.right | f.front | f.back
    for query in (f.top @ 5 & f.front @ 2, f.front @ 2 & f.top @ 5, (f.top & f.front) @ 2 & f.top @ 5):
        new = box.chamfer(query)
        assert near(24000 - new.volume(), 200) and not new.contains((20, 3, 19.5))
    assert near(cut(box, f.sharp() @ 5 & (caps & walls) @ 2), 1616/3) and near(cut(box, caps @ 5 & walls @ 2), 3800/3)
    assert near(cut(box, f.top, 3), cut(box, f.top @ 3)) and near(cut(box, f.top @ 3), 594)
    assert near(cut(box, f.sharp() @ 3 | (f.top & f.front) @ 3), cut(box, f.sharp(), 3))
    for angle in (45, 60, 120, 150):    # along the faces, whatever the angle is
        t = np.radians(angle)
        wedge = polygon([(0, 0), (40, 0), (40*np.cos(t), 40*np.sin(t))]).extrude(10)
        assert near(cut(wedge, wedge.faces.side.sharp(20).near(0, 0, 5), 3), 45*np.sin(t))
    # a smooth run of edges, of which the faces do not all go the same way round
    plate = square(40, 30).offset(5, 'round').extrude(8)
    top, side = plate.faces.top, plate.faces.side
    inset = lambda d: 30*40 + 140*(5 - d) + pi*(5 - d)**2
    x = np.linspace(0, 1, 2001)
    want = np.trapezoid(inset(0) - inset(3*(1 - x)), x) if hasattr(np, 'trapezoid') else np.trapz(inset(0) - inset(3*(1 - x)), x)
    assert cut(plate, top @ 3 & side @ 1) == pytest.approx(want, rel=1e-6)
    assert near(cut(plate, side @ 1 & top @ 3), cut(plate, top @ 3 & side @ 1))
    box.fillet((f.top & f.front) @ 3 | (f.bottom & f.back) @ 2)     # each edge has its own
    with pytest.raises(NotImplementedError, match='elliptic'): box.fillet(f.top @ 3 & f.front @ 2)
    a, b = cube(20, 20, 10), cube(20, 20, 10).move(20)
    with pytest.raises(NotImplementedError, match='smooth run'):
        (a + b).chamfer((a.faces.top & a.faces.front) @ 1 | (b.faces.top & b.faces.front) @ 2)

@pytest.mark.parametrize('lean', [0, 7, 15, 25])
@pytest.mark.parametrize('add', [True, False], ids=['union', 'cut'])
@pytest.mark.parametrize('sizes', [(2, 2), (1, 2)], ids=['equal', 'unequal'])
def test_chamfer_round_a_leaning_post(lean, add, sizes):
    """
    Both engines agree, but for the corners. There the flats of opencascade run on until they meet, and those of manifold 
    turn round the corner as a cone. A slit between them once made manifold lose whole corners
    """
    turn = np.arange(4)*np.pi/2 + .3
    found = []
    for engine in ('manifold', 'opencascade'):
        badcad.engine(engine)
        plate = cube(60, 60, 8, center=True)
        post = polygon(12*np.c_[np.cos(turn), np.sin(turn)]).extrude(40, center=True).rotate(y=lean)
        part = plate + post if add else plate - post
        found.append(part.chamfer(plate.faces.top @ sizes[0] & post.faces.side @ sizes[1]).volume() - part.volume())
    tilt, middle = np.radians(lean), turn + np.pi/4
    outline = np.c_[np.cos(turn)/np.cos(tilt), np.sin(turn)]    # of the post, where it goes through the top
    along = np.roll(outline, -1, 0) - outline
    along /= np.linalg.norm(along, axis=1)[:, None]
    bend = np.arccos((along*np.roll(along, 1, 0)).sum(1))
    high = sizes[1]*np.sqrt(1 - (np.cos(middle)*np.sin(tilt))**2)    # how far up each wall the flat goes
    ridge = (sizes[0]**2*(np.tan(bend/2) - bend/2)*(high + np.roll(high, 1))/6).sum()
    found[1] -= ridge if add else -ridge
    assert found[0] == pytest.approx(found[1], rel=2e-3) and (found[0] > 0) == add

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

def test_step_merges_split_faces(tmp_path):
    floor, wall = cube(80, 60, 8), cube(8, 60, 70)
    part = floor + wall
    olds = {'a': part, 'b': part.move(100), 'c': part.rotate(z=90).move(z=99), 'd': part.mirror(x=1)}
    save_step(tmp_path / 'l.step', [(n, s) for n, s in olds.items()])
    parts = load_step_parts(tmp_path / 'l.step')
    # one that wasn't moved was once left out, if there were moved copies of it
    boxes = lambda solids: sorted(tuple(np.round(s.bounding_box(), 6) + 0.) for s in solids)
    assert boxes(s for _, s, _ in parts) == boxes(olds.values())
    for _, solid, _ in parts:
        assert solid.manifold.faces.Extent() == 8 < part.manifold.faces.Extent() and near(solid.volume(), part.volume())
    # b and c are still two uses of one part
    assert (tmp_path / 'l.step').read_text().count('MANIFOLD_SOLID_BREP') == 3

def test_simplify_joins_only_what_was_one_face():
    box, slab = cube(20, 20, 20), cube(5, 40, 40).move(8, -5, 10)
    part = (box - slab) + (box & slab)
    assert part.manifold.faces.Extent() == 10
    whole = part.simplify()
    assert whole.manifold.faces.Extent() == 6 and near(whole.volume(), 8000) and whole.faces.names == box.faces.names
    edge = box.faces.top & box.faces.front
    assert [len(e.points) for e in whole.edges(edge)] == [2] and near(whole.edges(edge)[0].length(), 20)
    assert whole.fillet(edge, 2).volume() < 8000

    a, b = cube(10, 10, 10), cube(10, 10, 10).move(10)
    both = (a + b).simplify()
    assert both.manifold.faces.Extent() == 10
    assert near(both.edges(a.faces.top & a.faces.left)[0].length(), 10) and near(both.edges(b.faces.top & b.faces.right)[0].length(), 10)

def test_loft_between_different_outlines():
    s, c, h = square(24, 24, center=True), circle(d=14), circle(d=20, fn=6)
    for shapes, z in (([s, c], [0, 20]), ([c, s], [0, 20]), ([s, c.move(5, 3)], [0, 20]), ([c, s, h], [0, 10, 20]), ([circle(d=20, fn=3), s], [0, 9])):
        part = loft(shapes, z)
        assert part.genus() == 0 and part.faces.names == ['loft.bottom', 'loft.side', 'loft.top']
        for k, near_end in (0, 1e-4), (-1, -1e-4): assert part.slice(z[k] + near_end).area() == pytest.approx(shapes[k].area(), rel=1e-3)
        # straight lines between convex outlines stay inside their hull, and hold at least the mesh with the shortest ones
        badcad.engine('manifold')
        flats = [polygon(x.to_polygons()[0]) for x in shapes]
        if len(z) == 2: assert loft(flats, z, match='arc').volume()*.95 < part.volume() <= hull(loft(flats, z)).volume()*1.001
        badcad.engine('opencascade')

def test_a_lost_solid_is_an_error(monkeypatch):
    """OpenCascade can give nothing, or only some of the solids, and report no error"""
    from badcad.engines import opencascade as occ
    real, a, b = occ._combine, cube(10, 10, 10), cube(10, 10, 10).move(5)
    class Lossy:
        def __init__(self, api, shape): self.api, self.shape = api, shape
        def __getattr__(self, name): return getattr(self.api, name)
        def Shape(self): return self.shape
    for left in (), (a.manifold.shape,):
        monkeypatch.setattr(occ, '_combine', lambda shapes, op, *z: Lossy(real(shapes, op, *z), occ._compound(left)))
        with pytest.raises(EngineError, match='lost'): a + b
    monkeypatch.setattr(occ, '_combine', lambda shapes, op, *z: Lossy(real(shapes, op, *z), occ._compound([])))
    with pytest.raises(EngineError, match='lost'): a - b
    monkeypatch.undo()
    assert (a - cube(30, 30, 30, center=True)).is_empty() and (a - a).is_empty()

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
