"""Curves, offsets, text and files on both engines: exact on one, and close to that on the other"""
import numpy as np
import pytest
import badcad
from badcad import (
    arc, bezier, circle, cube, cylinder, dxf, ellipse, helix, load_step, load_step_parts,
    polygon, polygons, save_step, spline, square, svg2outlines, sweep, text, text2svg,
)
from badcad.badcad import dxf2polygons
from badcad.path import PolyPath

pi = np.pi

def near(a, b, engine, loose=6e-3):
    """Flats may be a little off, and exact shapes not"""
    return a == pytest.approx(b, rel=loose if engine == 'manifold' else 1e-6)

def leaf():
    return polygon([(0, 0), bezier([(0, 0), (10, -5), (20, 0)]), spline([(20, 0), (22, 6), (18, 12)]), arc((18, 12), (0, 10), 20)])


# the curves by themselves

def test_bezier_and_spline_points():
    b = bezier([(0, 0), (10, 10), (20, 0)])
    assert np.allclose([b.at(0), b.at(.5), b.at(1)], [(0, 0), (10, 5), (20, 0)])
    through = [(0, 0), (4, 3), (9, 1), (12, 5)]
    s = spline(through, start=(0, 1), end=(1, 0))
    h = np.cumsum([0, *np.linalg.norm(np.diff(through, axis=0), axis=1)])
    assert np.allclose([s.at(t) for t in h / h[-1]], through)
    first, last = s.at(1e-6) - s.at(0), s.at(1) - s.at(1 - 1e-6)
    assert abs(first[0]) < 1e-4 * first[1] and abs(last[1]) < 1e-4 * last[0]
    assert len(bezier([(0, 0), (1, 1), (2, 0)], n=9).points(None)) == 9

def test_closed_spline_is_smooth():
    s = spline([(0, 0), (10, 3), (20, 0), (10, -2)], closed=True)
    a, b = s.at(1e-6) - s.at(0), s.at(1) - s.at(1 - 1e-6)
    assert np.allclose(s.p, s.q) and np.allclose(a / np.linalg.norm(a), b / np.linalg.norm(b), atol=1e-4)

def test_reversed_curve():
    s = spline([(0, 0), (4, 3), (9, 1)])
    assert np.allclose(s.reversed().at(.3), s.at(.7))

def test_bad_curves():
    for wrong in (lambda: bezier([(0, 0)]), lambda: spline([(0, 0), (0, 0), (1, 1)]), lambda: helix(r=5, pitch=0)):
        with pytest.raises(ValueError): wrong()


# in outlines

def test_curves_in_polygons(engine):
    # Under a parabola, two thirds of the box round it
    assert near(polygon([bezier([(0, 0), (10, 10), (20, 0)])]).area(), 20 * 5 * 2/3, engine)
    assert near(ellipse(20, 8).area(), pi * 40, engine) and near(ellipse(8, 20).area(), pi * 40, engine)
    if engine != 'manifold':
        part = leaf().extrude(3)
        assert len(part.faces.surfaces) == 6 and part.manifold.is_valid()

def test_straight_curve_is_a_line(engine):
    part = polygon([(0, 0), bezier([(0, 0), (5, 0), (10, 0)]), (10, 10), (0, 10)]).extrude(2)
    assert part.volume() == pytest.approx(200)
    if engine != 'manifold': assert {d['kind'] for d in part.faces.surfaces} == {'plane'}

def test_polypath(engine):
    p = PolyPath(fn=32).move((0, 0)).line((10, 0)).bez([(10, 10), (0, 10)])
    p.close()
    assert near(polygon(p.polys[0]).area(), 100 * 5/6, engine)

def test_fillet_on_a_curve(engine):
    part = leaf().extrude(4)
    round_ = part.fillet(part.faces.top & part.faces.side, .5)
    assert 'fillet.side' in round_.faces.names and part.volume() - 10 < round_.volume() < part.volume()

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
STAR = [(np.cos(4*pi*k/5) * 10, np.sin(4*pi*k/5) * 10) for k in range(5)]

@pytest.mark.parametrize('rule, two, star', [('even_odd', 150, 77.5677), ('non_zero', 150, 112.2570), ('positive', 75, 112.2570), ('negative', 75, 0)])
def test_outlines_that_cross(engine, rule, two, star):
    other = [(x + 5, y + 5) for x, y in SQUARE[::-1]]
    assert polygons([SQUARE, other], rule).area() == pytest.approx(two)
    assert polygon(STAR, rule).area() == pytest.approx(star, abs=1e-3)


# offsets

@pytest.mark.parametrize('join, area', [('miter', 233.5754), ('round', 232.1436), ('square', 232.4663)])
def test_offset_corners(engine, join, area):
    # Corners of 58 degrees or less go past the miter limit of 2, or not
    t = np.radians(58)
    tri = polygon([(0, 0), (20, 0), (20 * np.cos(t), 20 * np.sin(t))])
    assert tri.offset(1, join).area() == pytest.approx(area, rel=1e-4)

def test_offset_that_closes_up(engine):
    # A neck of 2 mm goes, and two rooms stay
    rooms = square(10, 10) + square(10, 2).move(5, 4) + square(10, 10).move(15)
    assert rooms.offset(-1.5).area() == pytest.approx(2 * 49, rel=1e-6) and len(rooms.offset(-1.5).decompose()) == 2
    assert circle(4).offset(-3).is_empty()
    # A hole that is too small closes
    assert near((square(20, 20) - circle(4).move(10, 10)).offset(2.5).area(), 625, engine)

def test_offset_past_the_bend_of_a_curve(engine):
    """A notch with a round end of radius 1, moved in by more than that"""
    part = square(20, 20) - (square(2, 10) + circle(2).move(1, 10)).move(9, 0)
    def dip(d): return 2 * d - (d*d - 1)**.5 - d*d * np.arcsin(1 / d)   # at the mouth, between the round corners
    for d in (1.5, 2): assert near(part.offset(d, 'round').area(), 400 + 80 * d + pi * d*d - dip(d), engine)

def test_offset_of_free_curves(engine):
    for d, area in ((1, 359.0015), (-1, 232.2862)): assert leaf().offset(d).area() == pytest.approx(area, rel=6e-3 if engine == 'manifold' else 1e-5)


# text

def test_text(engine):
    t = text('Org&8')
    part = cube(80, 60, 3).move(-20, -30) - t.extrude(1).move(z=2.5)
    assert part.volume() == pytest.approx(14400 - t.area() / 2, rel=1e-5)
    for d in (.2, -.2):
        moved = t.offset(d)
        assert np.sign(moved.area() - t.area()) == np.sign(d)
        moved.extrude(1).meshed()

def test_text_fonts(engine):
    plain, bold = text('yo', font='DejaVu Sans'), text('yo', font='DejaVu Sans Bold')
    assert bold.area() > 1.2 * plain.area()
    x0, y0, x1, y1 = text('yo', size=20, font='monospace').bounds()
    assert (x0, y1) == pytest.approx((4, -4), abs=1e-3)     # where the ink starts
    assert text(' ').area() == 0
    assert text('$5$', font='monospace').bounds()[2] > x1 / 2   # not taken for math

def test_text2svg(engine):
    pytest.importorskip('svgelements')
    drawn = polygons(svg2outlines(text2svg('Org&8'))).mirror(y=1)
    assert drawn.area() == pytest.approx(text('Org&8').area(), rel=1e-4)
    assert drawn.bounds() == pytest.approx(text('Org&8').bounds(), abs=1e-3)


# sweeps along curves

def test_sweep_along_curves(engine):
    turn = np.hypot(2 * pi * 5, 2)
    spring = sweep(circle(1), helix(r=5, pitch=2, turns=3))
    assert spring.volume() == pytest.approx(pi / 4 * 3 * turn, rel=.02 if engine == 'manifold' else 1e-4)
    assert spring.faces.names == ['sweep.end', 'sweep.side', 'sweep.start']
    # A tube with a bend. Its middle is on the path, so its volume is the length of that
    path = spline([(0, 0, 0), (0, 0, 20), (20, 0, 30), (20, 20, 30)])
    length = np.linalg.norm(np.diff([path.at(t) for t in np.linspace(0, 1, 5000)], axis=0), axis=1).sum()
    tube = sweep(circle(4) - circle(3), path)
    assert tube.volume() == pytest.approx(length * pi * 1.75, rel=.01 if engine == 'manifold' else 1e-4)

def test_sweep_turns_the_shape_the_same_way(opencascade):
    boxes = []
    for e in ('manifold', 'opencascade'):
        badcad.engine(e)
        part = sweep(square(1, 4, center=True), bezier([(0, 0, 0), (0, 0, 20), (20, 10, 30)]))
        boxes.append(part.meshed().manifold.bounding_box())
    assert np.allclose(*boxes, atol=.05)


# files

def dxf_text(*entities):
    return '\n'.join(['0', 'SECTION', '2', 'ENTITIES', *(str(x) for e in entities for x in e), '0', 'ENDSEC', '0', 'EOF'])

SLOT = dxf_text(('0', 'LINE', 10, 0, 20, 0, 11, 10, 21, 0), ('0', 'ARC', 10, 10, 20, 2, 40, 2, 50, 270, 51, 90),
    ('0', 'LINE', 10, 0, 20, 4, 11, 10, 21, 4), ('0', 'ARC', 10, 0, 20, 2, 40, 2, 50, 90, 51, 270), ('0', 'CIRCLE', 10, 5, 20, 2, 40, 1))

def test_dxf_arcs(engine):
    slot = dxf(data=SLOT)
    assert near(slot.area(), 40 + 4*pi - pi, engine)
    if engine != 'manifold': assert sorted(d['kind'] for d in slot.extrude(1).faces.surfaces) == ['cylinder'] * 3 + ['plane'] * 4

def test_dxf_bulge_and_spline(engine):
    round_end = ('0', 'LWPOLYLINE', 90, 4, 70, 1, 10, 0, 20, 0, 10, 10, 20, 0, 42, 1, 10, 10, 20, 4, 10, 0, 20, 4)
    assert near(dxf(data=dxf_text(round_end)).area(), 40 + 2*pi, engine)
    knots = [x for k in (0, 0, 0, 1, 1, 1) for x in (40, k)]
    hill = ('0', 'SPLINE', 70, 8, 71, 2, *knots, 10, 0, 20, 0, 10, 10, 20, 10, 10, 20, 20, 0)
    assert near(dxf(data=dxf_text(hill, ('0', 'LINE', 10, 0, 20, 0, 11, 20, 21, 0))).area(), 20 * 5 * 2/3, engine)

def test_dxf2polygons_gives_points():
    for p in dxf2polygons(SLOT): assert isinstance(p, np.ndarray) and p.shape[1] == 2

def test_step(tmp_path, opencascade):
    file = tmp_path / 'parts.step'
    plate = cube(20, 10, 5) - cylinder(9, 4).move(10, 5, -1)
    bolt = cylinder(8, 3)
    parts = [('Plate é', plate, '#cc8844'), ('Bolt', bolt.move(50), None), ('Bolt', bolt.move(60), None), ('Wedge', cube(3, 3, 3).rotate(20, 30, 40).move(0, 30), '#ff0000')]
    save_step(file, parts)
    back = load_step_parts(file)
    assert [(n, c and c.lower()) for n, _, c in back] == [(n, c) for n, _, c in parts]
    for (_, a, _), (_, b, _) in zip(parts, back):
        assert b.volume() == pytest.approx(a.volume()) and np.allclose(a.manifold.box, b.manifold.box, atol=1e-6)
    # Faces have numbers, and are as good as any
    part = back[0][1]
    hole, = (d for d in part.faces.surfaces if d['kind'] == 'cylinder')
    assert hole['radius'] == pytest.approx(2) and hole['name'] == 'step.face7'
    bevel = part.chamfer(part.faces.step.face7 & part.faces.step, .5)
    assert bevel.volume() < part.volume()
    whole = load_step(file)
    assert whole.volume() == pytest.approx(sum(s.volume() for _, s, _ in parts)) and len(whole.faces.names) == 7 + 3 + 3 + 6
    # On the other engine it is a mesh, with the same names
    badcad.engine('manifold')
    flat = load_step(file)
    assert flat.engine == 'manifold' and flat.faces.names == whole.faces.names
    with pytest.raises(FileNotFoundError): load_step(tmp_path / 'none.step')
    (tmp_path / 'bad.step').write_text('hello')
    with pytest.raises(ValueError): load_step(tmp_path / 'bad.step')
