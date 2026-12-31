import sys

import numpy as np
import pytest

from badcad import Solid, cube, hull_points, sphere, square


def test_measures():
    box = cube(4, 3, 2)
    assert np.isclose(box.volume(), 24) and np.isclose(box.surface_area(), 52)
    assert box.get_volume() == box.volume() and box.get_surface_area() == box.surface_area()
    assert box.genus() == 0 and (box - cube(1, 1, 9, center=True).move(2, 1.5)).genus() == 1
    assert box.precision() > 0

def test_split():
    box, ball = cube(4, 4, 4, center=True), sphere(r=2.5, fn=32)
    inside, outside = box.split(ball)
    assert np.isclose(inside.volume(), (box & ball).volume())
    assert np.isclose(outside.volume(), (box - ball).volume())
    assert 'sphere.side' in outside.faces.names and 'cube.top' in inside.faces.names

def block(size, *at):
    return cube(size, size, size, center=True).move(*at)

def shells(solid):
    """Volumes of the closed surfaces, below 0 for the wall of an empty space"""
    return sorted(round(m.volume(), 6) for m in solid.manifold.decompose())

CRUMB = block(.05, 50)

def test_prune_keeps_empty_spaces():
    hollow = block(10) - block(4)
    for solid in (hollow, hollow + CRUMB):
        for largest_only in (False, True):
            assert shells(solid.prune(largest_only=largest_only)) == [-64, 1000]
    # several bodies, with several spaces, that touch each other or the outside
    for spaces in (block(2, -2) + block(2, 2), block(2, -1, -1) + block(2, 1, 1), block(1, 4.5, 4.5, 4.5) & block(2, 3.5, 3.5, 3.5)):
        solid = block(10) - spaces
        both = (solid + solid.move(20) + CRUMB).prune()
        assert np.isclose(both.volume(), 2 * solid.volume()) and shells(both) == sorted(2 * shells(solid))

def test_prune_drops_empty_spaces_with_their_body():
    small, big = block(3) - block(2), block(10, 20) - block(4, 20)
    assert shells((small + big).prune(20)) == [-64, 1000]
    assert shells((small + block(10, 20)).prune(20)) == [1000]
    assert (small + CRUMB).prune(20).is_empty()

def test_prune_goes_by_volume_without_empty_spaces():
    shell, solid = block(10) - block(9), block(8, 20)
    assert shell.volume() < solid.volume() < 1000
    assert shells((shell + solid).prune(largest_only=True)) == [512]
    assert shells((shell + solid).prune(300)) == [512]

def test_prune_fills_tiny_empty_spaces():
    solid = block(10) - block(4) - block(.05, 4)
    assert len(shells(solid)) == 3 and shells(solid.prune()) == [-64, 1000]
    assert shells(solid.prune(1e-6)) == shells(solid)

def test_prune_with_bodies_inside_empty_spaces():
    ball = block(2) - block(1)
    solid = block(10) - block(4) + ball
    assert shells((solid + CRUMB).prune()) == [-64, -1, 8, 1000]
    assert shells(solid.prune(7.5)) == [-64, 1000]
    assert shells(solid.prune(largest_only=True)) == [-64, 1000]
    # the body inside can be the bigger one
    skin = block(10) - block(9.99) + (block(9) - block(3))
    assert shells(skin.prune(10)) == shells(skin.prune(largest_only=True)) == [-27, 729]

def test_prune_finds_the_body_around_an_empty_space():
    """And not one that is beside it, with a bounding box around it"""
    cage = block(20) - cube(19, 19, 30, center=True)
    hollow = block(10) - block(4)
    assert hollow.volume() > cage.volume() > 64
    solid = (cage + hollow).rotate(10, 20, 30)
    assert shells(solid.prune(800)) == [-64, 1000]
    assert shells(solid.prune(largest_only=True)) == [-64, 1000]
    # the body around it can also be the one that goes
    hollow = block(10) - block(9)
    cage = block(30) - cube(20, 20, 40, center=True)
    assert shells((cage + hollow).prune(300)) == [15000]

def test_prune_keeps_names_and_properties():
    box, hole = block(10).named('box'), block(4).named('hole')
    solid = (box - hole + CRUMB.named('crumb')).prune()
    assert solid.faces.names == (box - hole).faces.names
    assert np.allclose(solid.faces.hole.top.triangles[..., 2], 2)
    assert len(solid.edges(box.faces.box.top & box.faces.box.left)) == 1
    assert np.isclose((solid - block(2, 5)).volume(), 932)
    curved = (box - hole).rotate(10, 20, 30).calculate_curvature(0, 1) + CRUMB
    assert curved.prune().num_prop() == curved.num_prop() and np.isclose(curved.prune().volume(), 936)

def test_prune_without_empty_spaces():
    assert Solid().prune().is_empty() and Solid().prune(largest_only=True).is_empty()
    assert CRUMB.prune().is_empty()
    solid = block(3) + block(2, 20) + CRUMB
    assert shells(solid.prune()) == [8, 27] and shells(solid.prune(largest_only=True)) == [27]

def test_hull_points():
    corners = np.array(np.meshgrid([0, 1], [0, 2], [0, 3])).reshape(3, -1).T
    solid = hull_points(corners)
    assert isinstance(solid, Solid) and np.isclose(solid.volume(), 6) and solid.faces.names == ['hull.side']

def test_repr():
    assert repr(cube(40, 30, 20)) == 'Solid(x 0..40, y 0..30, z 0..20, volume 24000, 12 triangles)'
    assert repr(square(3, 1, center=True)) == 'Shape(x -1.5..1.5, y -0.5..0.5, area 3)'
    assert repr(cube() - cube()) == 'Solid(empty)' and repr(square() - square()) == 'Shape(empty)'

def test_scripts_do_not_load_jupyter(monkeypatch):
    # Collection already imported badcad, and pytest plugins may have loaded Jupyter.
    jupyter = {'pythreejs', 'ipywidgets', 'IPython'}
    packages = jupyter | {'badcad'}
    for name in list(sys.modules):
        if name.partition('.')[0] in packages:
            monkeypatch.delitem(sys.modules, name)

    import badcad

    badcad.cube().stl()
    assert jupyter.isdisjoint(sys.modules)


@pytest.mark.parametrize('make_shape', [cube, square])
def test_preview_without_pythreejs(monkeypatch, make_shape):
    monkeypatch.setitem(sys.modules, 'pythreejs', None)
    bundle = make_shape()._repr_mimebundle_()
    assert set(bundle) == {'text/plain'}
    assert 'pip install pythreejs' in bundle['text/plain']
    if make_shape is cube:
        assert 'volume 1, 12 triangles)' in bundle['text/plain']


@pytest.mark.parametrize('make_shape', [cube, square])
def test_preview_widget(make_shape):
    pytest.importorskip('pythreejs')
    bundle = make_shape()._repr_mimebundle_()
    assert 'application/vnd.jupyter.widget-view+json' in bundle
