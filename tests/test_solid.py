import math

import numpy as np
import pytest

from badcad import cross_section, cube, cylinder, mesh, polygons


def test_volume_and_surface_area():
    box = cube(2, 3, 4)
    assert box.volume() == pytest.approx(24, rel=1e-9, abs=1e-9)
    assert box.surface_area() == pytest.approx(2 * (6 + 8 + 12), rel=1e-9, abs=1e-9)
    assert box.volume() == box.get_volume()
    assert cylinder(h=10, r=3, fn=256).volume() == pytest.approx(math.pi * 90, rel=1e-3, abs=1e-9)


def test_slice():
    part = cube(10, 10, 10) - cylinder(h=10, r=3, fn=256)
    assert part.slice(5).area() == pytest.approx(100 - math.pi * 9 / 4, rel=1e-3, abs=1e-9)
    assert part.slice(5).area() == pytest.approx(cross_section(part, 5).area(), rel=1e-12, abs=1e-9)
    assert part.slice(20).is_empty()


def test_mesh_arrays_round_trip():
    v, t = cube(1, 2, 3).mesh_arrays()
    assert v.shape == (8, 3) and t.shape == (12, 3)
    assert mesh(v, t).volume() == pytest.approx(6, rel=1e-9, abs=1e-9)


def test_mesh_arrays_keep_64_bits():
    box = cube(1, 2, 3).move(1000.1)
    v, t = box.mesh_arrays()
    assert v.dtype == np.float64
    assert mesh(v, t).bounding_box() == box.bounding_box()


def test_mesh_takes_read_only_arrays():
    v, t = cube(1, 2, 3).mesh_arrays()
    v.flags.writeable = t.flags.writeable = False
    assert mesh(v, t).volume() == pytest.approx(6, rel=1e-9, abs=1e-9)


def test_mesh_turns_over_a_clockwise_mesh():
    v, t = cube(1, 1, 1).mesh_arrays()
    assert mesh(v, t[:, ::-1]).volume() == pytest.approx(1, rel=1e-9, abs=1e-9)
    assert mesh(v, t[:, ::-1], check=False).volume() == pytest.approx(-1, rel=1e-9, abs=1e-9)
    assert mesh(v, t, check=False).faces.names == ['mesh.side']


def test_mesh_raises_on_an_open_mesh():
    v, t = cube(1, 1, 1).mesh_arrays()
    with pytest.raises(ValueError):
        mesh(v, t[:-1])
    with pytest.raises(ValueError):
        mesh(v, t[:-1], check=False)


def test_mesh_dtype():
    v, t = cube(1, 1, 1).mesh_arrays()
    assert mesh(v, t, dtype=np.float32).volume() == pytest.approx(1, rel=1e-6, abs=1e-9)
    with pytest.raises(ValueError):
        mesh(v, t, dtype=np.int32)


def test_polygons():
    outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
    inner = [(2, 2), (8, 2), (8, 8), (2, 8)]
    assert polygons([outer, inner]).area() == pytest.approx(64, rel=1e-9, abs=1e-9)
    assert polygons([outer, inner], fill_rule='non_zero').area() == pytest.approx(100, rel=1e-9, abs=1e-9)
    with pytest.raises(ValueError):
        polygons([outer], fill_rule='odd')


def test_opencascade(opencascade):
    part = cube(10, 10, 10) - cylinder(h=10, r=3)
    assert part.slice(5).area() == pytest.approx(100 - math.pi * 9 / 4, rel=1e-9, abs=1e-9)
    assert mesh(*part.mesh_arrays()).volume() == pytest.approx(part.volume(), rel=1e-2, abs=1e-9)
