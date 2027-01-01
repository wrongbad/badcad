import numpy as np
import pytest

from badcad import cube, names


@pytest.mark.parametrize(
    'rotation, translation',
    [((0, 0, 0), (0, 0, 0)), ((10, 20, 30), (3, .1, -2))],
    ids=['axis-aligned', 'rotated-and-translated'],
)
def test_cross_fillet_rounds_all_junction_rays(rotation, translation):
    arm = cube(36, 8, 8, center=True)
    cross = arm + arm.rotate(z=90) + arm.rotate(y=90)
    part = cross.rotate(*rotation).move(*translation)
    radius = .7
    sharp = 40
    edges = part.faces.sharp(sharp)
    rounded = part.fillet(edges, radius, sharp=sharp, fn=32)
    surface = names.Surfaces(rounded.manifold, rounded.names)

    start, end, twin, _, _, paired = surface.half_edges
    assert np.all(paired)
    assert np.array_equal(twin[twin], np.arange(len(twin)))
    assert np.isfinite(surface.verts).all()
    a, b, c = np.moveaxis(surface.verts[surface.tris], 1, 0)
    assert np.all(np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0)
    assert len(rounded.manifold.decompose()) == 1
    assert rounded.manifold.genus() == part.manifold.genus()
    assert set(rounded.faces.names) == {*part.faces.names, 'fillet.side'}

    # Every edge was selected. Even a shifted or fragmented remnant of a
    # sharp junction must fail. Allow one and a half circular sample steps.
    assert surface.bends.min() > np.cos(1.5 * 2*np.pi / 32)
