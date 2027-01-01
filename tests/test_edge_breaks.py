"""Shapes that broke `fillet` or `chamfer` in the audit of c6f72e8. Both are run on all of them."""
import numpy as np
import pytest

from badcad import cube, cylinder, names

from .fillet_helpers import volume
from .joints import joint
from .test_random_joints import SEEDS

both = pytest.mark.parametrize('how', ['fillet', 'chamfer'])


def pieces(solid): return len(solid.manifold.decompose())

def straight_estimate(part, query, r, how):
    """What the edges would add or remove if their corners did not matter"""
    s = names.Surfaces(part.manifold, part.names)
    mask, _ = names.edge_sizes(query, s, part, r, how)
    start, end, _, left, right, _ = s.half_edges
    h = np.flatnonzero(mask)
    ends = np.sort(np.c_[start[h], end[h]], axis=1)
    h = h[np.unique(ends, axis=0, return_index=True)[1]]    # each edge once
    length = np.linalg.norm(s.verts[end[h]] - s.verts[start[h]], axis=1)
    bend = np.arccos(np.clip((s.normals[left[h]]*s.normals[right[h]]).sum(1), -1, 1))
    area = np.sin(bend)/2 if how == 'chamfer' else np.tan(bend/2) - bend/2
    return float(length @ area)*r*r


@both
@pytest.mark.parametrize('lean', [0, 30, 45])
def test_hole_through_a_rod(how, lean):
    """It leaves dozens of loose crumbs at the mouths of the hole"""
    rod = cylinder(d=20, h=50, center=True)
    hole = cylinder(d=12, h=60, center=True).rotate(y=90 - lean)
    new = getattr(rod - hole, how)(rod.faces.side & hole.faces.side, 1)
    assert pieces(new) == 1

@both
@pytest.mark.parametrize('wide', [8, 15])
def test_inside_edges_of_an_arm_against_a_post(how, wide):
    """Where the arm is wider than the post, the edges were left sharp without a word"""
    post = cube(10, 10, 30, center=True)
    arm = cube(15, wide, 10, center=True).move(x=-12.5)
    part, seam = post + arm, post.faces & arm.faces
    added = volume(getattr(part, how)(seam, 1)) - volume(part)
    assert .8 < added/straight_estimate(part, seam, 1, how) < 1.2

@pytest.mark.parametrize('how, want', [('chamfer', 12.5), ('fillet', 5.55)])
def test_an_arm_that_sticks_out_by_less_than_the_radius(how, want):
    """Above and below, the seam is whole. At the sides the arm has only a quarter of the room. The fillet's volume is
    what a ball of this radius can't reach, measured on a grid"""
    post = cube(10, 10, 30, center=True)
    arm = cube(15, 10.5, 10, center=True).move(x=-12.5)
    part = post + arm
    added = volume(getattr(part, how)(post.faces & arm.faces, 1)) - volume(part)
    assert abs(added - want) < .1*want

@both
def test_all_edges_of_an_arm_flush_with_the_back_of_a_post(how):
    post, arm = cube(10, 10, 30), cube(15, 15, 10).move(-15, -5, 10)
    part = post + arm
    new = getattr(part, how)(part.faces.sharp(), 1)
    inside = straight_estimate(part, post.faces & arm.faces, 1, how)
    # the corners take some of it, but not most
    assert (new.manifold - part.manifold).volume() > .5*inside

@pytest.mark.xfail(strict=True, raises=AssertionError, reason='the foot hangs over the rounded rim')
@both
def test_foot_and_rim_on_a_narrow_ledge(how):
    """Where the two overlap, a slit was left between them"""
    part = cube(40, 30, 20) + cube(20, 14, 10).move(10, 3, 20)
    new = getattr(part, how)(part.faces.sharp(), 2)
    for y in np.arange(.5, 3, .25):
        up = np.array([new.contains((20., float(y), float(z))) for z in np.arange(17, 23, .01)])
        assert (np.diff(up.astype(int)) == 1).sum() == 0, f'a slit at y={y}'

@pytest.mark.parametrize('seed', [pytest.param(s, marks=pytest.mark.xfail(
    strict=True, raises=names.FilletError, reason='nothing is left of the chamfer')) if s == 54 else s for s in SEEDS])
def test_chamfer_of_a_joint(seed):
    """The joints that the fillets are tested on"""
    part, edges, r = joint(seed)
    new = part.chamfer(edges, r)
    assert pieces(new) == 1 and new.manifold.genus() == part.manifold.genus()
    assert volume(part - new) < 1e-3*r**3
    assert .7 < (volume(new) - volume(part))/straight_estimate(part, edges, r, 'chamfer') < 1.4
