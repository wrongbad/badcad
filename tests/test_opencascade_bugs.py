"""Bugs in OpenCascade itself, found with 7.9.3, in plain OCP calls so that they can be reported as they are.

Each test says what the right answer is, so it fails for as long as the bug is there. They are skipped. To see 
which ones a newer OpenCascade has fixed:

    OCC_BUGS=1 pytest tests/test_opencascade_bugs.py

A test that passes then can go, together with what badcad/engines/opencascade.py does about it.
"""
import math
import os
import subprocess
import sys
import time
import numpy as np
import pytest
pytest.importorskip('OCP')
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.GeomAbs import GeomAbs_Arc, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.IntAna import IntAna_QuadQuadGeo
from OCP.TColgp import TColgp_HArray1OfPnt
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape
from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Cone, gp_Dir, gp_Pnt, gp_Vec

def bug(why):
    return pytest.mark.skipif(not os.environ.get('OCC_BUGS'), reason=f'OpenCascade bug: {why}')

def volume(shape):
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    return p.Mass()

def leaning(make, lean, x, *sizes, tall):
    """A round solid through (x, 0, 0), leaning by an angle in radians"""
    s, c = math.sin(lean), math.cos(lean)
    return make(gp_Ax2(gp_Pnt(x - s*tall/2, 0, -c*tall/2), gp_Dir(s, 0, c)), *sizes, tall).Shape()


@bug('a boolean of two overlapping cylinders is wrong if they are off parallel by a hair, and passes as valid')
@pytest.mark.parametrize('lean, x', [(1e-6, 6), (1e-6, 3), (1e-6, .5)])
def test_nearly_parallel_cylinders(lean, x):
    # A lean this small moves nothing by more than 0.00002 mm, so the answer is that of parallel ones.
    # Instead, it gives all of the first cylinder (2545 mm3), or nothing at all.
    # badcad warns with NearlyParallel
    def common(lean):
        shape = BRepAlgoAPI_Common(leaning(BRepPrimAPI_MakeCylinder, 0, 0, 4.5, tall=40), leaning(BRepPrimAPI_MakeCylinder, lean, x, 4.5, tall=40)).Shape()
        assert BRepCheck_Analyzer(shape).IsValid()
        return volume(shape)
    assert common(lean) == pytest.approx(common(0), rel=1e-3)

@bug('the same with cones')
@pytest.mark.parametrize('lean, x', [(1e-6, .5), (3e-5, 6)])
def test_nearly_parallel_cones(lean, x):
    def common(lean):
        return volume(BRepAlgoAPI_Common(leaning(BRepPrimAPI_MakeCone, 0, 0, 6, 2, tall=20), leaning(BRepPrimAPI_MakeCone, lean, x, 6, 2, tall=20)).Shape())
    assert common(lean) == pytest.approx(common(0), rel=1e-3)


# Two cones in one place, but for the last digit. A solid and its own mirror image can end up like this
CONES = [(-84.0142592482723, -657.0218, 31.9205811775911), (-84.01425924827231, -657.0218, 31.920581177591114)]

@bug('intersecting two cones that are 2e-14 mm apart throws "gp_Dir() - input vector has zero norm"')
def test_cones_in_one_place():
    a, b = (gp_Cone(gp_Ax3(gp_Pnt(*p), gp_Dir(0, -1, 0)), .7, 2.0) for p in CONES)
    IntAna_QuadQuadGeo(a, b, 1e-7)

@bug('that error, inside a boolean, ends the process on macOS x86_64 instead of reaching Python')
def test_cones_in_one_place_crash():
    # In a process of its own, which ends without a crash report
    run = subprocess.run([sys.executable, '-c', f'''
import ctypes
libc = ctypes.CDLL(None)
libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
for n in (6, 10, 11): libc.signal(n, ctypes.cast(libc._exit, ctypes.c_void_p))
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
a, b = (BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*p), gp_Dir(0, -1, 0)), 2.0, 4.0, 2.5).Shape() for p in {CONES})
BRepAlgoAPI_Common(a, b)
'''])
    assert run.returncode == 0


def parts(shape, kind):
    found = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, found)
    return [found.FindKey(i) for i in range(1, found.Extent() + 1)]

@bug('a fillet is done, but the solid is not valid')
@pytest.mark.parametrize('boolean, radius, x, y, lean, r', [
    (BRepAlgoAPI_Fuse, 6, 7, 1, -5, 1),
    (BRepAlgoAPI_Fuse, 2, 5, 4, 20, 1),
    (BRepAlgoAPI_Cut, 6, -7, 2, 20, 2),
], ids=['not closed', 'edges cross just before they meet', 'a face looks the wrong way'])
def test_fillet_is_valid(boolean, radius, x, y, lean, r):
    # A leaning post or hole in a block, with a fillet where it meets the top. The first loses 770 mm3, where it should 
    # add some. In the others only a detail is wrong. badcad checks all fillets, and raises a FilletError for these
    lean = math.radians(lean)
    axis = gp_Ax2(gp_Pnt(x, y, 0), gp_Dir(math.sin(lean), 0, math.cos(lean)))
    block = boolean(BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, -10), 20.0, 20.0, 20.0).Shape(), BRepPrimAPI_MakeCylinder(axis, radius, 30.0).Shape()).Shape()
    assert BRepCheck_Analyzer(block).IsValid()
    surfaces = [(BRepAdaptor_Surface(TopoDS.Face_s(f)), parts(f, TopAbs_EDGE)) for f in parts(block, TopAbs_FACE)]
    top = [e for s, edges in surfaces if s.GetType() == GeomAbs_Plane and s.Plane().Location().Z() == 10 for e in edges]
    side = [e for s, edges in surfaces if s.GetType() != GeomAbs_Plane for e in edges]
    fillet = BRepFilletAPI_MakeFillet(block)
    for e in top:
        if any(e.IsSame(o) for o in side) and not fillet.Contour(TopoDS.Edge_s(e)): fillet.Add(r, TopoDS.Edge_s(e))
    fillet.Build()
    assert fillet.IsDone() and BRepCheck_Analyzer(fillet.Shape()).IsValid()


@bug('the volume inside a spline with many points is off by 9%, when asked for a precision of 1e-7')
def test_volume_of_a_spline_prism():
    # With no precision asked for, it is off by 4%. badcad uses VolumePropertiesGK, which gets it right
    t = np.linspace(0, 2 * np.pi, 54, endpoint=False)
    r = 100 + 15 * np.sin(5 * t) + 6 * np.sin(11 * t)
    points = TColgp_HArray1OfPnt(1, len(t))
    for i, (x, y) in enumerate(zip(r * np.cos(t), r * np.sin(t)), 1): points.SetValue(i, gp_Pnt(x, y, 0))
    spline = GeomAPI_Interpolate(points, True, 1e-7)
    spline.Perform()
    curve = spline.Curve()
    x, y = np.array([curve.Value(u).Coord()[:2] for u in np.linspace(curve.FirstParameter(), curve.LastParameter(), 20000, endpoint=False)]).T
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(curve).Edge()).Wire(), True).Face()
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 100)).Shape(), p, 1e-7, False, False)
    assert p.Mass() == pytest.approx(100 * area, rel=1e-4)


@bug('a disc with a round hole has no inward offset, with any kind of join')
def test_offset_of_a_ring():
    # From radii 5 and 3 to 4.5 and 3.5. badcad has an offset of its own
    def circle(r): return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), r)).Edge()).Wire()
    ring = BRepBuilderAPI_MakeFace(circle(5.0))
    ring.Add(TopoDS.Wire_s(circle(3.0).Reversed()))
    offset = BRepOffsetAPI_MakeOffset(ring.Face(), GeomAbs_Arc, False)
    offset.Perform(-0.5, 0.0)
    assert offset.IsDone()

@bug('in the Python bindings, list() of a list of shapes takes about 20 ms, and more with more of OCP loaded')
def test_list_of_shapes_is_slow():
    # badcad empties a copy with First() and RemoveFirst(), which takes about 0.01 ms
    shapes = TopTools_ListOfShape()
    shapes.Append(BRepPrimAPI_MakeBox(1.0, 1.0, 1.0).Shape())
    start = time.perf_counter()
    for _ in range(20): list(shapes)
    assert (time.perf_counter() - start) / 20 < 1e-3
