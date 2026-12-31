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
import pytest
pytest.importorskip('OCP')
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCP.GeomAbs import GeomAbs_Arc
from OCP.GProp import GProp_GProps
from OCP.IntAna import IntAna_QuadQuadGeo
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_ListOfShape
from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Cone, gp_Dir, gp_Pnt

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


@bug('a disc with a round hole has no inward offset, with any kind of join')
def test_offset_of_a_ring():
    # From radii 5 and 3 to 4.5 and 3.5. badcad offsets each outline by itself, which works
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
