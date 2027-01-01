"""Exact bodies, on OpenCascade. A cylinder is one round face, and its rim one circle.

Body and Region have the methods of Manifold and CrossSection that badcad uses. Nothing
here makes triangles, except meshed() and to_polygons(), for those who ask. What has no
exact form raises an EngineError.

Each face of a Body has a label: the original that it came from, the transform of that
original, and which of its faces it was. OpenCascade tells which new faces each old one
turned into, so the labels follow the faces through every boolean and fillet.
"""
from functools import cached_property
from math import acos, atan2, cos, degrees, pi, sin, tan
import sys
import warnings
import numpy as np
from manifold3d import Error, FillRule, JoinType, Manifold, Mesh64, OpType
from OCP import GeomAbs, TopAbs
from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import BOPAlgo_Tools
from OCP.BOPTools import BOPTools_AlgoTools3D
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (BRepBuilderAPI_Copy, BRepBuilderAPI_GTransform, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Sewing, BRepBuilderAPI_Transform)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset, BRepOffsetAPI_MakePipeShell, BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol, BRepPrimAPI_MakeSphere)
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GC import GC_MakeArcOfCircle
from OCP.GProp import GProp_GProps
from OCP.Geom import Geom_BSplineCurve, Geom_CylindricalSurface
from OCP.Geom2d import Geom2d_Line
from OCP.IntTools import IntTools_Context
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TColgp import TColgp_Array1OfPnt
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape, TopTools_ListOfShape
from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Dir2d, gp_Elips, gp_GTrsf, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from . import EngineError
from .manifold import flats
from ..path import Arc, Curve, Helix

NAME = 'opencascade'

FUZZ = 1e-5         # mm. Booleans join faces and edges that are this close
NEARLY = 1e-8, 2e-3 # radians. See _warn_nearly_parallel
ROUNDED = 3e-6      # how far a matrix may be off a true rotation, as when it was written with 6 decimals
ARCS = 0.01         # radians. How far arcs may turn away from a free curve, for offset()
CHORD, TURN = 0.005, 0.1    # mm and radians: how far flats may be off, when something asks for a mesh

STILL = np.eye(4, 3)
CUT = Manifold.reserve_ids(1)   # an original that is in no table, which makes it 'cut.face'


class NearlyParallel(UserWarning):
    """OpenCascade may have given a wrong shape here"""

class Unsupported(EngineError, AttributeError):
    """This has no exact form"""

def _no(what):
    return Unsupported(f'the opencascade engine has no exact {what}. Try solid.meshed(), or badcad.engine("manifold")')


# Small helpers

def _map(shape, kind):
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, m)
    return m

def _all(shape, kind, cast):
    m = _map(shape, kind)
    return [cast(m.FindKey(i)) for i in range(1, m.Extent() + 1)]

def _faces(shape): return _all(shape, TopAbs.TopAbs_FACE, TopoDS.Face_s)
def _solids(shape): return _all(shape, TopAbs.TopAbs_SOLID, TopoDS.Solid_s)
def _wires(shape): return _all(shape, TopAbs.TopAbs_WIRE, TopoDS.Wire_s)

def _explore(shape, kind):
    """As they are used, so an edge between two faces comes twice"""
    x = TopExp_Explorer(shape, kind)
    while x.More():
        yield x.Current()
        x.Next()

def _compound(shapes):
    out, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(out)
    for s in shapes: b.Add(out, s)
    return out

def _list(shapes):
    out = TopTools_ListOfShape()
    for s in shapes: out.Append(s)
    return out

def _items(shapes):
    """A python list. list(shapes) works too, but takes 20 ms each time"""
    out, rest = [], TopTools_ListOfShape(shapes)
    while rest.Size():
        out.append(rest.First())
        rest.RemoveFirst()
    return out

def _box(shape):
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    if b.IsVoid(): return (0.0,) * 6
    b.SetGap(0)
    return b.Get()

def _apart(a, b, room=1e-3):
    return any(a[i] > b[i+3] + room or b[i] > a[i+3] + room for i in range(3))

def _measure(how, shape):
    p = GProp_GProps()
    how(shape, p)
    return p

# Without a precision, both can be off by some percent where free curves have many knots
def _volume(shape): return _measure(lambda s, p: BRepGProp.VolumePropertiesGK_s(s, p, 1e-7, False, True), shape).Mass()
def _area(shape): return _measure(lambda s, p: BRepGProp.SurfaceProperties_s(s, p, 1e-7, False), shape).Mass()

def _valid(shape): return all(BRepCheck_Analyzer(s).IsValid() for s in _solids(shape))

def _at(p): return np.array((p.X(), p.Y(), p.Z()))

def _transform(shape, m):
    """The shape after a 3x4 matrix"""
    m = np.asarray(m, float)
    turn = m[:, :3]
    size = abs(np.linalg.det(turn)) ** (1/3)
    if size == 0: return _compound([])
    off = np.abs(turn @ turn.T / size**2 - np.eye(3)).max()
    if off < ROUNDED:
        if off > 1e-9:  # the nearest true rotation. Any other matrix turns all faces into free surfaces
            u, _, v = np.linalg.svd(turn)
            if abs(size - 1) < ROUNDED: size = 1
            turn = size * u @ v
            m = np.column_stack((turn, m[:, 3]))
        t = gp_Trsf()
        t.SetValues(*m.ravel().tolist())
        if np.linalg.det(turn) > 0 and abs(size - 1) < 1e-9: # the same shape in another place
            return shape.Moved(TopLoc_Location(t))
        return BRepBuilderAPI_Transform(shape, t, True).Shape()
    t = gp_GTrsf()
    for i in range(3):
        for j in range(4): t.SetValue(i + 1, j + 1, float(m[i, j]))
    return BRepBuilderAPI_GTransform(shape, t, True).Shape()

def _combine(shapes, op, fuzz=FUZZ):
    """The boolean of the first shape with the rest, all at once"""
    api = {OpType.Add: BRepAlgoAPI_Fuse, OpType.Subtract: BRepAlgoAPI_Cut, OpType.Intersect: BRepAlgoAPI_Common}[op]()
    api.SetArguments(_list(shapes[:1]))
    api.SetTools(_list(shapes[1:]))
    api.SetNonDestructive(True)     # the inputs may be used again
    api.SetFuzzyValue(fuzz)
    api.Build()
    if not api.IsDone() or api.Shape().IsNull(): raise EngineError('opencascade could not combine these shapes')
    return api

def _curve(edge):
    """What an edge is: ('line',), ('circle', center, axis, radius) or ('curve',)"""
    c = BRepAdaptor_Curve(edge)
    if c.GetType() == GeomAbs.GeomAbs_Line: return ('line',)
    if c.GetType() == GeomAbs.GeomAbs_Circle:
        k = c.Circle()
        return 'circle', _at(k.Location()), _at(k.Axis().Direction()), k.Radius()
    return ('curve',)


# Solids

class Body:
    engine = None   # this module, set below

    def __init__(self, shape=None, labels=(), own=()):
        self.shape = _compound([]) if shape is None else shape
        self.labels = labels    # (original id, transform, face of the original), for each face
        self.own = own          # the names of its faces, if this is an original itself
        if len(labels) != self.faces.Extent(): raise EngineError(f'{self.faces.Extent()} faces, but {len(labels)} labels')

    @cached_property
    def faces(self): return _map(self.shape, TopAbs.TopAbs_FACE)
    @cached_property
    def edges(self): return _map(self.shape, TopAbs.TopAbs_EDGE)
    @cached_property
    def vertices(self): return _map(self.shape, TopAbs.TopAbs_VERTEX)
    @cached_property
    def solids(self): return _solids(self.shape)
    @cached_property
    def box(self): return _box(self.shape)

    @cached_property
    def axes(self):
        """(direction, a point, largest radius) of each cylinder and cone"""
        out = {}
        for i in range(self.faces.Extent()):
            s = BRepAdaptor_Surface(self.face(i))
            if s.GetType() not in (GeomAbs.GeomAbs_Cylinder, GeomAbs.GeomAbs_Cone): continue
            g = s.Cylinder() if s.GetType() == GeomAbs.GeomAbs_Cylinder else s.Cone()
            d, o = _at(g.Axis().Direction()), _at(g.Location())
            r = max(np.linalg.norm(np.cross(_at(s.Value(0, v)) - o, d)) for v in (s.FirstVParameter(), s.LastVParameter()))
            key = tuple(np.round((*d, *o), 9))
            out[key] = d, o, max(r, out[key][2] if key in out else 0)
        return [np.array(x) for x in zip(*out.values())] if out else None

    def face(self, i): return TopoDS.Face_s(self.faces.FindKey(i + 1))
    def edge(self, i): return TopoDS.Edge_s(self.edges.FindKey(i + 1))

    def __getattr__(self, name):
        if name[0] == '_': raise AttributeError(name)
        raise _no(f'{name}()')

    def status(self): return Error.NoError
    def is_empty(self): return not self.labels
    def volume(self): return self._volume
    @cached_property
    def _volume(self): return _volume(self.shape) if self.labels else 0.0
    def surface_area(self): return _area(self.shape) if self.labels else 0.0
    def bounding_box(self): return self.box
    def get_tolerance(self): return FUZZ

    def genus(self):
        edges = sum(not BRep_Tool.Degenerated_s(self.edge(i)) for i in range(self.edges.Extent()))
        loops = sum(sum(1 for _ in _explore(self.face(i), TopAbs.TopAbs_WIRE)) - 1 for i in range(self.faces.Extent()))
        return 1 - (self.vertices.Extent() - edges + self.faces.Extent() - loops) // 2

    # labels
    def original_id(self):
        ids = {id for id, _, _ in self.labels}
        return ids.pop() if len(ids) == 1 else -1

    def as_original(self): return _new(self.shape)
    def simplify(self): return _merge_same(self) if self.labels else self

    def placed(self):
        """(original id, transform) of each original that has faces here"""
        return list({(id, t.tobytes()): (id, t) for id, t, _ in self.labels}.values())

    def renewed(self, group):
        """The same shape, where each group of faces is a new original"""
        base = Manifold.reserve_ids(int(max(group)) + 1)
        return Body(self.shape, [(base + int(g), STILL, k) for g, (_, _, k) in zip(group, self.labels)]), base

    # moves
    def transform(self, m):
        m = np.asarray(m, float)[:3]
        shape = _transform(self.shape, m)
        if not self.labels or not np.linalg.det(m[:, :3]): return Body()
        if np.linalg.det(m[:, :3]) < 0 and _volume(shape) < 0: shape = shape.Reversed()
        moved = {}
        def then(t):    # as names._then: rows [x, y, z, 1] times a (4, 3) matrix
            key = t.tobytes()
            if key not in moved:
                moved[key] = t @ m[:, :3].T
                moved[key][3] += m[:, 3]
            return moved[key]
        return Body(shape, [(id, then(t), k) for id, t, k in self.labels])

    def _linear(self, m): return self.transform(np.column_stack((m[:3].T, np.zeros(3))))
    def translate(self, v): return self.transform(np.column_stack((np.eye(3), v)))
    def rotate(self, v):
        from ..names import rotation
        return self._linear(rotation(*v))
    def mirror(self, v):
        from ..names import mirroring
        return self._linear(mirroring(*v))
    def scale(self, v): return self.transform(np.column_stack((np.diag(v), np.zeros(3))))

    # booleans
    def __add__(self, other): return boolean([self, other], OpType.Add)
    def __sub__(self, other): return boolean([self, other], OpType.Subtract)
    def __xor__(self, other): return boolean([self, other], OpType.Intersect)
    def split(self, other): return self ^ other, self - other

    def _half(self, normal, offset):
        """A block that covers all of this body with x @ normal < offset"""
        n = np.array(normal, float)
        size = np.linalg.norm(n)
        n, offset = n / size, offset / size
        lo, hi = np.array(self.box).reshape(2, 3)
        mid, reach = (lo + hi) / 2, np.linalg.norm(hi - lo) + 10
        o = mid - n * (mid @ n - offset)
        ax = gp_Ax2(gp_Pnt(*o), gp_Dir(*-n))
        o = o - reach * (_at(ax.XDirection()) + _at(ax.YDirection()))
        deep = max(offset - (mid @ n - reach), 1)
        shape = BRepPrimAPI_MakeBox(gp_Ax2(gp_Pnt(*o), ax.Direction(), ax.XDirection()), 2 * reach, 2 * reach, deep).Shape()
        return Body(shape, [(CUT, STILL, 0)] * 6)

    def trim_by_plane(self, normal, offset):
        return self if self.is_empty() else self - self._half(normal, offset)

    def split_by_plane(self, normal, offset):
        half = self._half(normal, offset)
        return self - half, self ^ half

    def slice(self, z):
        if self.is_empty(): return Region()
        x0, y0, _, x1, y1, _ = self.box
        plane = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), x0 - 1, x1 + 1, y0 - 1, y1 + 1).Shape()
        return Region(_transform(_combine([plane, self.shape], OpType.Intersect).Shape(), np.column_stack((np.eye(3), (0, 0, -z)))))

    def _pick(self, solids):
        """Some of its solids, with their labels"""
        shape = _compound(solids)
        return Body(shape, [self.labels[self.faces.FindIndex(f) - 1] for f in _faces(shape)])

    def decompose(self):
        """Its solids. As with manifold, a closed empty space inside one is a piece of its own, with a negative volume"""
        out = []
        for s in self.solids:
            shells = _all(s, TopAbs.TopAbs_SHELL, TopoDS.Shell_s)
            if len(shells) == 1:
                out.append(self._pick([s]))
                continue
            for shell in shells: out.append(self._pick([BRepBuilderAPI_MakeSolid(shell).Solid()]))
        return out

    # measures
    def min_gap(self, other, search_length):
        d = BRepExtrema_DistShapeShape(self.shape, other.shape)
        return min(d.Value(), search_length)

    def contains(self, p):
        return any(BRepClass3d_SolidClassifier(s, gp_Pnt(*map(float, p)), 1e-7).State() == TopAbs.TopAbs_IN for s in self.solids)

    def is_valid(self):
        from OCP.BRepCheck import BRepCheck_Analyzer
        return BRepCheck_Analyzer(self.shape).IsValid()


def _new(shape, own=None):
    """A new original"""
    n = _map(shape, TopAbs.TopAbs_FACE).Extent()
    id = Manifold.reserve_ids(1)
    return Body(shape, [(id, STILL, k) for k in range(n)], own or ('side',) * n)

def _own(shape, **ends):
    """A new original, where some faces have names of their own"""
    return _new(shape, tuple(next((name for name, faces in ends.items() if any(f.IsSame(g) for g in _faces(faces))), 'side') for f in _faces(shape)))

def _normal(face, edge=None, t=None):
    """Which way a face looks, in its middle or beside a point of an edge"""
    s = BRepAdaptor_Surface(face)
    if edge is None:
        u, v = (s.FirstUParameter() + s.LastUParameter()) / 2, (s.FirstVParameter() + s.LastVParameter()) / 2
    else:
        c = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        p = c.Value(t)
        u, v = p.X(), p.Y()
    props = BRepLProp_SLProps(s, u, v, 1, 1e-9)
    if not props.IsNormalDefined(): return np.zeros(3)
    n = props.Normal()
    return np.array((n.X(), n.Y(), n.Z())) * (-1 if face.Orientation() == TopAbs.TopAbs_REVERSED else 1)

def empty(): return Body()

def cube(x, y, z, center=False):
    if min(x, y, z) <= 0: return Body()
    shape = BRepPrimAPI_MakeBox(gp_Pnt(*((-x/2, -y/2, -z/2) if center else (0, 0, 0))), float(x), float(y), float(z)).Shape()
    names = (('left', 'right'), ('front', 'back'), ('bottom', 'top'))
    def name(n):
        i = int(np.argmax(np.abs(n)))
        return names[i][int(n[i] > 0)]
    return _new(shape, tuple(name(_normal(f)) for f in _faces(shape)))

def _ends(shape):
    """Names the flat faces at the lowest and the highest z"""
    _, _, lo, _, _, hi = _box(shape)
    def name(f):
        n, s = _normal(f), BRepAdaptor_Surface(f)
        if s.GetType() != GeomAbs.GeomAbs_Plane or abs(n[2]) < 1 - 1e-9: return 'side'
        z = s.Plane().Location().Z()
        return 'bottom' if n[2] < 0 and abs(z - lo) < 1e-6 else 'top' if n[2] > 0 and abs(z - hi) < 1e-6 else 'side'
    return _new(shape, tuple(map(name, _faces(shape))))

def conic(h, r1, r2, center=False, fn=0, outer=False):
    if h <= 0 or max(r1, r2) <= 0: raise ValueError('a cylinder needs a height and a radius over 0')
    ax = gp_Ax2(gp_Pnt(0, 0, -h/2 if center else 0), gp_Dir(0, 0, 1))
    make = BRepPrimAPI_MakeCylinder(ax, float(r1), float(h)) if abs(r1 - r2) < 1e-9 else BRepPrimAPI_MakeCone(ax, float(r1), float(r2), float(h))
    return _ends(make.Shape())

def sphere(r, fn=0):
    if r <= 0: raise ValueError('a sphere needs a radius over 0')
    return _new(BRepPrimAPI_MakeSphere(float(r)).Shape())

def boolean(bodies, op):
    first, *rest = bodies
    if op == OpType.Intersect:
        for b in rest:
            if _apart(first.box, b.box): return Body()
            first = _boolean([first, b], op)
        return first
    if op == OpType.Subtract:
        rest = [b for b in rest if b.labels and not _apart(first.box, b.box)]
        return _boolean([first, *rest], op) if rest and first.labels else first
    full = [b for b in bodies if b.labels]
    return _boolean(full, op) if len(full) > 1 else full[0] if full else Body()

def _warn_nearly_parallel(bodies):
    """OpenCascade 7.9 can miss where two round faces cross, if their axes are off parallel by about 1e-7 to 1e-3 
    radians. It then gives a wrong solid that passes as valid. There is no cure here, but it should not be silent"""
    for i, a in enumerate(bodies):
        for b in bodies[i+1:]:
            if a.axes is None or b.axes is None or _apart(a.box, b.box): continue
            (d1, o1, r1), (d2, o2, r2) = a.axes, b.axes
            off = np.linalg.norm(np.cross(d1[:, None], d2[None]), axis=2)
            beside = np.linalg.norm(np.cross(o2[None] - o1[:, None], d1[:, None]), axis=2)
            hit = (off > NEARLY[0]) & (off < NEARLY[1]) & (beside < r1[:, None] + r2[None] + 0.1)
            if hit.any():
                k = tuple(np.argwhere(hit)[0])
                warnings.warn(f'two round faces near {tuple(np.round(o1[k[0]], 2).tolist())} are {degrees(off[k]):.2g} degrees off parallel. '
                    'OpenCascade can get that wrong without an error. Make them parallel, or compare the volume with the manifold engine', NearlyParallel, stacklevel=2)
                return

def _boolean(bodies, op):
    if not all(b.labels for b in bodies): return Body()
    _warn_nearly_parallel(bodies)
    api = _combine([b.shape for b in bodies], op)
    shape = _compound(_solids(api.Shape()))
    out = Body(shape, _follow(shape, api, bodies))
    if _lost(out, bodies, op):
        raise EngineError('opencascade lost a part of these solids. Where they only touch along a curved face, let them overlap a little. Or try solid.meshed()')
    return out

def _lost(out, bodies, op, room=1e-3):
    """OpenCascade can drop a solid, or all of them, and report no error. These signs of it are quick to check"""
    first, *rest = bodies
    lo, hi = zip(*(np.array(b.box).reshape(2, 3) for b in (rest if op == OpType.Subtract else bodies)))
    lo, hi = np.min(lo, 0), np.max(hi, 0)
    if op == OpType.Add:    # it has to reach as far as they did
        box = np.array(out.box).reshape(2, 3)
        return not out.labels or (box[0] > lo + room).any() or (box[1] < hi - room).any()
    if op == OpType.Subtract and not out.labels:    # then the cutters have to cover it
        box = np.array(first.box).reshape(2, 3)
        return (box[0] < lo - room).any() or (box[1] > hi + room).any() or first.volume() > sum(b.volume() for b in rest) * (1 + 1e-6)
    return False

def _follow(shape, api, bodies, new=None):
    """The labels of a result's faces"""
    faces = _map(shape, TopAbs.TopAbs_FACE)
    labels = [None] * faces.Extent()
    for b in bodies:
        for i, label in enumerate(b.labels):
            f = b.faces.FindKey(i + 1)
            for g in _items(api.Modified(f)) or ([] if api.IsDeleted(f) else [f]):
                j = faces.FindIndex(g)
                if j and labels[j-1] is None: labels[j-1] = label
    if new is None and None in labels: raise EngineError('opencascade lost track of a face')
    return [new if l is None else l for l in labels]

def prune(body, min_volume, largest_only):
    """A solid has its empty spaces with it here, so there is only the size to look at"""
    kept = sorted(((_volume(s), i) for i, s in enumerate(body.solids)), reverse=True)
    kept = [i for v, i in kept if v >= min_volume][:1 if largest_only else None]
    return body if len(kept) == len(body.solids) else body._pick([body.solids[i] for i in kept])

def hull_points(points):
    """The convex solid round some points. Its faces are flat, so this is exact"""
    p = np.asarray(points, float)
    m = Manifold.hull_points(p).simplify(1e-9).to_mesh64()   # only to find out which points share a face
    v, tris = np.array(m.vert_properties)[:, :3], np.array(m.tri_verts, np.int64)
    if not len(tris): return Body()
    n = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    sew, seen = BRepBuilderAPI_Sewing(1e-6), []
    for k, t in enumerate(tris):
        d = n[k] @ v[t[0]]
        if any(n[k] @ a > 1 - 1e-12 and abs(d - b) < 1e-7 for a, b in seen): continue
        seen.append((n[k], d))
        on = v[np.abs(v @ n[k] - d) < 1e-7]
        x = np.cross(n[k], np.eye(3)[np.argmin(np.abs(n[k]))])
        c = on - on.mean(0)
        on = on[np.argsort(np.arctan2(c @ np.cross(n[k], x), c @ x))]
        sew.Add(BRepBuilderAPI_MakeFace(_wire3(on), True).Shape())
    sew.Perform()
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(next(iter(_all(sew.SewedShape(), TopAbs.TopAbs_SHELL, TopoDS.Shell_s))))).Solid()
    return _new(solid if _volume(solid) > 0 else solid.Reversed())

def _wire3(points):
    v = [BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex() for p in points]
    return _join([BRepBuilderAPI_MakeEdge(a, b).Edge() for a, b in zip(v, v[1:] + v[:1])])

def _join(edges):
    w = BRepBuilderAPI_MakeWire()
    w.Add(_list(edges))
    if not w.IsDone(): raise EngineError('these edges do not join up')
    return w.Wire()

def hull(bodies):
    """Exact for solids with flat faces, and for two places of one convex and symmetric solid, which make a slot"""
    if all(BRepAdaptor_Surface(b.face(i)).GetType() == GeomAbs.GeomAbs_Plane for b in bodies for i in range(b.faces.Extent())):
        return hull_points([_at(BRep_Tool.Pnt_s(TopoDS.Vertex_s(b.vertices.FindKey(i + 1)))) for b in bodies for i in range(b.vertices.Extent())])
    if len(bodies) == 2:
        a, b = bodies
        one, two = _turned(a), _turned(b)
        # The same round shape twice, moved straight to the side
        if one and two and _alike(one, two) and abs((two[0] - one[0]) @ one[1]) < 1e-6 and Surfaces(a).is_convex():
            # Then its outline, seen along the move, is its own middle section
            way = two[0] - one[0]
            if np.linalg.norm(way) < 1e-9: return a.as_original()
            reach = np.linalg.norm(np.ptp(np.array(a.box).reshape(2, 3), axis=0)) + 1
            plane = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*one[0]), gp_Dir(*way)), -reach, reach, -reach, reach).Shape()
            middle = _merge(_combine([plane, a.shape], OpType.Intersect).Shape())
            bar = _new(BRepPrimAPI_MakePrism(_compound(_faces(middle)), gp_Vec(*way)).Shape())
            return _new(_merge(boolean([a, b, bar], OpType.Add).shape))
    raise _no('hull() of these round solids')

def _turned(body):
    """A point on the axis, the axis and the faces of a solid that is round about one axis, or None. Each face
    is told by its kind, its sizes and where it is along the axis, measured from the solid's middle"""
    round_, flat = [], []
    for i in range(body.faces.Extent()):
        s = BRepAdaptor_Surface(body.face(i))
        t = s.GetType()
        if t == GeomAbs.GeomAbs_Plane: flat.append((_at(s.Plane().Axis().Direction()), _at(s.Plane().Location())))
        elif t in (GeomAbs.GeomAbs_Cylinder, GeomAbs.GeomAbs_Cone):
            g = s.Cylinder() if t == GeomAbs.GeomAbs_Cylinder else s.Cone()
            ends = [_at(s.Value(0, v)) for v in (s.FirstVParameter(), s.LastVParameter())]
            round_.append((_at(g.Axis().Direction()), _at(g.Location()), ends))
        else: return None
    if not round_: return None
    axis, o, _ = round_[0]
    beside = lambda p: np.linalg.norm(np.cross(p - o, axis))
    if any(np.linalg.norm(np.cross(d, axis)) > 1e-9 or beside(p) > 1e-6 for d, p, _ in round_): return None
    if any(np.linalg.norm(np.cross(d, axis)) > 1e-9 for d, _ in flat): return None
    mid = _at(_measure(BRepGProp.VolumeProperties_s, body.shape).CentreOfMass())
    along = lambda p: (p - mid) @ axis
    faces = [sorted((along(p), beside(p)) for p in ends) for _, _, ends in round_] + [[(along(p), -1.0)] * 2 for _, p in flat]
    return mid, axis, np.array(sorted(faces))

def _alike(one, two):
    return one[1] @ two[1] > 1 - 1e-9 and one[2].shape == two[2].shape and np.allclose(one[2], two[2], atol=1e-6, rtol=0)

def _merge(shape):
    """Joins faces of one plane or cylinder, and edges of one line, that were in pieces"""
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    u.Build()
    return u.Shape()

def _merge_same(body):
    """Joins the pieces of each face that something had cut apart, but not two faces that came from different places"""
    u = ShapeUpgrade_UnifySameDomain(body.shape, True, True, False)
    beside = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(body.shape, TopAbs.TopAbs_EDGE, TopAbs.TopAbs_FACE, beside)
    for i in range(1, beside.Extent() + 1):
        if len({(id, t.tobytes(), k) for id, t, k in (body.labels[body.faces.FindIndex(f) - 1] for f in _items(beside.FindFromIndex(i)))}) > 1:
            u.KeepShape(beside.FindKey(i))
    u.Build()
    past, faces = u.History(), _map(u.Shape(), TopAbs.TopAbs_FACE)
    if faces.Extent() == len(body.labels) or not _same(body.shape, u.Shape()): return body
    labels = [None] * faces.Extent()
    for i, label in enumerate(body.labels):
        f = body.face(i)
        for g in _items(past.Modified(f)) or [f]:
            j = faces.FindIndex(g)
            if j: labels[j-1] = label
    return body if None in labels else Body(u.Shape(), labels)

def _same(old, new):
    """True if merging faces did no harm"""
    return _valid(new) and len(_solids(new)) == len(_solids(old)) and abs(_volume(new) - _volume(old)) <= 1e-6 * abs(_volume(old))

def _sections(wires, ends=('bottom', 'top'), match=False):
    """A solid through closed wires, straight from each to the next. match: they can have different numbers of edges"""
    t = BRepOffsetAPI_ThruSections(True, True, 1e-6)
    t.CheckCompatibility(match)
    for w in wires: t.AddWire(w)
    t.Build()
    shape = t.Shape()
    if not _valid(shape): raise EngineError('opencascade made a broken solid through these outlines. Try badcad.engine("manifold")')
    if _volume(shape) < 0: shape = shape.Reversed()
    return _own(shape, **{ends[0]: t.FirstShape(), ends[1]: t.LastShape()})

def _outline(region):
    wires = _wires(region.shape)
    if len(wires) != 1: raise ValueError('this needs a shape with one outline, and no holes')
    return wires[0]

def loft(shapes, heights, match='arc'):
    lift = lambda z: np.column_stack((np.eye(3), (0, 0, z)))
    return _sections([TopoDS.Wire_s(_transform(_outline(s), lift(z))) for s, z in zip(shapes, heights)], match=True)

def sweep(shape, p, t, r, ang, closed=False):
    if closed: raise _no('closed sweep()')
    wire, places = _outline(shape), []
    for o, z, x, a in zip(p, t, r, ang):
        y = np.cross(z, x)
        places.append(TopoDS.Wire_s(_transform(wire, np.column_stack((cos(a) * x + sin(a) * y, cos(a) * y - sin(a) * x, z, o)))))
    return _sections(places, ('start', 'end'))

def sweep_curve(shape, path, x):
    """Moves a shape along a curve in space. x: where its x axis goes at the start"""
    if isinstance(path, Helix):
        # A straight line on a cylinder, rolled up
        around = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), path.r)
        turn, rise = 2 * pi * path.turns * (-1 if path.lefty else 1), path.pitch * path.turns
        size = float(np.hypot(turn, rise))
        spine = BRepBuilderAPI_MakeEdge(Geom2d_Line(gp_Pnt2d(0, 0), gp_Dir2d(turn, rise)), around, 0.0, size).Edge()
        BRepLib.BuildCurves3d_s(spine)
        y = np.array((0, turn * path.r, rise))
    else:
        if path.ctrl.shape[1] != 3: raise ValueError('a path needs points in space, (x, y, z)')
        c = _spline(path, path.p, path.q)
        spine = BRepBuilderAPI_MakeEdge(c).Edge()
        at, v = gp_Pnt(), gp_Vec()
        c.D1(c.FirstParameter(), at, v)
        y = np.array((v.X(), v.Y(), v.Z()))
    z = y / np.linalg.norm(y)
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    place, spine = np.column_stack((x, np.cross(z, x), z, path.p)), _join([spine])
    def along(wire):
        pipe = BRepOffsetAPI_MakePipeShell(spine)
        pipe.SetDiscreteMode()      # turns as little as it can
        pipe.SetTolerance(1e-4, 1e-4, 1e-2)
        pipe.Add(TopoDS.Wire_s(_transform(wire, place)), False, False)
        pipe.Build()
        if not pipe.IsDone() or not pipe.MakeSolid(): raise EngineError('opencascade could not sweep this shape')
        return pipe.Shape()
    solids = []
    for f in _faces(shape.shape):
        outer = BRepTools.OuterWire_s(f)
        solid, holes = along(outer), [along(w) for w in _wires(f) if not w.IsSame(outer)]
        solids.append(_combine([solid, *holes], OpType.Subtract).Shape() if holes else solid)
    shape = _compound([s if _volume(s) > 0 else s.Reversed() for x in solids for s in _solids(x)])
    if not BRepCheck_Analyzer(shape).IsValid(): raise EngineError('opencascade could not sweep this shape. Is it larger than the bends?')
    def name(f):
        s = BRepAdaptor_Surface(f)
        if s.GetType() != GeomAbs.GeomAbs_Plane: return 'side'
        n, o = _normal(f), _at(s.Plane().Location())
        if n @ z < -1 + 1e-6 and abs((o - path.p) @ z) < 1e-4: return 'start'
        return 'end' if abs((o - path.q) @ n) < 1e-4 and abs(n @ last) > 1 - 1e-4 else 'side'
    last = path.at(1) - path.at(1 - 1e-6)
    last /= np.linalg.norm(last)
    return _new(shape, tuple(map(name, _faces(shape))))

def fillet(part, query, r, sharp=40, uneven=None, fn=0, kind='fillet', miter=1):
    from .. import names
    from ..badcad import Solid
    s = Surfaces(part.manifold, part.names)
    mask, sizes = names.edge_sizes(query, s, part, r, kind)
    mask &= s.bends < 1 - 1e-6
    if not mask.any(): raise names.FilletError('the faces along these edges are already smooth')
    twin = s.half_edges[2]
    body = _rounded(part.manifold, s, {int(s.edge_of[h]): (h, float(sizes[h]), float(sizes[twin[h]])) for h in np.flatnonzero(mask).tolist()}, kind)
    if kind == 'chamfer': body = _turned_corners(part.manifold, body, s, mask, sizes, np.radians(sharp), miter)
    id = body.new_id
    return Solid(body, names.join(body, part.names, names._new_table(id, names.Whole(kind, 'side'))))

def _rounded(body, s, edges, kind):
    """Rounds or bevels edges, given as {edge: (half edge, size on its left, size on its right)}"""
    from ..names import FilletError, one_size
    api = BRepFilletAPI_MakeFillet(body.shape) if kind != 'chamfer' else BRepFilletAPI_MakeChamfer(body.shape)
    for e, (h, a, b) in edges.items():
        if api.Contour(body.edge(e)): continue  # it came along with one that it runs on from
        if a == b: api.Add(a, body.edge(e))
        else: api.Add(a, b, body.edge(e), body.face(int(s.half_edges[3][h])))
    for i in range(1, api.NbContours() + 1): one_size(_along_contour(api, i, body, s, edges), kind)
    try: api.Build()
    except Exception as e: raise FilletError(f'opencascade could not make this {kind}') from e
    most = max(max(a, b) for _, a, b in edges.values())
    if not api.IsDone(): raise FilletError(f'opencascade could not make this {kind}. Is {most:g} too large for the faces beside it?')
    if not _valid(api.Shape()): raise FilletError(f'opencascade made a broken solid of this {kind}. Try another size, or solid.meshed()')
    shape, id = _compound(_solids(api.Shape())), Manifold.reserve_ids(1)
    out = Body(shape, _follow(shape, api, [body], (id, STILL, 0)))
    out.new_id = id
    return out

def _turned_corners(body, new, s, mask, sizes, sharp, miter):
    """
    OpenCascade runs the flats of a chamfer on until they meet. Where that is over `miter` times the size away from the
    corner, this takes off what lies outside the cone round the corner, as the manifold engine does. Only for a flat face
    with a wall that stands square on it, since else it is no true cone
    """
    from ..names import FilletError
    start, end, twin, left, right, _ = s.half_edges
    chosen = np.flatnonzero(mask | mask[twin])
    def way(h, v):
        """The direction of a half edge where it starts or ends at v"""
        c = BRepAdaptor_Curve(TopoDS.Edge_s(body.edge(int(s.edge_of[h])).Oriented(TopAbs.TopAbs_FORWARD)))
        ahead = s.along[h]
        t, p, d = c.FirstParameter() if (v == 'start') == ahead else c.LastParameter(), gp_Pnt(), gp_Vec()
        c.D1(t, p, d)
        d = _at(d)*(1 if ahead else -1)
        return d/max(np.linalg.norm(d), 1e-300), _at(p), t
    spikes = {1: [], -1: []}
    for h in chosen.tolist():
        v, f = start[h], left[h]
        before = [g for g in chosen.tolist() if end[g] == v and left[g] == f and g != twin[h]]
        here = np.flatnonzero(start == v)
        if len(before) != 1 or len(here) != 3: continue
        g = before[0]
        up = next(k for k in here.tolist() if k not in (h, twin[g]))
        (d1, _, _), (d2, at, t) = way(g, 'end'), way(h, 'start')
        n = _normal(body.face(int(f)), body.edge(int(s.edge_of[h])), t)
        turn = np.arctan2(np.cross(d2, d1) @ n, d1 @ d2)    # over 0 if the two edges turn away from each other on this face
        if turn <= sharp or miter*np.cos(turn/2) > 1 - 1e-6 or up in chosen: continue
        where = f'at the corner ({", ".join(f"{x:.4g}" for x in at)})'
        d, high = float(sizes[h]), float(sizes[twin[h]])
        if (d, high) != (float(sizes[g]), float(sizes[twin[g]])):
            raise NotImplementedError(f'chamfers of different sizes cannot turn {where} with join_type="round"')
        rise, _, _ = way(up, 'start')
        sign = 1 if rise @ n < 0 else -1    # 1 if it cuts, and -1 if it fills
        plane = BRepAdaptor_Surface(body.face(int(f))).GetType() == GeomAbs.GeomAbs_Plane
        if not plane or _curve(body.edge(int(s.edge_of[up])))[0] != 'line' or abs(rise @ n) < 1 - 1e-9:
            raise FilletError(f'the opencascade engine can only turn a chamfer round a corner where the walls stand square on a flat '
                f'face, and not {where}. Try join_type="miter" without a miter_limit, or solid.meshed()')
        a, b = np.cross(n, d1), np.cross(n, d2)     # from the corner to the two ends of the arc
        middle = (a + b)/np.linalg.norm(a + b) if turn < np.pi - 1e-6 else d1
        # the rim of a curved edge may meet the other one further out than straight ones do
        straight = all(_curve(body.edge(int(s.edge_of[x])))[0] == 'line' for x in (g, h))
        reach = d*(1.02 if straight else 1.5)
        outline = np.array([at, at + reach*a, at + reach/max(np.cos(turn/2), .01)*middle, at + reach*b])
        foot = at - sign*high*n
        cone = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*foot), gp_Dir(*sign*n)), 0.0, 1.05*d, 1.05*high).Shape()
        block = hull_points(np.vstack((outline - sign*1.05*high*n, outline + sign*.05*high*n)))
        own = lambda shape: Body(shape, [(new.new_id, STILL, 0)]*_map(shape, TopAbs.TopAbs_FACE).Extent())
        spike = own(block.shape) - own(cone)
        # Another chamfer that comes in here would be lost with the spike
        floor = _combine([BRepBuilderAPI_MakeFace(_wire3(outline), True).Shape(), cone], OpType.Subtract).Shape()
        for x in chosen.tolist():
            if x > twin[x] or s.edge_of[x] in (s.edge_of[g], s.edge_of[h]): continue
            beside = f in (left[x], right[x])
            away = BRepExtrema_DistShapeShape(floor if beside else spike.shape, body.edge(int(s.edge_of[x]))).Value()
            far = float(sizes[x if left[x] == f else twin[x]]) if beside else max(float(sizes[x]), float(sizes[twin[x]]))
            if away < far - 1e-6:
                raise FilletError(f'the opencascade engine cannot turn this chamfer {where}, since another one is too near. '
                    'Try a smaller size, join_type="miter" without a miter_limit, or solid.meshed()')
        spikes[sign].append(spike)
    if not any(spikes.values()): return new
    # all that was cut and all that was filled, without the spikes
    cut, fill = (boolean([boolean(x, OpType.Subtract), *spikes[sign]], OpType.Subtract) for x, sign in (([body, new], 1), ([new, body], -1)))
    out = boolean([boolean([body, cut], OpType.Subtract), fill], OpType.Add)
    if not _valid(out.shape): raise FilletError('opencascade made a broken solid at a corner of this chamfer. Try solid.meshed()')
    out.new_id = new.new_id
    return out

def _along_contour(api, i, body, s, edges):
    """The sizes on both sides of all edges of a contour that have them, as seen by one who walks along it"""
    start, end, twin = s.half_edges[:3]
    out, last = [], None
    for j in range(1, api.NbEdges(i) + 1):
        e = body.edges.FindIndex(api.Edge(i, j)) - 1
        h = int(np.flatnonzero(s.edge_of == e)[0])
        if last is not None and start[h] != end[last] and end[h] != start[last]: h = int(twin[h])
        last = h
        if e not in edges: continue
        g, a, b = edges[e]
        out.append((a, b) if g == h else (b, a))
    return out


# Queries

class Surfaces:
    """What names.py needs to know about a solid. There, an element is a triangle. Here, it is a whole face"""
    def __init__(self, body, table=None):
        self.body = body
        self.placed, self.names, self.paths = [], [], []
        self.surface = np.zeros(len(body.labels), np.int64)     # of each face
        if table is None: return
        placed, found, lists = {}, {}, {}
        for i, (id, t, k) in enumerate(body.labels):
            key = (id, t.tobytes())
            if key not in placed:
                placed[key] = len(self.placed)
                self.placed.append((id, t))
            prefix, _, origin = table.entry(id)
            pair = origin.lookup([k])[0]
            name = (placed[key], pair)
            if name not in found:
                found[name] = len(self.names)
                self.names.append(name)
                self.paths.append((*prefix, *pair))
            self.surface[i] = found[name]

    @cached_property
    def half_edges(self):
        """Each edge in both directions, with the face on its left and on its right, seen from outside"""
        b, sides = self.body, {}
        for f in range(b.faces.Extent()):
            for e in _explore(b.face(f), TopAbs.TopAbs_EDGE):
                if BRep_Tool.Degenerated_s(TopoDS.Edge_s(e)): continue
                sides.setdefault(b.edges.FindIndex(e) - 1, []).append((f, e.Orientation() == TopAbs.TopAbs_FORWARD))
        rows, self.edge_of, self.along = [], [], []
        for e, found in sides.items():
            if len(found) != 2: raise EngineError('an edge without two faces')
            if found[0][1] == found[1][1]: found[1] = (found[1][0], not found[0][1])
            edge = TopoDS.Edge_s(b.edge(e).Oriented(TopAbs.TopAbs_FORWARD))
            a, z = (b.vertices.FindIndex(v) - 1 for v in (TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge)))
            (f, ahead), (g, _) = found
            n = len(rows)
            rows += [(a, z, n+1, f, g) if ahead else (z, a, n+1, f, g), (z, a, n, g, f) if ahead else (a, z, n, g, f)]
            self.edge_of += [e, e]
            self.along += [ahead, not ahead]
        self.edge_of = np.array(self.edge_of, np.int64)
        out = np.array(rows, np.int64).reshape(-1, 5).T
        return (*out, np.ones(len(rows), bool))

    @cached_property
    def _beside(self):
        """Of each edge: its direction in the middle, and how the faces on its left and right look there"""
        _, _, _, left, right, _ = self.half_edges
        out = []
        for h in range(0, len(left), 2):
            e = TopoDS.Edge_s(self.body.edge(int(self.edge_of[h])).Oriented(TopAbs.TopAbs_FORWARD))
            c = BRepAdaptor_Curve(e)
            t = c.FirstParameter() * 0.47 + c.LastParameter() * 0.53
            p, v = gp_Pnt(), gp_Vec()
            c.D1(t, p, v)
            way = _at(v) / (np.linalg.norm(_at(v)) or 1) * (1 if self.along[h] else -1)
            out.append((way, _normal(self.body.face(int(left[h])), e, t), _normal(self.body.face(int(right[h])), e, t)))
        return out

    @cached_property
    def bends(self):
        return np.repeat([a @ b if a.any() and b.any() else 1.0 for _, a, b in self._beside], 2)

    def is_convex(self):
        """True if no edge goes in, and no face is hollow"""
        self.half_edges
        if len(self.body.solids) != 1 or any(np.cross(a, b) @ way < -1e-7 for way, a, b in self._beside): return False
        for i in range(self.body.faces.Extent()):
            f = self.body.face(i)
            s = BRepAdaptor_Surface(f)
            if s.GetType() == GeomAbs.GeomAbs_Plane: continue
            if s.GetType() not in (GeomAbs.GeomAbs_Cylinder, GeomAbs.GeomAbs_Cone, GeomAbs.GeomAbs_Sphere): return False
            u, v = (s.FirstUParameter() + s.LastUParameter()) / 2, (s.FirstVParameter() + s.LastVParameter()) / 2
            p, n = _at(s.Value(u, v)), _normal(f)
            q = _at(s.Value(u + 0.1, v))
            if (q - p) @ n > 0: return False
        return True

    def describe(self, mask):
        """What each face is, in plain words"""
        kinds = {GeomAbs.GeomAbs_Plane: 'plane', GeomAbs.GeomAbs_Cylinder: 'cylinder', GeomAbs.GeomAbs_Cone: 'cone',
            GeomAbs.GeomAbs_Sphere: 'sphere', GeomAbs.GeomAbs_Torus: 'torus'}
        out = []
        for i in np.flatnonzero(mask):
            f = self.body.face(int(i))
            s = BRepAdaptor_Surface(f)
            kind, d = kinds.get(s.GetType(), 'curved'), {}
            if kind in ('cylinder', 'cone', 'sphere', 'torus'):
                g = getattr(s, kind.title())()
                d['center'] = tuple(_at(g.Location()).tolist())
                if kind == 'cylinder' or kind == 'sphere': d['radius'] = g.Radius()
                if kind == 'torus': d['radii'] = (g.MajorRadius(), g.MinorRadius())
                if kind == 'cone': d['angle'] = degrees(g.SemiAngle())
                if kind != 'sphere': d['axis'] = tuple(_at(g.Axis().Direction()).tolist())
            if kind == 'plane': d['normal'] = tuple(_normal(f).tolist())
            out.append(dict(kind=kind, name='.'.join(self.paths[self.surface[i]]), area=_area(f), **d))
        return out

    def nearest_patch(self, mask, point):
        at = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
        where = np.flatnonzero(mask)
        start = int(min(where, key=lambda i: BRepExtrema_DistShapeShape(self.body.face(int(i)), at).Value()))
        _, _, _, left, right, _ = self.half_edges
        found, todo = {start}, [start]
        while todo:
            f = todo.pop()
            for g in right[left == f].tolist():
                if g not in found and mask[g] and self.surface[g] == self.surface[start]:
                    found.add(g)
                    todo.append(g)
        out = np.zeros(len(mask), bool)
        out[list(found)] = True
        return out

    def edge_paths(self, mask):
        from ..names import _chain
        start, end = self.half_edges[:2]
        which = np.flatnonzero(mask)
        ends = list(zip(start[which].tolist(), end[which].tolist()))
        point = lambda v: _at(BRep_Tool.Pnt_s(TopoDS.Vertex_s(self.body.vertices.FindKey(v + 1))))
        return [ExactPath(np.array([point(v) for v in path]), closed, [self.body.edge(int(self.edge_of[which[e]])) for e in used],
            self.edge_of[which[used]]) for path, closed, used in _chain(ends, True)]

    def on_path(self, path):
        self.half_edges
        return np.isin(self.edge_of, path.which)


class ExactPath:
    """
    points: where its curves join, in order. A closed path doesn't repeat its first point
    closed: whether the last curve ends where the first began
    curves: what each edge is, as ('line',), ('circle', center, axis, radius) or ('curve',)
    """
    def __init__(self, points, closed, edges, which):
        self.points, self.closed, self.edges, self.which = points, closed, edges, which

    @property
    def curves(self): return [_curve(e) for e in self.edges]

    def length(self): return sum(_measure(BRepGProp.LinearProperties_s, e).Mass() for e in self.edges)

    def distance(self, point):
        at = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
        return BRepExtrema_DistShapeShape(_compound(self.edges), at).Value()

    def __len__(self): return len(self.edges)

    def __repr__(self):
        c = [f'circle r {k[3]:.4g}' if k[0] == 'circle' else k[0] for k in self.curves]
        what = c[0] if len(c) == 1 else ', '.join(c) if len(c) < 5 else f'{len(c)} curves'
        return f'EdgePath({what}, {"closed" if self.closed else "open"}, length {self.length():.4g})'

def surfaces(body, table): return Surfaces(body, table)


# Flat shapes

class Region:
    """Flat faces at z = 0, looking up, with true lines and curves for edges"""
    engine = None

    def __init__(self, shape=None):
        faces = [] if shape is None else _faces(shape)
        self.shape = _compound([f if _normal(f)[2] > 0 else f.Reversed() for f in faces])
        self._n = len(faces)

    def __getattr__(self, name):
        if name[0] == '_': raise AttributeError(name)
        raise _no(f'{name}() of a flat shape')

    def is_empty(self): return not self._n
    def area(self): return _area(self.shape) if self._n else 0.0
    def bounds(self):
        x0, y0, _, x1, y1, _ = _box(self.shape)
        return x0, y0, x1, y1
    def num_contour(self): return len(_wires(self.shape))
    def num_vert(self): return _map(self.shape, TopAbs.TopAbs_VERTEX).Extent()

    def transform(self, m):
        m = np.asarray(m, float)
        return Region(_transform(self.shape, [[*m[0, :2], 0, m[0, 2]], [*m[1, :2], 0, m[1, 2]], [0, 0, 1, 0]]))
    def translate(self, v): return self.transform([[1, 0, v[0]], [0, 1, v[1]]])
    def rotate(self, z):
        c, s = cos(z * pi / 180), sin(z * pi / 180)
        return self.transform([[c, -s, 0], [s, c, 0]])
    def mirror(self, v):
        n = np.array(v, float) / np.linalg.norm(v)
        return self.transform(np.column_stack((np.eye(2) - 2 * np.outer(n, n), (0, 0))))
    def scale(self, v):
        x, y = map(float, v)
        if abs(x) == abs(y): return self.transform([[x, 0, 0], [0, y, 0]])
        # Lines must stay lines. Only the curves become free curves
        def stretched(edge):
            c = BRepAdaptor_Curve(edge)
            if c.GetType() != GeomAbs.GeomAbs_Line: return TopoDS.Edge_s(_transform(edge, np.diag((x, y, 1, 0))[:3]))
            return BRepBuilderAPI_MakeEdge(*(gp_Pnt(p.X() * x, p.Y() * y, 0) for p in map(c.Value, (c.FirstParameter(), c.LastParameter())))).Edge()
        return _fill([_join([stretched(e) for e in _all(w, TopAbs.TopAbs_EDGE, TopoDS.Edge_s)]) for w in _wires(self.shape)])

    def __add__(self, other): return boolean_shapes([self, other], OpType.Add)
    def __sub__(self, other): return boolean_shapes([self, other], OpType.Subtract)
    def __xor__(self, other): return boolean_shapes([self, other], OpType.Intersect)
    def decompose(self): return [Region(f) for f in _faces(self.shape)]
    def simplify(self, eps): return self

    def offset(self, delta, join_type=JoinType.Miter, miter_limit=2, circular_segments=0):
        if not self._n or delta == 0: return self
        limit = {JoinType.Round: 0, JoinType.Square: 1}.get(join_type, max(miter_limit, 1))
        paths, folds = zip(*(_moved(steps, float(delta), limit) for f in _faces(self.shape) for steps in _steps(f)))
        wires = [_wire(p, 1e-3 if _free(self.shape) else 2 * FUZZ) for p in paths]    # it can't mesh the shortest of the arcs
        return _regions(wires, paths, FillRule.Positive) if any(folds) or _crossing(wires) else _fill(wires)

    def extrude(self, height, n_divisions=0, twist_degrees=0, scale_top=(1, 1)):
        if twist_degrees: raise _no('extrude() with a twist')
        if not self._n or height <= 0: return Body()
        if tuple(np.broadcast_to(scale_top, 2)) == (1, 1):
            return _ends(BRepPrimAPI_MakePrism(self.shape, gp_Vec(0, 0, float(height))).Shape())
        return loft([self, self.scale(np.broadcast_to(scale_top, 2))], [0, height])

    def revolve(self, circular_segments=0, revolve_degrees=360):
        x0, y0, x1, y1 = self.bounds()
        half = self ^ square(x1 + 1, y1 - y0 + 2).translate((0, y0 - 1)) if x0 < 0 else self
        up = _transform(half.shape, [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0]])  # y becomes z
        axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
        if revolve_degrees >= 360: api = BRepPrimAPI_MakeRevol(up, axis)
        else: api = BRepPrimAPI_MakeRevol(up, axis, float(np.radians(revolve_degrees)))
        shape = api.Shape()
        if _volume(shape) < 0: shape = shape.Reversed()
        return _new(shape) if revolve_degrees >= 360 else _own(shape, start=api.FirstShape(), end=api.LastShape())

    def to_polygons(self):
        """Its outlines as points, for those who ask: outside ones to the left, holes to the right"""
        from OCP.GCPnts import GCPnts_TangentialDeflection
        out = []
        for f in _faces(self.shape):
            for w in _explore(f, TopAbs.TopAbs_WIRE):
                pts, x = [], BRepTools_WireExplorer(TopoDS.Wire_s(w), f)
                while x.More():
                    e = x.Current()
                    d = GCPnts_TangentialDeflection(BRepAdaptor_Curve(e), TURN, CHORD)
                    p = [(q.X(), q.Y()) for q in (d.Value(i) for i in range(1, d.NbPoints() + 1))]
                    pts += (p if e.Orientation() == TopAbs.TopAbs_FORWARD else p[::-1])[:-1]
                    x.Next()
                out.append(np.array(pts))
        return out

def empty_shape(): return Region()

FLAT = gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))

def _face(wire): return BRepBuilderAPI_MakeFace(FLAT, wire, True).Face()

def _free(shape):
    """True if any edge is neither a line nor an arc"""
    return any(BRepAdaptor_Curve(e).GetType() not in (GeomAbs.GeomAbs_Line, GeomAbs.GeomAbs_Circle) for e in _all(shape, TopAbs.TopAbs_EDGE, TopoDS.Edge_s))

def _steps(face):
    """The outlines of a face, each a list of lines (p, q) and Arcs, with the face on their left"""
    if _free(face):
        face = BRepOffsetAPI_MakeOffset.ConvertFace_s(face, ARCS)   # free curves become rows of arcs, within 0.0001 mm
    outer, out = BRepTools.OuterWire_s(face), []
    for wire in _wires(face):
        steps, x = [], BRepTools_WireExplorer(wire)
        while x.More():
            e = x.Current()
            c = BRepAdaptor_Curve(e)
            a, b = c.FirstParameter(), c.LastParameter()
            if e.Orientation() == TopAbs.TopAbs_REVERSED: a, b = b, a
            p, q = (_at(c.Value(t))[:2] for t in (a, b))
            if c.GetType() == GeomAbs.GeomAbs_Line: steps.append((p, q))
            else: steps.append(Arc(p, q, _at(c.Circle().Location())[:2], (b - a) * np.sign(_at(c.Circle().Axis().Direction())[2])))
            x.Next()
        ring = np.array(flats([v for s in steps for v in ([s] if isinstance(s, Arc) else s)], lambda r: 90))
        area = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - ring[:, 1] * np.roll(ring[:, 0], -1))
        if (area > 0) != wire.IsSame(outer): steps = [s.reversed() if isinstance(s, Arc) else s[::-1] for s in reversed(steps)]
        out.append(steps)
    return out

def _moved(steps, by, limit):
    """An outline after an offset, before anything is done about where it crosses itself, and if it folds back
    somewhere. limit: 0 for round corners, 1 for square ones, or how far, in offsets, a sharp corner may reach"""
    d, side = abs(by), np.sign(by)
    def way(s, end):    # the direction of travel
        if not isinstance(s, Arc): v = s[1] - s[0]
        else:
            x, y = (s.q if end else s.p) - s.center
            v = np.array((-y, x)) * np.sign(s.turn)
        return v / np.hypot(*v)
    out, folds = [], False
    for s, then in zip(steps, steps[1:] + steps[:1]):
        a, b = way(s, True), way(then, False)
        p, q = (s.p, s.q) if isinstance(s, Arc) else s
        first, m, n = (by * np.array((t[1], -t[0])) for t in (way(s, False), a, b))
        if not isinstance(s, Arc): out += [p + first, q + m]
        elif s.r + by * np.sign(s.turn) > 1e-5: out.append(Arc(p + first, q + m, s.center, s.turn))
        else:   # the offset goes past the center, so what it covers is a slice, whose sides are on the way to p and from q
            out += [p + first, s.center, q + m]
            folds = True
        # The corner after it
        cross, dot = a[0] * b[1] - a[1] * b[0], float(np.clip(a @ b, -1, 1))
        c = ((1 + dot) / 2)**.5     # cos of half the turn
        opens = side * cross > 0 or dot < -1 + 1e-9
        if c > 1 - 1e-5:    # hardly one
            if opens and c < 1 - 1e-12: out.append(q + (m + n) / (2 * c * c))
        elif not opens:
            out.append(q)
            folds = True
        elif not limit: out.append(Arc(q + m, q + n, q, side * acos(dot)))
        elif c * limit > 1: out.append(q + (m + n) / (2 * c * c))
        else:
            k = d * (1 - c) / (1 - c * c)**.5
            out += [q + m + a * k, q + n - b * k]
        out.append(q + n)
    return out, folds

def _regions(wires, outlines, rule):
    """The shape inside outlines that cross each other or themselves. They cut the plane into regions, and how
    often the outlines go round a region tells if it is in"""
    lines, faces = TopoDS_Compound(), TopoDS_Compound()
    if BOPAlgo_Tools.EdgesToWires_s(_compound([e for w in wires for e in _all(w, TopAbs.TopAbs_EDGE, TopoDS.Edge_s)]), lines): raise EngineError('opencascade could not split these outlines')
    BOPAlgo_Tools.WiresToFaces_s(lines, faces)
    inside = {FillRule.EvenOdd: lambda n: n % 2, FillRule.NonZero: lambda n: n != 0, FillRule.Positive: lambda n: n > 0, FillRule.Negative: lambda n: n < 0}[rule]
    rings = [np.array(flats(o, lambda r: 720)) for o in outlines]
    def turns(x, y):
        n = 0
        for r in rings:
            (ax, ay), (bx, by) = r.T, np.roll(r, -1, axis=0).T
            left = (bx - ax) * (y - ay) - (x - ax) * (by - ay)
            n += int(((ay <= y) & (by > y) & (left > 0)).sum()) - int(((ay > y) & (by <= y) & (left < 0)).sum())
        return n
    context = IntTools_Context()
    def kept(f):
        p = gp_Pnt()
        return BOPTools_AlgoTools3D.PointInFace_s(f, p, gp_Pnt2d(), context) == 0 and inside(turns(p.X(), p.Y()))
    keep = [f if _normal(f)[2] > 0 else TopoDS.Face_s(f.Reversed()) for f in _faces(faces) if kept(f)]
    if not keep: return Region()
    # It can miss a region that others surround, which then looks like a hole, and leave open ends and slivers of no width
    def wide(w): return BRep_Tool.IsClosed_s(w) and 2 * abs(_area(_face(w))) > FUZZ * _measure(BRepGProp.LinearProperties_s, w).Mass()
    out = []
    for f in _faces(_merge(_compound(keep))):
        outer = BRepTools.OuterWire_s(f)
        if wide(outer): out += [outer, *(w for w in _wires(f) if not w.IsSame(outer) and wide(w) and not kept(_face(w)))]
    return _fill(out)

def _crossing(wires):
    """True if outlines cross or touch, each other or themselves"""
    boxes = [_box(w) for w in wires]
    return any(not BRepCheck_Analyzer(_face(w)).IsValid() for w in wires) or any(
        not _apart(a, b, 0) and BRepExtrema_DistShapeShape(v, w).Value() < 1e-6 for i, (a, v) in enumerate(zip(boxes, wires)) for b, w in zip(boxes[:i], wires))

def _fill(wires):
    """The shape inside some outlines that don't cross. One inside another is a hole, and so on"""
    faces = sorted((_face(w) for w in wires), key=lambda f: -abs(_area(f)))
    depth = []
    for i, f in enumerate(faces):
        v = next(_explore(f, TopAbs.TopAbs_VERTEX))
        p = BRep_Tool.Pnt_s(TopoDS.Vertex_s(v))
        depth.append(sum(BRepClass_FaceClassifier(g, gp_Pnt2d(p.X(), p.Y()), 1e-7).State() == TopAbs.TopAbs_IN for g in faces[:i]))
    out = Region()
    for level in range(max(depth, default=-1) + 1):
        ring = Region(_compound([f for f, d in zip(faces, depth) if d == level]))
        if level == 0: out = ring
        elif level % 2: out = out - ring
        else: out = Region(_compound([*_faces(out.shape), *_faces(ring.shape)]))
    return out

def _spline(curve, p, q):
    """A Curve as opencascade has them, from exactly p to exactly q"""
    fill = lambda array, values: [array.SetValue(i, v) for i, v in enumerate(values, 1)] and array
    solid = lambda x: gp_Pnt(*map(float, x), *[0.0] * (3 - len(x)))
    knots, counts = np.unique(curve.knots, return_counts=True)
    n, d = len(curve.ctrl), curve.degree
    if counts[0] > d + 1 or counts[-1] > d + 1 or (counts[1:-1] > d).any(): raise ValueError('this curve has a gap in it')
    poles = fill(TColgp_Array1OfPnt(1, n), map(solid, curve.ctrl))
    weights = [] if curve.weights is None else [fill(TColStd_Array1OfReal(1, n), curve.weights.tolist())]
    out = Geom_BSplineCurve(poles, *weights, fill(TColStd_Array1OfReal(1, len(knots)), knots.tolist()),
        fill(TColStd_Array1OfInteger(1, len(knots)), counts.tolist()), d, False)
    if counts[0] <= d or counts[-1] <= d: out.Segment(*map(float, curve.span))
    out.SetPole(1, solid(p))
    out.SetPole(out.NbPoles(), solid(q))
    # Knots that it is just as smooth without
    for i in range(out.NbKnots() - 1, 1, -1):
        while out.Multiplicity(i) > 1 and out.RemoveKnot(i, out.Multiplicity(i) - 1, 1e-9): pass
    return out

def _straight(curve):
    """True for a Curve that is just a line"""
    d = curve.q - curve.p
    n = d @ d
    if n < 1e-12: return False
    v = curve.ctrl - curve.p
    along = v @ d / n
    return bool((np.linalg.norm(v - along[:, None] * d, axis=1) < 1e-9).all() and (np.diff(along) >= -1e-9).all())

def _wire(outline, weld=1e-6):
    """A closed wire through points, Arcs and Curves. Points closer than weld are one"""
    steps, here = [], None
    def go(p):
        nonlocal here
        p = np.array(p, float)
        if here is not None and np.hypot(*(p - here)) > weld: steps.append((here, p, None))
        if here is None or np.hypot(*(p - here)) > weld: here = p
    items = list(outline)
    for item in items:
        if isinstance(item, Curve) and _straight(item):
            go(item.p)
            go(item.q)
        elif isinstance(item, (Arc, Curve)):
            go(item.p)
            if isinstance(item, Arc) and item.r * abs(item.turn) < weld: continue
            steps.append((here, item.q, item))
            here = item.q
        else: go(item)
    first = items[0].p if isinstance(items[0], (Arc, Curve)) else np.array(items[0], float)
    go(first)
    if len(steps) > 1 and np.hypot(*(here - first)) > 0: steps[-1] = (steps[-1][0], first, steps[-1][2])
    if not steps or len(steps) == 1 and steps[0][2] is None: raise ValueError('an outline needs an area')
    flat = lambda p: gp_Pnt(float(p[0]), float(p[1]), 0.0)
    if len(steps) == 1 and isinstance(steps[0][2], Arc):    # all of a circle
        c = steps[0][2]
        return _join([BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(flat(c.center), gp_Dir(0, 0, 1)), c.r)).Edge()])
    at = [BRepBuilderAPI_MakeVertex(flat(p)).Vertex() for p, _, _ in steps]
    spots = [p for p, _, _ in steps]
    edges = []
    for (p, _, item), q, a, b in zip(steps, spots[1:] + spots[:1], at, at[1:] + at[:1]):
        if item is None: edges.append(BRepBuilderAPI_MakeEdge(a, b).Edge())
        elif isinstance(item, Arc):
            mid = item.at(0.5) + ((p - item.p) + (q - item.q)) / 2      # it keeps its bend if its ends were moved to join on
            edges.append(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(flat(p), flat(mid), flat(q)).Value(), a, b).Edge())
        else:
            c = _spline(item, p, q)
            edges.append(BRepBuilderAPI_MakeEdge(c, a, b, c.FirstParameter(), c.LastParameter()).Edge())
    return _join(edges)

def polygons(outlines, rule=FillRule.EvenOdd):
    outlines = [list(o) for o in outlines if len(o)]
    if not outlines: return Region()
    wires = [_wire(o) for o in outlines]
    return _regions(wires, outlines, rule) if rule != FillRule.EvenOdd or _crossing(wires) else _fill(wires)

def circle(r, fn=0, outer=False):
    if r <= 0: return Region()
    edge = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), float(r))).Edge()
    return Region(_face(BRepBuilderAPI_MakeWire(edge).Wire()))

def ellipse(x, y, fn=0):
    if abs(x - y) < 1e-9: return circle(x / 2)
    axes = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0) if x > y else gp_Dir(0, 1, 0))
    return Region(_face(_join([BRepBuilderAPI_MakeEdge(gp_Elips(axes, max(x, y) / 2, min(x, y) / 2)).Edge()])))

def square(x, y, center=False):
    a, b = (-x/2, -y/2) if center else (0, 0)
    return polygons([[(a, b), (a + x, b), (a + x, b + y), (a, b + y)]])

def boolean_shapes(shapes, op):
    if op == OpType.Intersect:
        first, *rest = shapes
        for s in rest:
            if first.is_empty() or s.is_empty(): return Region()
            first = Region(_merge(_combine([first.shape, s.shape], op).Shape()))
        return first
    if op == OpType.Subtract and shapes[0].is_empty(): return shapes[0]
    full = [s for s in shapes if not s.is_empty()]
    if len(full) < 2: return full[0] if full else Region()
    return Region(_merge(_combine([s.shape for s in full], op).Shape()))

def hull_points_2d(points): return _hull2([(np.array(p, float), 0.0, 0.0, 2 * pi) for p in points])

def hull_shapes(shapes):
    parts = []
    for s in shapes:
        for e in _all(s.shape, TopAbs.TopAbs_EDGE, TopoDS.Edge_s):
            c = BRepAdaptor_Curve(e)
            a, b = c.FirstParameter(), c.LastParameter()
            if c.GetType() == GeomAbs.GeomAbs_Circle:
                k = c.Circle()
                ref, up = _at(k.XAxis().Direction()), _at(k.Axis().Direction())[2]
                t = atan2(ref[1], ref[0])
                parts.append((_at(k.Location())[:2], k.Radius(), t + a if up > 0 else t - b, b - a))
            elif c.GetType() != GeomAbs.GeomAbs_Line: raise _no('hull2d() of free curves')
            parts += [(_at(c.Value(t))[:2], 0.0, 0.0, 2 * pi) for t in (a, b)]
    return _hull2(parts)

def _hull2(parts, n=3600):
    """The outline round points and arcs, given as (center, radius, first angle, turn). The part that reaches
    furthest in a direction is on the outline there. Between two parts runs a line that touches both"""
    unique = []
    for c, r, a, turn in parts:
        for i, (c2, r2, a2, turn2) in enumerate(unique):
            if np.hypot(*(c - c2)) < 1e-9 and abs(r - r2) < 1e-9 and (r == 0 or abs(a - a2) < 1e-9 and abs(turn - turn2) < 1e-9): break
        else: unique.append((c, r, a, turn))
    t = (np.arange(n) + 0.5) * 2 * pi / n
    u = np.stack((np.cos(t), np.sin(t)))
    reach = np.array([np.where((t - a) % (2 * pi) <= turn + 1e-9, c @ u + r, -np.inf) + (1e-9 if r else 0) for c, r, a, turn in unique])
    top = np.argmax(reach, 0)
    change = np.flatnonzero(top != np.roll(top, 1))
    if not len(change):
        c, r = unique[top[0]][:2]
        return circle(r).translate(c)
    turns = []  # (part, the angle where it takes over)
    for k in change:
        (c1, r1, *_), (c2, r2, *_) = unique[top[k-1]], unique[top[k]]
        d, near = c1 - c2, t[k] - pi / n
        size = np.hypot(*d)
        if size < 1e-9: turns.append((top[k], near)); continue
        mid, half = atan2(d[1], d[0]), acos(max(-1, min(1, (r2 - r1) / size)))
        turns.append((top[k], min((mid + half, mid - half), key=lambda a: abs((a - near + pi) % (2 * pi) - pi))))
    out = []
    for (i, a), (_, b) in zip(turns, turns[1:] + turns[:1]):
        c, r = unique[i][:2]
        at = lambda x: c + r * np.array((cos(x), sin(x)))
        out.append(Arc(at(a), at(b), c, (b - a) % (2 * pi)) if r else c)
    return polygons([out])


# On request: triangles, and files

def meshed(body):
    """The body as a Manifold, with the same originals, so that names stay as they were"""
    if body.is_empty(): return Manifold()
    BRepMesh_IncrementalMesh(body.shape, CHORD, False, TURN, False)
    verts, ids = [], {}
    def weld(key, p):   # faces share the points on their edges
        if key not in ids:
            ids[key] = len(verts)
            verts.append(p)
        return ids[key]
    runs = {}
    for j, (id, t, k) in enumerate(body.labels): runs.setdefault((id, t.tobytes()), (id, t, []))[2].append((j, k))
    tris, face_id, index, loc = [], [], [0], TopLoc_Location()
    for id, _, members in runs.values():
        for j, k in members:
            f, at = body.face(j), {}
            mesh = BRep_Tool.Triangulation_s(f, loc)
            if mesh is None: raise EngineError('opencascade could not mesh a face')
            place = loc.Transformation()
            for e in _explore(f, TopAbs.TopAbs_EDGE):
                e = TopoDS.Edge_s(e)
                i, line = body.edges.FindIndex(e), BRep_Tool.PolygonOnTriangulation_s(e, mesh, loc)
                a, b = body.vertices.FindIndex(TopExp.FirstVertex_s(e)), body.vertices.FindIndex(TopExp.LastVertex_s(e))
                n, none = line.NbNodes(), BRep_Tool.Degenerated_s(e)
                for q in range(1, n + 1): at[line.Node(q)] = ('v', a) if q == 1 or none else ('v', b) if q == n else ('e', i, q)
            g = [weld(at.get(q, ('f', j, q)), mesh.Node(q).Transformed(place).Coord()) for q in range(1, mesh.NbNodes() + 1)]
            flip = f.Orientation() == TopAbs.TopAbs_REVERSED
            for q in range(1, mesh.NbTriangles() + 1):
                a, b, c = (g[x-1] for x in mesh.Triangle(q).Get())
                if a != b and b != c and c != a:
                    tris.append((a, c, b) if flip else (a, b, c))
                    face_id.append(k)
        index.append(3 * len(tris))
    out = Manifold(Mesh64(np.array(verts), np.array(tris, np.uint64), run_index=np.array(index, np.uint64),
        run_original_id=np.array([id for id, *_ in runs.values()], np.uint32),
        run_transform=np.array([t for _, t, _ in runs.values()]), face_id=np.array(face_id, np.uint64)))
    if out.status() != Error.NoError: raise EngineError(f'the mesh of this solid is not closed: {out.status().name}')
    return out

def _hush():
    """The STEP reader and writer print a lot"""
    from OCP.Message import Message, Message_PrinterOStream
    Message.DefaultMessenger_s().RemovePrinters(Message_PrinterOStream.get_type_descriptor_s())

PLAIN = 'SOLID', 'COMPOUND', 'SHELL'     # what a part without a name is called in a STEP file

def read_step(filename):
    """[(name, solids, color as #RRGGBB or None)] for each part, moved to its place in the assembly"""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Quantity import Quantity_Color
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorTool, XCAFDoc_DocumentTool, XCAFDoc_ShapeTool
    open(filename, 'rb').close()    # for the usual error if it isn't there
    _hush()
    doc = TDocStd_Document(TCollection_ExtendedString('XmlOcaf'))
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    r.SetColorMode(True)
    if r.ReadFile(str(filename)) != IFSelect_RetDone or not r.Transfer(doc): raise ValueError(f'{filename} is not a STEP file that opencascade can read')
    shapes, colors = (tool(doc.Main()) for tool in (XCAFDoc_DocumentTool.ShapeTool_s, XCAFDoc_DocumentTool.ColorTool_s))
    def name(label):
        n = TDataStd_Name()
        return n.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), n) else ''
    def color(*things):
        c = Quantity_Color()
        for x in things:
            for kind in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
                if (XCAFDoc_ColorTool.GetColor_s if isinstance(x, TDF_Label) else colors.GetColor)(x, kind, c): return Quantity_Color.ColorToHex_s(c).ToCString()
    out = []
    def walk(label, place, title, paint):
        part = TDF_Label()
        if XCAFDoc_ShapeTool.GetReferredShape_s(label, part):   # one use of a part
            walk(part, place.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(label)), next((n for n in (name(part), name(label)) if n and n not in PLAIN), title), color(label) or paint)
        elif XCAFDoc_ShapeTool.IsAssembly_s(label):
            uses = TDF_LabelSequence()
            XCAFDoc_ShapeTool.GetComponents_s(label, uses)
            for i in range(1, uses.Length() + 1): walk(uses.Value(i), place, title, paint or color(label))
        else:
            shape = XCAFDoc_ShapeTool.GetShape_s(label)
            solids = [s if _volume(s) > 0 else TopoDS.Solid_s(s.Reversed()) for s in _solids(shape)]
            if not solids: return warnings.warn(f'{title or "a part"} in {filename} has no solids, so it is left out')
            out.append((title or f'part {len(out) + 1}', [s.Moved(place) for s in solids], paint or color(label) or color(*solids, *_faces(solids[0]))))
    top = TDF_LabelSequence()
    shapes.GetFreeShapes(top)
    for i in range(1, top.Length() + 1): walk(top.Value(i), TopLoc_Location(), name(top.Value(i)), None)
    if not out: raise ValueError(f'{filename} has no solids')
    return out

def numbered(shapes, first=1):
    """One original, whose faces are named face1, face2 and so on"""
    shape = _compound(shapes)
    return _new(shape, tuple(f'face{first + k}' for k in range(_map(shape, TopAbs.TopAbs_FACE).Extent())))

def save_step(filename, parts):
    """parts: (name, body, color as #RRGGBB or None)"""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool, XCAFDoc_ShapeTool
    _hush()
    doc = TDocStd_Document(TCollection_ExtendedString('XmlOcaf'))
    shapes, colors = (tool(doc.Main()) for tool in (XCAFDoc_DocumentTool.ShapeTool_s, XCAFDoc_DocumentTool.ColorTool_s))
    inner, merged = {}, []
    def whole(shape):
        """Without the seams that booleans leave in flat and round faces. Names don't matter here. Uses of one part stay uses of one part"""
        for old, new in merged:
            if old.IsPartner(shape): break
        else:
            old = shape.Located(TopLoc_Location())
            new = _merge(old)
            if not _same(old, new): new = old
            merged.append((old, new))
        return new.Located(shape.Location()).Oriented(new.Orientation() if shape.Orientation() == old.Orientation() else TopAbs.TopAbs_REVERSED)
    wholes = [whole(body.solids[0] if len(body.solids) == 1 else body.shape) for _, body, _ in parts]
    for (name, _, color), shape in zip(parts, wholes):
        # One that is where it was made would only be the pattern for its moved copies, and not a part in the file
        if shape.Location().IsIdentity() and sum(shape.IsPartner(w) for w in wholes) > 1: shape = BRepBuilderAPI_Copy(shape).Shape()
        label = shapes.AddShape(shape, False)
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(str(name), True))
        part = TDF_Label()
        if XCAFDoc_ShapeTool.GetReferredShape_s(label, part): inner.setdefault(part.Tag(), (part, set()))[1].add(str(name))
        if color:
            c = [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]
            colors.SetColor(label, Quantity_Color(*c, Quantity_TOC_sRGB), XCAFDoc_ColorSurf)
    # A part that is moved from where it was made is one use of another, which should have the name too
    for part, names in inner.values():
        if len(names) == 1: TDataStd_Name.Set_s(part, TCollection_ExtendedString(*names, True))
    w = STEPCAFControl_Writer()
    if not w.Transfer(doc) or w.Write(str(filename)) != IFSelect_RetDone: raise EngineError(f'could not write {filename}')

Body.engine = Region.engine = sys.modules[__name__]
