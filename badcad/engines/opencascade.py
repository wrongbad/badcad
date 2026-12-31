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
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (BRepBuilderAPI_GTransform, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid, BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Sewing, BRepBuilderAPI_Transform)
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset, BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol, BRepPrimAPI_MakeSphere)
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GC import GC_MakeArcOfCircle
from OCP.GProp import GProp_GProps
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape
from OCP.gp import gp_Ax1, gp_Ax2, gp_Circ, gp_Dir, gp_GTrsf, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from . import EngineError
from ..path import Arc

NAME = 'opencascade'

FUZZ = 1e-5         # mm. Booleans join faces and edges that are this close
NEARLY = 1e-8, 2e-3 # radians. See _warn_nearly_parallel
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

def _volume(shape): return _measure(BRepGProp.VolumeProperties_s, shape).Mass()
def _area(shape): return _measure(BRepGProp.SurfaceProperties_s, shape).Mass()

def _at(p): return np.array((p.X(), p.Y(), p.Z()))

def _transform(shape, m):
    """The shape after a 3x4 matrix"""
    m = np.asarray(m, float)
    turn = m[:, :3]
    size = abs(np.linalg.det(turn)) ** (1/3)
    if size == 0: return _compound([])
    if np.allclose(turn @ turn.T, size**2 * np.eye(3), atol=1e-9 * size**2, rtol=0):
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

def sphere(r, fn=0): return _new(BRepPrimAPI_MakeSphere(float(r)).Shape())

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
    return Body(shape, _follow(shape, api, bodies))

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

def _sections(wires, ends=('bottom', 'top')):
    """A solid through closed wires, straight from each to the next"""
    t = BRepOffsetAPI_ThruSections(True, True, 1e-6)
    t.CheckCompatibility(False)
    for w in wires: t.AddWire(w)
    t.Build()
    shape = t.Shape()
    if _volume(shape) < 0: shape = shape.Reversed()
    return _own(shape, **{ends[0]: t.FirstShape(), ends[1]: t.LastShape()})

def _outline(region):
    wires = _wires(region.shape)
    if len(wires) != 1: raise ValueError('this needs a shape with one outline, and no holes')
    return wires[0]

def loft(shapes, heights, match='arc'):
    lift = lambda z: np.column_stack((np.eye(3), (0, 0, z)))
    return _sections([TopoDS.Wire_s(_transform(_outline(s), lift(z))) for s, z in zip(shapes, heights)])

def sweep(shape, p, t, r, ang, closed=False):
    if closed: raise _no('closed sweep()')
    wire, places = _outline(shape), []
    for o, z, x, a in zip(p, t, r, ang):
        y = np.cross(z, x)
        places.append(TopoDS.Wire_s(_transform(wire, np.column_stack((cos(a) * x + sin(a) * y, cos(a) * y - sin(a) * x, z, o)))))
    return _sections(places, ('start', 'end'))

def fillet(part, query, r, sharp=40, uneven=None, fn=0, kind='fillet'):
    from .. import names
    from ..badcad import Solid
    if not isinstance(query, names.Edges):
        raise TypeError(f'{kind} needs edges, such as a.faces.top & b.faces.side, or a.faces.sharp()')
    if not r > 0: raise ValueError(f'a {kind} needs a radius over 0, not {r}')
    s = Surfaces(part.manifold, part.names)
    mask = query._mask(s, part) & (s.bends < 1 - 1e-6)
    if not mask.any(): raise names.FilletError('the faces along these edges are already smooth')
    picked = {int(s.edge_of[h]): acos(float(np.clip(s.bends[h], -1, 1))) for h in np.flatnonzero(mask)}
    body = _rounded(part.manifold, picked, r, kind)
    id = body.new_id
    return Solid(body, names.join(body, part.names, names._new_table(id, names.Whole(kind, 'side'))))

def _rounded(body, edges, r, kind):
    """Rounds or bevels edges, given as {edge: bend}"""
    from ..names import FilletError
    api = BRepFilletAPI_MakeFillet(body.shape) if kind != 'chamfer' else BRepFilletAPI_MakeChamfer(body.shape)
    for e, bend in edges.items():
        if api.Contour(body.edge(e)): continue  # it came along with one that it runs on from
        api.Add(float(r if kind != 'chamfer' else r * tan(bend / 2)), body.edge(e))
    try: api.Build()
    except Exception as e: raise FilletError(f'opencascade could not make this {kind}') from e
    if not api.IsDone(): raise FilletError(f'opencascade could not make this {kind}. Is {r} too large for the faces beside it?')
    shape, id = _compound(_solids(api.Shape())), Manifold.reserve_ids(1)
    out = Body(shape, _follow(shape, api, [body], (id, STILL, 0)))
    out.new_id = id
    return out

def extrude_edges(shape, height, c, style, top, bottom, fn=0):
    plan = shape.offset(-c, JoinType.Round, 2, 0).offset(c, JoinType.Round, 2, 0)
    solid = _new(BRepPrimAPI_MakePrism(plan.shape, gp_Vec(0, 0, float(height))).Shape())
    s, edges = Surfaces(solid), {}
    for h in range(len(s.bends)):
        n = _normal(solid.face(s.half_edges[3][h]))
        if s.bends[h] < 0.5 and (top and n[2] > 0.5 or bottom and n[2] < -0.5): edges[int(s.edge_of[h])] = pi / 2
    return _ends(_rounded(solid, edges, c, 'chamfer' if style == 'chamfer' else 'fillet').shape)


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
        if join_type == JoinType.Square: raise _no("offset() with square joins")
        if not self._n or delta == 0: return self
        def grown(wire, by):
            o = BRepOffsetAPI_MakeOffset(_face(wire), GeomAbs.GeomAbs_Arc if join_type == JoinType.Round else GeomAbs.GeomAbs_Intersection, False)
            o.Perform(float(by), 0.0)
            if not o.IsDone(): raise EngineError(f'opencascade could not offset this shape by {delta}')
            return Region() if o.Shape().IsNull() else _fill(_wires(o.Shape()))
        out = []
        for f in _faces(self.shape):    # one outline at a time, since a ring as a whole may fail
            outer = BRepTools.OuterWire_s(f)
            holes = [w for w in _wires(f) if not w.IsSame(outer)]
            out.append(boolean_shapes([grown(outer, delta), *(grown(w, -delta) for w in holes)], OpType.Subtract))
        return boolean_shapes(out, OpType.Add)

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

def _wire(outline):
    """A closed wire through points and Arcs"""
    steps, here = [], None
    def go(p):
        nonlocal here
        p = np.array(p, float)
        if here is not None and np.hypot(*(p - here)) > 1e-6: steps.append((here, p, None))
        if here is None or np.hypot(*(p - here)) > 1e-6: here = p
    items = list(outline)
    for item in items:
        if not isinstance(item, Arc): go(item)
        else:
            go(item.p)
            steps.append((here, item.q, item.at(0.5)))
            here = item.q
    first = items[0].p if isinstance(items[0], Arc) else np.array(items[0], float)
    go(first)
    if len(steps) < 2: raise ValueError('an outline needs an area')
    at = [BRepBuilderAPI_MakeVertex(gp_Pnt(float(p[0]), float(p[1]), 0)).Vertex() for p, _, _ in steps]
    edges = []
    for (p, q, mid), a, b in zip(steps, at, at[1:] + at[:1]):
        if mid is None: edges.append(BRepBuilderAPI_MakeEdge(a, b).Edge())
        else:
            curve = GC_MakeArcOfCircle(*(gp_Pnt(float(x[0]), float(x[1]), 0) for x in (p, mid, q))).Value()
            edges.append(BRepBuilderAPI_MakeEdge(curve, a, b).Edge())
    return _join(edges)

def polygons(outlines, rule=FillRule.EvenOdd):
    outlines = [o for o in outlines if len(o)]
    return _fill([_wire(o) for o in outlines]) if outlines else Region()

def circle(r, fn=0, outer=False):
    edge = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), float(r))).Edge()
    return Region(_face(BRepBuilderAPI_MakeWire(edge).Wire()))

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

def save_step(filename, parts):
    """parts: (name, body, color as #RRGGBB or None)"""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Message import Message, Message_PrinterOStream
    from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_ColorSurf, XCAFDoc_DocumentTool
    Message.DefaultMessenger_s().RemovePrinters(Message_PrinterOStream.get_type_descriptor_s())    # it is very chatty
    doc = TDocStd_Document(TCollection_ExtendedString('XmlOcaf'))
    shapes, colors = (tool(doc.Main()) for tool in (XCAFDoc_DocumentTool.ShapeTool_s, XCAFDoc_DocumentTool.ColorTool_s))
    for name, body, color in parts:
        shape = body.solids[0] if len(body.solids) == 1 else body.shape
        label = shapes.AddShape(shape, False)
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(str(name)))
        if color:
            c = [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]
            colors.SetColor(label, Quantity_Color(*c, Quantity_TOC_sRGB), XCAFDoc_ColorSurf)
    w = STEPCAFControl_Writer()
    if not w.Transfer(doc) or w.Write(str(filename)) != IFSelect_RetDone: raise EngineError(f'could not write {filename}')

Body.engine = Region.engine = sys.modules[__name__]
