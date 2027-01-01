"""Named surfaces: how they are tracked, selected and kept unambiguous.

Manifold remembers which original mesh each output triangle came from, and 
which flat face of it. So a name for each flat face of each primitive is enough
to name every triangle of a result, through any number of booleans.

A Solid carries a NameTable, which maps original ids to those names, and knows
which solids each piece came from. That is how `plate.faces.top` is found again 
in a part that plate was built into. No mesh is looked at until a face is used.

An engine with real faces has a simpler job: each face is tracked through each 
boolean, so there is no mesh at all. What the queries need from a solid is in 
Surfaces here, and in the class of that name in engines/opencascade.py. There, 
one face is a whole cylinder and one edge a whole circle.
"""
from functools import cached_property
from itertools import count
from numbers import Real
import numpy as np
from manifold3d import Manifold, Mesh64
from . import engines as _engines

_new_token = count(1).__next__


class NameConflict(ValueError):
    """One user-given name stands for two different things in a solid"""

class NameNotFound(LookupError):
    """A selector matched nothing in the solid it was used on"""

class FilletError(ValueError):
    """There is no such fillet or chamfer, or it could not be made"""


class Origin:
    """
    The faces of one original mesh, as (kind, name) pairs. `classify(corners)` 
    takes the (n, 3, 3) corners of its triangles, and names each of them
    """
    def __init__(self, manifold, kind, classify):
        self.manifold, self.kind, self.classify = manifold, kind, classify

    @cached_property
    def by_face(self):
        mesh = self.manifold.to_mesh64()
        verts = np.array(mesh.vert_properties)[:, :3]
        names = self.classify(verts[np.array(mesh.tri_verts, np.int64)])
        return {f: (self.kind, str(n)) for f, n in zip(np.array(mesh.face_id).tolist(), names)}

    def lookup(self, faces):
        return [self.by_face[f] for f in faces]


class Whole:
    """An original that is all one face"""
    def __init__(self, kind, name):
        self.pair = (kind, name)

    def lookup(self, faces):
        return [self.pair] * len(faces)


class Listed:
    """An original with names that are already known for each of its faces"""
    def __init__(self, by_face):
        self.by_face = by_face

    lookup = Origin.lookup


# What manifold makes itself, where a plane cuts a solid, is in no table
CUT = ((), (), Whole('cut', 'face'))


class NameTable:
    """
    ids:    original id -> (prefix, tokens, origin)
    tokens: prefix -> token, for each user-given name
    pieces: (original id, marks) -> transform, for each placed original

    A prefix is a tuple of the names given with `named`, outermost first. Each 
    call to `named` makes a new token, so that two solids that were separately
    given one name can be told apart. Primitives that were never named have no
    tokens, and are never in conflict.

    Marks are the history of a piece. It gets one when it is made, and one more 
    each time it is moved, bent or named. So a piece came from a solid if it has 
    all the marks of one of that solid's pieces.
    """
    __slots__ = ('ids', 'tokens', 'pieces')

    def __init__(self, ids=None, tokens=None, pieces=None):
        self.ids = ids or {}
        if tokens is None:
            tokens = {p[:n+1]: t for p, ts, _ in self.ids.values() for n, t in enumerate(ts)}
        self.tokens = tokens
        self.pieces = pieces or {}

    def entry(self, id):
        return self.ids.get(id, CUT)

    def moved(self, matrix):
        """The table after a move by a (4, 3) matrix, as in run_transform"""
        mark = _new_token()
        return NameTable(self.ids, self.tokens, {
            (id, marks | {mark}): _then(t, matrix) for (id, marks), t in self.pieces.items()})

    def marks(self, id, transform):
        """The marks of all pieces that are this original in this place"""
        near = [(np.abs(t - transform).max(), marks) 
            for (i, marks), t in self.pieces.items() if i == id]
        # The nearest, since rounding adds up over very many moves
        limit = min((d for d, _ in near), default=0) + 1e-6 * (1 + np.abs(transform).max())
        return [marks for d, marks in near if d <= limit]


# Transforms are (4, 3), and multiply a row [x, y, z, 1] from the right

STILL = np.eye(4, 3)

def _then(first, second):
    out = first @ second[:3]
    out[3] += second[3]
    return out

def _linear(m):
    return np.vstack((np.transpose(m), np.zeros(3)))

def translation(x, y, z):
    return np.vstack((np.eye(3), (x, y, z)))

def scaling(x, y, z):
    return _linear(np.diag((x, y, z)))

def rotation(x, y, z):
    (cx, cy, cz), (sx, sy, sz) = np.cos(np.radians((x, y, z))), np.sin(np.radians((x, y, z)))
    return _linear(np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
        @ np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
        @ np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx))))

def mirroring(x, y, z):
    n = np.array((x, y, z), float)
    length = np.linalg.norm(n)
    if length == 0: return np.zeros((4, 3)) # manifold gives nothing back
    return _linear(np.eye(3) - 2 * np.outer(n, n) / length**2)


def _runs(mesh):
    """
    (start, end, original id, transform) of each run of triangles. Manifold 
    keeps a run for an original even after its last triangle was cut away, so 
    those that are empty are left out
    """
    index = np.array(mesh.run_index, np.int64) // 3
    ids = np.array(mesh.run_original_id, np.int64)
    transforms = np.array(mesh.run_transform, np.float64)
    if len(transforms) != len(ids):
        transforms = np.tile(STILL, (len(ids), 1, 1))
    return [(int(index[r]), int(index[r+1]), int(ids[r]), transforms[r]) 
        for r in range(len(ids)) if index[r+1] > index[r]]


class Surfaces:
    """The triangles of a solid, grouped by the named surface they lie on"""
    def __init__(self, manifold, table):
        self.body = manifold
        mesh = manifold.to_mesh64()
        self.verts = np.array(mesh.vert_properties)[:, :3]
        self.tris = np.array(mesh.tri_verts, np.int64)
        if len(mesh.merge_from_vert):
            merge = np.arange(len(self.verts))
            merge[np.array(mesh.merge_from_vert, np.int64)] = np.array(mesh.merge_to_vert, np.int64)
            self.tris = merge[self.tris]
        self.face_id = np.array(mesh.face_id, np.int64)

        self.placed = []  # (original id, transform) of each placed original
        self.names = []   # (index in placed, (kind, name)) of each surface
        self.paths = []   # full path of each surface
        self.surface = np.zeros(len(self.tris), np.int64)  # of each triangle
        placed, surfaces = {}, {}
        for start, end, id, transform in _runs(mesh):
            key = (id, transform.tobytes())
            if key not in placed:
                placed[key] = len(self.placed)
                self.placed.append((id, transform))
            prefix, _, origin = table.entry(id)
            faces, inverse = np.unique(self.face_id[start:end], return_inverse=True)
            index = []
            for pair in origin.lookup(faces.tolist()):
                name = (placed[key], pair)
                if name not in surfaces:
                    surfaces[name] = len(self.names)
                    self.names.append(name)
                    self.paths.append((*prefix, *pair))
                index.append(surfaces[name])
            self.surface[start:end] = np.array(index)[inverse.ravel()]

    @cached_property
    def half_edges(self):
        """
        Each edge is used once in each direction, by the triangles beside it.
        Gives start, end, twin, left and right, and whether there is a twin
        """
        start, end = self.tris.ravel(), np.roll(self.tris, -1, axis=1).ravel()
        tri = np.repeat(np.arange(len(self.tris)), 3)
        n = len(self.verts)
        there, back = start * n + end, end * n + start
        order = np.argsort(there)
        twin = order[np.searchsorted(there, back, sorter=order).clip(max=len(order)-1)]
        return start, end, twin, tri, tri[twin], there[twin] == back

    def nearest_patch(self, mask, point):
        return _nearest_patch(self, mask, point)

    def edge_paths(self, mask):
        start, end = self.half_edges[:2]
        return [EdgePath(self.verts[p], closed, np.array(p))
            for p, closed in _chain(list(zip(start[mask].tolist(), end[mask].tolist())))]

    def on_path(self, path):
        """Which half edges lie on one of the paths"""
        a, b = path.vertices, np.roll(path.vertices, -1)
        if not path.closed: a, b = a[:-1], b[:-1]
        n = len(self.verts)
        start, end = self.half_edges[:2]
        return np.isin(np.minimum(start, end) * n + np.maximum(start, end), 
            np.minimum(a, b) * n + np.maximum(a, b))

    @cached_property
    def bends(self):
        """The cosine of the angle between the faces beside each half edge"""
        n = self.normals
        left, right = self.half_edges[3:5]
        real = n.any(1) # a triangle with no area has no direction
        return np.where(real[left] & real[right], np.sum(n[left] * n[right], 1), 1)

    @cached_property
    def normals(self):
        a, b, c = np.moveaxis(self.verts[self.tris], 1, 0)
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n, axis=1)
        return n / np.where(size > 0, size, 1)[:, None]


def build(verts, tris, group, face_id, tolerance, transforms=None):
    """A manifold where each group of triangles is an original with a new id"""
    n = int(group.max()) + 1
    order = np.argsort(group, kind='stable')
    ends = np.cumsum(np.bincount(group, minlength=n)) * 3
    base = Manifold.reserve_ids(n)
    return Manifold(Mesh64(
        verts, tris[order].astype(np.uint64),
        run_index=np.append(0, ends).astype(np.uint64),
        run_original_id=np.arange(base, base + n, dtype=np.uint32),
        run_transform=transforms,
        face_id=face_id[order].astype(np.uint64),
        tolerance=tolerance,
    )), base


def _face_names(s, face_id, surface):
    """Of each face_id, the (kind, name) of its surface"""
    faces, first = np.unique(face_id, return_index=True)
    return {f: s.names[i][1] for f, i in zip(faces.tolist(), surface[first].tolist())}


def _original_id(manifold):
    id = manifold.original_id()
    if id < 0:  # as for one that was made from a mesh
        ids = manifold.to_mesh64().run_original_id
        id = int(ids[0]) if len(ids) else -1
    return id


def _new_table(id, origin):
    return NameTable({id: ((), (), origin)}, {}, {(id, frozenset((_new_token(),))): STILL})


def _new_pieces(s, table, base, transforms=None):
    """Pieces for a solid whose placed originals were numbered anew from base"""
    mark = _new_token()
    return {(base + n, marks | {mark}): STILL if transforms is None else transforms[n]
        for n, (id, transform) in enumerate(s.placed) for marks in table.marks(id, transform)}


def _exact(body):
    """True for a body with real faces, and not triangles"""
    return not isinstance(body, Manifold)

def _mesh_only(body, what):
    if _exact(body):
        raise _engines.EngineError(f'{what} works on triangles, and this solid has exact faces. Ask for them with solid.meshed()')

def surfaces(body, table):
    """The faces of a solid, grouped by the named surface they belong to"""
    return _engines.of(body).surfaces(body, table)


def whole(manifold, kind, name='side'):
    """Names a new original that is all one surface"""
    return manifold, _new_table(_original_id(manifold), Whole(kind, name))


def tag(manifold, kind, classify, id=None):
    """Names the surfaces of a new original"""
    id = _original_id(manifold) if id is None else id
    if _exact(manifold):    # its engine knows what each face is
        return manifold, _new_table(id, Listed({f: (kind, name) for f, name in enumerate(manifold.own)}))
    return manifold, _new_table(id, Origin(manifold, kind, classify))


def split_flat(manifold, classify):
    """
    Gives flat faces that lie in one plane, and touch, separate ids where they 
    have separate names. Manifold sees such a pair as one face
    """
    if _exact(manifold):
        return manifold
    mesh = manifold.to_mesh64()
    tris = np.array(mesh.tri_verts, np.int64)
    if len(tris) == 0:
        return manifold
    verts = np.array(mesh.vert_properties)[:, :3]
    name = np.unique(classify(verts[tris]), return_inverse=True)[1].ravel()
    old = np.array(mesh.face_id, np.int64)
    face_id = np.unique(old * (name.max() + 1) + name, return_inverse=True)[1].ravel()
    return build(verts, tris, np.zeros(len(tris), np.int64), face_id, manifold.get_tolerance())[0]


def rename(manifold, table, name):
    """The same shape as new originals, with `name` before every name"""
    s = surfaces(manifold, table)
    if not s.names:
        return manifold, NameTable()
    group = np.array([p for p, _ in s.names])[s.surface]
    if _exact(manifold):
        result, base = manifold.renewed(group)
    else:
        result, base = build(s.verts, s.tris, group, s.face_id, manifold.get_tolerance())
    outer = _new_token()
    ids = {}
    for n, (id, _) in enumerate(s.placed):
        prefix, tokens, origin = table.entry(id)
        ids[base + n] = ((name, *prefix), (outer, *tokens), origin)
    return result, NameTable(ids, None, _new_pieces(s, table, base))


def warp(manifold, table, function):
    """
    Applies a function that bends a manifold. The result is made of new 
    originals, and doesn't count as the solid that it came from
    """
    _mesh_only(manifold, 'bending a shape')
    s = Surfaces(manifold, table)
    if not s.names:
        return function(manifold), NameTable()
    # Faces get new ids in a warp, so let each surface be an original meanwhile
    tolerance = manifold.get_tolerance()
    bent, base = build(s.verts, s.tris, s.surface, s.face_id, tolerance)
    bent = function(bent)
    mesh = bent.to_mesh64()
    if len(mesh.tri_verts) == 0:
        return bent, NameTable()
    surface, face_id = _surface_runs(mesh, base, len(s.names))

    group = np.array([p for p, _ in s.names])[surface]
    result, base = build(np.array(mesh.vert_properties)[:, :3], np.array(mesh.tri_verts, np.int64), 
        group, face_id, bent.get_tolerance())
    listed = Listed(_face_names(s, face_id, surface))
    fresh, ids = {}, {}
    for n, (id, _) in enumerate(s.placed):
        prefix, tokens, _ = table.entry(id)
        for t in tokens:
            if t not in fresh: fresh[t] = _new_token()
        ids[base + n] = (prefix, tuple(fresh[t] for t in tokens), listed)
    return result, NameTable(ids, None, _new_pieces(s, table, base))


def replace_mesh(manifold, table, verts, tris, parent):
    """
    Another mesh for the same shape, where `parent` is the triangle of 
    manifold's mesh that each new triangle lies on. It still counts as the 
    same solid. No triangle is ever merged with its neighbors
    """
    _mesh_only(manifold, 'refine_to_length()')
    s = Surfaces(manifold, table)
    if not s.names:
        return manifold, table
    return _still_the_same(s, table, verts, tris, s.surface[parent], np.arange(len(tris)), 0)


def simplify(manifold, table, tolerance):
    """Fewer triangles for what still counts as the same solid"""
    if _exact(manifold):    # only faces that were cut apart
        return manifold.simplify(), table
    s = Surfaces(manifold, table)
    if not s.names:
        return manifold.simplify(tolerance), table
    # Faces get new ids here too, so let each surface be an original meanwhile
    simple, base = build(s.verts, s.tris, s.surface, s.face_id, manifold.get_tolerance())
    simple = simple.simplify(tolerance)
    mesh = simple.to_mesh64()
    if len(mesh.tri_verts) == 0:
        return simple, NameTable()
    surface, face_id = _surface_runs(mesh, base, len(s.names))
    return _still_the_same(s, table, np.array(mesh.vert_properties)[:, :3], np.array(mesh.tri_verts, np.int64), 
        surface, face_id, simple.get_tolerance())


def _surface_runs(mesh, base, count):
    """The surface and face of each triangle, where each surface was an original"""
    surface = np.zeros(len(mesh.tri_verts), np.int64)
    for start, end, id, _ in _runs(mesh):
        surface[start:end] = id - base
    old = np.array(mesh.face_id, np.int64)
    return surface, np.unique(old * count + surface, return_inverse=True)[1].ravel()


def _still_the_same(s, table, verts, tris, surface, face_id, tolerance):
    """A new mesh for the solid that s is of"""
    listed = Listed(_face_names(s, face_id, surface))
    transforms = np.array([t for _, t in s.placed])
    group = np.array([p for p, _ in s.names])[surface]
    result, base = build(verts.astype(np.float64), tris, group, face_id, tolerance, transforms)
    return result, NameTable({base + n: (*table.entry(id)[:2], listed) 
        for n, (id, _) in enumerate(s.placed)}, None, _new_pieces(s, table, base, transforms))


def cube_sides(corners):
    n = np.cross(corners[:,1] - corners[:,0], corners[:,2] - corners[:,0])
    axis = np.argmax(np.abs(n), axis=1)
    positive = n[np.arange(len(n)), axis] > 0
    return np.array(['left', 'front', 'bottom', 'right', 'back', 'top'])[axis + 3 * positive]


def ends(corners):
    """For anything that stands between two flat ends along z"""
    z = corners[:, :, 2]
    lo, hi = z.min(), z.max()
    eps = (hi - lo) * 1e-9
    return np.where((z <= lo + eps).all(1), 'bottom', 
        np.where((z >= hi - eps).all(1), 'top', 'side'))


def revolve_ends(degrees):
    def classify(corners):
        x, y = corners[..., 0], corners[..., 1]
        eps = np.abs(corners).max() * 1e-9
        def at(angle):
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            return ((np.abs(y*c - x*s) <= eps) & (x*c + y*s >= -eps)).all(1)
        return np.where(at(0), 'start', np.where(at(degrees), 'end', 'side'))
    return classify


def sweep_ends(path, along):
    """For anything that stands between two flat ends across a path"""
    path, along = np.asarray(path, float), np.asarray(along, float)
    def classify(corners):
        eps = np.abs(corners - path[0]).max() * 1e-9
        def at(i): return (np.abs((corners - path[i]) @ along[i]) <= eps).all(1)
        middle = corners.mean(1)
        first = np.linalg.norm(middle - path[0], axis=1) < np.linalg.norm(middle - path[-1], axis=1)
        return np.where(at(0) & first, 'start', np.where(at(-1) & ~first, 'end', 'side'))
    return classify


def check_name(name):
    if not isinstance(name, str) or not name.isidentifier() or name[0] == '_' or name in RESERVED:
        raise ValueError(f'{name!r} would not work in x.faces.{name}. Use letters, digits '
            f'and _, and none of: {", ".join(sorted(RESERVED))}')
    return name


def _same_place(a, b):
    return np.allclose(a, b, rtol=1e-6, atol=1e-6)


def join(manifold, *tables):
    """
    The table for `manifold`, which was made from solids with these tables.
    Raises NameConflict if a user-given name has come to stand for two things.
    """
    def merge(dicts): return {k: v for d in dicts for k, v in d.items()}
    tokens = merge(t.tokens for t in tables)
    table = NameTable(merge(t.ids for t in tables), tokens, merge(t.pieces for t in tables))
    if len(tokens) == sum(len(t.tokens) for t in tables):
        return table

    # Two of them have a name in common. It may be the very same solid, or one that is
    # gone by now, so look at what is left
    live = manifold.placed() if _exact(manifold) else [(id, transform) for _, _, id, transform in _runs(manifold.to_mesh64())]
    seen = {}
    for id, transform in live:
        prefix, tokens, _ = table.entry(id)
        for n, token in enumerate(tokens):
            token0, transform0 = seen.setdefault(prefix[:n+1], (token, transform))
            if token != token0:
                why = 'was given to two different solids'
            elif not _same_place(transform, transform0):
                why = 'is on two copies in different places'
            else:
                continue
            name = '.'.join(prefix[:n+1])
            raise NameConflict(f'the name {name!r} {why}. '
                f'Name each copy, such as x.named({prefix[n] + "_2"!r})')
    alive = {id for id, _ in live}
    return NameTable({id: e for id, e in table.ids.items() if id in alive}, None,
        {key: t for key, t in table.pieces.items() if key[0] in alive})


# selectors

def _distance(point, corners):
    """Distance from a point to each of the (n, 3, 3) triangles"""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    best = np.full(len(corners), np.inf)
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    flat = area > 0
    n = n / np.where(flat, area, 1)[:, None]
    inside = flat.copy()
    for p, q in ((a, b), (b, c), (c, a)):
        e = q - p
        t = np.sum((point - p) * e, 1) / np.maximum(np.sum(e * e, 1), 1e-300)
        near = p + np.clip(t, 0, 1)[:, None] * e
        best = np.minimum(best, np.linalg.norm(point - near, axis=1))
        inside &= np.sum(np.cross(e, point - p) * n, 1) >= 0
    return np.where(inside, np.abs(np.sum((point - a) * n, 1)), best)


def _nearest_patch(s, mask, point):
    """Of the triangles in mask, those of the one connected piece of a surface 
    that is nearest to the point"""
    where = np.flatnonzero(mask)
    start = where[np.argmin(_distance(point, s.verts[s.tris[where]]))]
    of_surface = np.flatnonzero(mask & (s.surface == s.surface[start]))
    by_edge = {}
    for t in of_surface:
        for k in range(3):
            i, j = s.tris[t, k], s.tris[t, (k+1) % 3]
            by_edge.setdefault((min(i, j), max(i, j)), []).append(t)
    found, todo = {start}, [start]
    while todo:
        t = todo.pop()
        for k in range(3):
            i, j = s.tris[t, k], s.tris[t, (k+1) % 3]
            for u in by_edge[(min(i, j), max(i, j))]:
                if u not in found:
                    found.add(u)
                    todo.append(u)
    out = np.zeros(len(mask), bool)
    out[list(found)] = True
    return out


SHARP = 40      # degrees. Faces that bend less than this into each other look like one, unless something else is asked for


class Faces:
    """A selection made through `solid.faces`. Queries remember their source,
    so they can also find the surviving faces in a derived solid.

    - `a | b`: faces in either selection.
    - `a & b`: edges where the two selections meet.
    - `a @ size`: edges around these faces with a fillet or chamfer size.

    For queries spanning several bodies, call `part.faces(query)` before
    reading `names`, `triangles` or `surfaces`."""
    def __or__(self, other):
        if isinstance(other, Edges): return _Either(self, other)
        return _BothFaces(self, other) if isinstance(other, Faces) else NotImplemented

    def __and__(self, other):
        if isinstance(other, Edges): return _Common(self, other)
        return _Touching(self, other) if isinstance(other, Faces) else NotImplemented

    def __matmul__(self, size):
        return _Sized(self, size)

    def near(self, x=0, y=0, z=0):
        """Select the connected patch closest to `(x, y, z)`."""
        return _NearFace(self, (x, y, z))

    def sharp(self, angle=SHARP):
        """Select edges within these faces that bend more than `angle` degrees."""
        return _Sharp(self, angle)

    def _look(self):
        solid, *others = {id(s): s for s in self._sources()}.values()
        if others:
            raise TypeError(f'{self._text()} is a query over several solids. '
                'Use part.faces(query), with the solid to look in')
        s = surfaces(solid.manifold, solid.names)
        return s, self._mask(s, solid)

    _sized = False

    def _choice(self, s, solid):
        """The edges that end these faces"""
        mask = self._mask(s, solid)
        _, _, _, left, right, ok = s.half_edges
        edges = ok & (s.surface[left] != s.surface[right]) & (mask[left] | mask[right])
        return edges, np.full(len(ok), np.nan), edges & (s.bends >= np.cos(np.radians(SHARP + 1e-3)))

    def _paths(self, solid):
        s = surfaces(solid.manifold, solid.names)
        edges, _ = _edges(self, s, solid)
        return s.edge_paths(_once(s, edges & self._mask(s, solid)[s.half_edges[3]]))

    @property
    def names(self):
        """Sorted list of unique, fully qualified face names."""
        s, mask = self._look()
        return sorted({'.'.join(s.paths[i]) for i in np.unique(s.surface[mask])})

    @property
    def triangles(self):
        """Selected triangle corners as an (N, 3, 3) array. Manifold only."""
        s, mask = self._look()
        _mesh_only(s.body, 'faces.triangles')
        return s.verts[s.tris[mask]]

    @property
    def surfaces(self):
        """Descriptions of the selected exact surfaces, such as cylinder radii. OpenCascade only."""
        s, mask = self._look()
        if not _exact(s.body):
            raise _engines.EngineError('a manifold solid has only flat triangles. Use faces.triangles')
        return s.describe(mask)

    def __repr__(self):
        try:
            return f'Faces({", ".join(self.names)})'
        except NameNotFound as e:
            return f'Faces(none: {e})'
        except TypeError:
            return f'<query {self._text()}>'


class Named(Faces):
    """
    Faces of a solid by name. Each `.word` keeps those with that word in their 
    full name, in order, so `x.faces.boss.top` finds 'boss.cylinder.top'
    """
    def __init__(self, solid, words=()):
        self._from, self._words = solid, words

    def __getattr__(self, word):
        if word[0] == '_': # python and jupyter look for many of these
            raise AttributeError(word)
        return Named(self._from, (*self._words, word)) 

    def __getitem__(self, words):
        """The same with text, x.faces['boss.top']"""
        return Named(self._from, (*self._words, *words.split('.')))

    def __call__(self, query):
        """The faces of a query, as they are in this solid"""
        return _Found(self._from, query)

    def _text(self):
        return '.'.join(('faces', *self._words))

    def __dir__(self):
        words = {w for n in self.names for w in n.split('.')}
        return sorted(RESERVED | words - set(self._words))

    def _sources(self):
        return [self._from]

    def _has_words(self, path):
        rest = iter(path)
        return all(w in rest for w in self._words)

    def _mask(self, s, solid):
        named = np.array([self._has_words(p) for p in s.paths], bool)
        placed = np.ones(len(s.placed), bool)
        if solid is not self._from:
            mine = {marks for _, marks in self._from.names.pieces}
            for n, (id, transform) in enumerate(s.placed):
                placed[n] = any(m <= marks for marks in solid.names.marks(id, transform) for m in mine)
        of = np.array([p for p, _ in s.names], np.int64)
        mask = (named & placed[of])[s.surface] if len(of) else np.zeros(0, bool)
        if not mask.any():
            self._explain(s, solid, placed)
        return mask

    def _explain(self, s, solid, placed):
        what = self._text()
        def listed(names):
            names = sorted({'.'.join(p) for p in names})
            more = f' and {len(names) - 40} more' if len(names) > 40 else ''
            return (', '.join(names[:40]) or 'no faces') + more
        if solid is self._from:
            raise NameNotFound(f'there is no {what} in this solid. It has: {listed(s.paths)}')
        own = surfaces(self._from.manifold, self._from.names)
        if not any(self._has_words(p) for p in own.paths):
            raise NameNotFound(f'there is no {what} in the solid it was picked from. '
                f'That has: {listed(own.paths)}')
        left = [p for p, (n, _) in zip(s.paths, s.names) if placed[n]]
        raise NameNotFound(f'{what} was picked from a solid of which this one has '
            f'{listed(left)}. It was cut away, or never joined')


class _Found(Faces):
    """The faces of a query in one solid"""
    def __init__(self, solid, query):
        self._from, self._query = solid, query

    def _sources(self):
        return [self._from]

    def _text(self):
        return f'faces({self._query._text()})'

    def _mask(self, s, solid):
        mask = self._query._mask(s, solid)
        if solid is not self._from: # only what came by way of this one
            mask = mask & Named(self._from)._mask(s, solid)
        return mask


class _BothFaces(Faces):
    def __init__(self, a, b):
        self._a, self._b = a, b

    def _sources(self):
        return self._a._sources() + self._b._sources()

    def _text(self):
        return f'({self._a._text()} | {self._b._text()})'

    def _mask(self, s, solid):
        return self._a._mask(s, solid) | self._b._mask(s, solid)


class _NearFace(Faces):
    def __init__(self, faces, point):
        self._faces, self._point = faces, point

    def _sources(self):
        return self._faces._sources()

    def _text(self):
        return f'{self._faces._text()}.near{self._point}'

    def _mask(self, s, solid):
        return s.nearest_patch(self._faces._mask(s, solid), np.array(self._point, float))


class Edges:
    """An edge query. Use `part.edges(query)` to get paths, or pass the
    query directly to `part.fillet()` or `part.chamfer()`.

    - `a | b`: edges selected by either query.
    - `a & b`: edges selected by both queries.
    - `a @ size`: set a size for both sides of each edge.

    Faces in an edge query stand for their boundaries. A size assigned to
    faces applies only on their side. Later sizes override earlier ones."""
    _sized = False      # whether there is a size anywhere in it

    def __or__(self, other):
        if not isinstance(other, (Edges, Faces)): return NotImplemented
        plain = isinstance(other, Edges) and not (self._sized or other._sized)
        return _BothEdges(self, other) if plain else _Either(self, other)

    def __and__(self, other):
        return _Common(self, other) if isinstance(other, (Edges, Faces)) else NotImplemented

    def __matmul__(self, size):
        return _Sized(self, size)

    def _choice(self, s, solid):
        """
        Three arrays with a place for each half edge, which speaks for the side of its edge on its left: whether the edge
        is in the choice, what size that side has or nan, and whether it is only here since it is round a face, but
        hardly bends. Those are left out in the end, unless something else asks for them too
        """
        edges = self._mask(s, solid)
        edges = edges | edges[s.half_edges[2]]
        return edges, np.full(len(edges), np.nan), np.zeros(len(edges), bool)

    def near(self, x=0, y=0, z=0):
        """Keep the edge path nearest to `(x, y, z)`."""
        return _NearEdge(self, (x, y, z))

    def _paths(self, solid):
        s = surfaces(solid.manifold, solid.names)
        return s.edge_paths(self._mask(s, solid))

    def __repr__(self):
        return f'<query {self._text()}>'

    def __getattr__(self, name):
        hint = f'. {self!r} has no edges itself. Use part.edges(query)' if name == 'edges' else ''
        raise AttributeError(f'a query for edges has no {name!r}{hint}')


class _Touching(Edges):
    def __init__(self, a, b):
        self._a, self._b = a, b

    def _text(self):
        return f'({self._a._text()} & {self._b._text()})'

    def _mask(self, s, solid):
        a, b = self._a._mask(s, solid), self._b._mask(s, solid)
        _, _, _, left, right, ok = s.half_edges
        ok = ok & (s.surface[left] != s.surface[right]) & a[left] & b[right]
        # Where both faces are in both choices, count the edge once
        ok &= ~(a[right] & b[left] & (s.surface[left] > s.surface[right]))
        if not ok.any():
            raise NameNotFound('both faces are in this solid, but they do not touch')
        return ok


class _Sharp(Edges):
    def __init__(self, faces, angle):
        self._faces, self._angle = faces, angle

    def _text(self):
        return f'{self._faces._text()}.sharp({self._angle})'

    def _mask(self, s, solid):
        mask = self._faces._mask(s, solid)
        _, _, twin, left, right, ok = s.half_edges
        ok = ok & (np.arange(len(ok)) < twin) & mask[left] & mask[right]
        # A little more, so that a 12-sided circle has no edges over 30 degrees
        ok &= s.bends < np.cos(np.radians(self._angle + 1e-3))
        if not ok.any():
            raise NameNotFound(f'no edge within these faces bends by more than {self._angle} degrees')
        return ok


class _BothEdges(Edges):
    def __init__(self, a, b):
        self._a, self._b = a, b

    def _text(self):
        return f'({self._a._text()} | {self._b._text()})'

    def _mask(self, s, solid):
        ok = self._a._mask(s, solid) | self._b._mask(s, solid)
        twin = s.half_edges[2]
        return ok & ~(ok[twin] & (np.arange(len(ok)) > twin))


class _NearEdge(Edges):
    def __init__(self, edges, point):
        self._edges, self._point = edges, point

    def _text(self):
        return f'{self._edges._text()}.near{self._point}'

    def _mask(self, s, solid):
        ok = self._edges._mask(s, solid)
        return ok & s.on_path(min(s.edge_paths(ok), key=lambda e: e.distance(self._point)))

    def _choice(self, s, solid):
        edges, _, _ = super()._choice(s, solid)
        return edges, np.where(edges, self._edges._choice(s, solid)[1], np.nan), np.zeros(len(edges), bool)


class _Mixed(Edges):
    """Two choices together, of which either may have sizes or be of faces"""
    def __init__(self, a, b):
        self._a, self._b = a, b
        self._sized = a._sized or b._sized

    def _text(self):
        return f'({self._a._text()} {self._sign} {self._b._text()})'

    def _choice(self, s, solid):
        (a, x, v), (b, y, w) = self._a._choice(s, solid), self._b._choice(s, solid)
        edges, faint = self._join(a, b, v, w)
        if not edges.any(): raise NameNotFound(f'no edge is in both {self._a._text()} and {self._b._text()}')
        return edges, np.where(edges, np.where(np.isnan(y), x, y), np.nan), faint

    def _mask(self, s, solid):
        return _once(s, _edges(self, s, solid)[0])


class _Either(_Mixed):
    _sign = '|'

    def _join(self, a, b, faint_a, faint_b):
        return a | b, (a | b) & ~(a & ~faint_a) & ~(b & ~faint_b)


class _Common(_Mixed):
    _sign = '&'

    def _join(self, a, b, faint_a, faint_b):
        return a & b, np.zeros(len(a), bool)    # two choices agree on these, so they are no accident


class _Sized(Edges):
    _sized = True
    __array_ufunc__ = None      # or numpy numbers would try to do the sums below themselves

    def __init__(self, query, size):
        if query._sized: raise TypeError(f'{query._text()} already has a size')
        self._query, self._size = query, _positive(size, 'an edge')

    def _text(self):
        return f'{self._query._text()} @ {self._size:g}'

    def _choice(self, s, solid):
        edges, size, faint = self._query._choice(s, solid)
        side = self._query._mask(s, solid)[s.half_edges[3]] if isinstance(self._query, Faces) else True
        size[edges & side] = self._size
        return edges, size, faint

    def _mask(self, s, solid):
        if isinstance(self._query, Edges): return self._query._mask(s, solid)
        return _once(s, _edges(self, s, solid)[0])

    def _no_sums(self, other):
        """@ comes before / and + in python, so that x @ r/2 is (x @ r)/2"""
        raise TypeError(f'put the size in brackets, such as {self._query._text()} @ (r/2)')

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _no_sums
    __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = __lshift__ = __rshift__ = _no_sums


def _positive(size, what):
    if not isinstance(size, Real): raise TypeError(f'the size of {what} is one number, not {size!r}')
    if not 0 < size < float('inf'): raise ValueError(f'{what} needs a size over 0, not {size}')
    return float(size)

def _once(s, edges):
    """Only one of the two half edges of each edge"""
    twin = s.half_edges[2]
    return edges & ~(edges[twin] & (np.arange(len(edges)) > twin))

def _edges(query, s, solid):
    """Both half edges of all that a query finds, and the size that each has on its left"""
    edges, size, faint = query._choice(s, solid)
    edges = edges & ~faint
    if not edges.any(): raise NameNotFound(f'no edge round {query._text()} bends by more than {SHARP} degrees')
    return edges, size

def edge_sizes(query, s, solid, r, kind):
    """
    What a fillet or chamfer needs to know of a query: which half edges it finds, and the size on the left of each. Sides 
    without one get r, or without that, the size of the other side
    """
    if not isinstance(query, (Faces, Edges)):
        raise TypeError(f'{kind} needs a query for edges, such as a.faces.top & b.faces.side, or a.faces.sharp(), not {query!r}')
    if r is not None: r = _positive(r, f'a {kind}')
    edges, size = _edges(query, s, solid)
    other = size[s.half_edges[2]]
    size = np.where(np.isnan(size), other if r is None else r, size)
    if np.isnan(size[edges]).any():
        raise ValueError(f'{query._text()} has edges without a size. Give r, or put a size on them, such as query @ 2')
    if kind == 'fillet' and (size != size[s.half_edges[2]])[edges].any():
        raise NotImplementedError('fillets with two different sizes on one edge, which are elliptic, are not implemented. '
            'chamfer() can do it')
    return edges, size

def one_size(sizes, kind):
    """Checks the (left, right) sizes of edges that run on smoothly from one to the next"""
    if len(set(sizes)) > 1:
        raise NotImplementedError(f'a {kind} with a size that changes along a smooth run of edges is not implemented. '
            f'This one has {" and ".join("/".join(f"{x:g}" for x in s) for s in sorted(set(sizes))[:3])}')


# These are no names for a solid, since x.faces.near is something else
RESERVED = {n for c in (Faces, Edges) for n in dir(c) if n[0] != '_'}


def _chain(edges, which=False):
    """Joins directed edges into paths. They end where three or more meet.
    With `which`, also gives the edges in each"""
    at = {}
    for e, (i, j) in enumerate(edges):
        at.setdefault(i, []).append(e)
        at.setdefault(j, []).append(e)
    used = [False] * len(edges)
    paths = []

    def walk(v, e):
        path, forward, walked = [v], 0, []
        while True:
            used[e] = True
            walked.append(e)
            i, j = edges[e]
            forward += 1 if i == path[-1] else -1
            path.append(j if i == path[-1] else i)
            v = path[-1]
            if v == path[0] or len(at[v]) != 2:
                break
            e = next(x for x in at[v] if x != e)
        closed = path[0] == path[-1]
        if closed: path = path[:-1]
        if forward < 0: path, walked = path[::-1], walked[::-1]
        paths.append((path, closed, walked) if which else (path, closed))

    for v in at:
        if len(at[v]) != 2:
            for e in at[v]:
                if not used[e]: walk(v, e)
    for e, (i, j) in enumerate(edges):
        if not used[e]: walk(i, e)
    return paths


class EdgePath:
    """One path returned by `Solid.edges()`. `points` is an (N, 3) array
    in traversal order. If `closed`, the last point connects back to the
    first without repeating it. For `a & b`, faces from `a` lie on the
    left when viewed from outside."""
    def __init__(self, points, closed, vertices=None):
        self.points, self.closed, self.vertices = points, closed, vertices

    def segments(self):
        """Return arrays of segment starts and ends, including the closing segment if present."""
        p = self.points
        return (p, np.roll(p, -1, axis=0)) if self.closed else (p[:-1], p[1:])

    def length(self):
        """Sum the lengths of all segments."""
        a, b = self.segments()
        return float(np.linalg.norm(b - a, axis=1).sum())

    def distance(self, point):
        """Shortest distance from a 3D point to any segment of the path."""
        a, b = self.segments()
        return float(_distance(np.array(point, float), np.stack((a, b, b), axis=1)).min())

    def __len__(self):
        return len(self.points)

    def __repr__(self):
        kind = 'closed' if self.closed else 'open'
        return f'EdgePath({len(self)} points, {kind}, length {self.length():.4g})'


def stitched(s, table, verts, tris, parent, kind):
    """Keep the placement and names of surviving faces. The last triangles are a new surface, if there are more than parents."""
    surface = s.surface[parent]
    group = np.array([p for p, _ in s.names])[surface]
    extra = len(s.placed)
    group = np.r_[group, np.full(len(tris)-len(parent), extra, int)]
    transforms = np.array([t for _, t in s.placed] + [STILL])
    faces = np.arange(len(tris))
    result, base = build(verts, tris, group, faces, 0, transforms[:group.max()+1])
    listed = Listed(_face_names(s, faces[:len(parent)], surface))
    ids = {base+i: (*table.entry(id)[:2], listed) for i, (id, _) in enumerate(s.placed) if i <= group.max()}
    if len(tris) == len(parent): return result, NameTable(ids, None, _new_pieces(s, table, base, transforms))
    ids[base+extra] = ((), (), Whole(kind, 'side'))
    pieces = _new_pieces(s, table, base, transforms)
    pieces[base+extra, frozenset((_new_token(),))] = STILL
    return result, NameTable(ids, None, pieces)
