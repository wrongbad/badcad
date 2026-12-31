"""
Rounds edges with a rolling ball, on flat and curved faces, inside and outside.

A ball of radius r rolls along the edge and touches the faces on both sides. 
Where it goes from one flat facet of the mesh to the next, there is a slice: an
arc from one contact to the other. The slices make a tool, which is cut off an 
outside edge or added to an inside edge. For a chamfer, a slice goes straight from
one contact to the other.

There are three choices, all of them arguments of `fillet`: which bends are 
sharp, which folds are only an uneven face, and how fine the arcs are. The 
numbers below are not choices. They only keep rounding errors away, in units of
r, and the shape does not depend on them.
"""
import heapq
import itertools
import numpy as np
from .names import FilletError
from manifold3d import Manifold, Mesh64, OpType, Error, get_circular_segments
from . import names as _names

ROUND = 1e-6    # closer than this is the same place
FINE = 1e-4     # nobody sees anything smaller
OVERLAP = .004  # how far a tool goes on past the faces, so that no two surfaces coincide
REACH = 10      # how far a tool goes on past the end of its edge, before it is cut to shape
PARALLEL = 1 - (10*ROUND)**2


def fillet(part, query, r, sharp=40, uneven=None, fn=0, kind='fillet'):
    if not isinstance(query, _names.Edges):
        raise TypeError(f'{kind} needs edges, such as a.faces.top & b.faces.side, or a.faces.sharp()')
    s = _names.Surfaces(part.manifold, part.names)
    mask = query._mask(s, part)
    start, end, _, left, right, _ = s.half_edges
    a, b = s.verts[start[mask]], s.verts[end[mask]]
    size = Size(r, kind, query, np.vstack([a + (b-a)*t for t in np.linspace(0, 1, 9)]))
    bend = np.arccos(np.clip((s.normals[left] * s.normals[right]).sum(1)[mask].min(), -1, 1))
    job = _Job(size, np.cos(np.radians(sharp)), size.least/10 if uneven is None else uneven,
        fn or get_circular_segments(size.most), bend, kind)
    before, best, failed = _shape(part.manifold), None, None
    # Slices that follow the creases of the mesh give clean rims. But crumpled faces have no order to follow, which 
    # may leave crumbs or tunnels. So if the part gets more or fewer pieces or tunnels, compare with plain slices
    # Distances along the faces need no ball, and so no order
    for follow in (False,) if size.pair else (True, False):
        job.follow = follow
        try:
            new = job.fillet(part, mask)
        except FilletError as e:
            failed = failed or e
            continue
        change = sum(abs(x - y) for x, y in zip(_shape(new.manifold), before))
        if best is None or change < best[0]: best = change, new
        if not change: break
    if best is None: raise failed
    return best[1]


class Size:
    """How large it is at each place: the radius of the ball, or for a chamfer perhaps two distances from the edge"""
    def __init__(self, r, kind, query, points):
        """`points` are some of the edge, enough to find the smallest and the largest size"""
        self.r, self.kind, self.varies, self.pair = r, kind, callable(r), None
        found = np.array([self(p) for p in (points if self.varies else points[:1])])
        self.least, self.most = float(found.min()), float(found.max())
        if self.pair and not query._has_sides and (found[:, 0] != found[:, 1]).any():
            raise TypeError(f'{query._text()} does not say which face comes first, for two distances. Use a & b')

    def __call__(self, p):
        x = np.asarray(self.r(p) if self.varies else self.r, float)
        if self.pair is None: self.pair = x.ndim > 0
        if x.shape != ((2,) if self.pair else ()) or self.pair and self.kind != 'chamfer':
            needs = 'one size or two' if self.kind == 'chamfer' else 'one radius'
            raise TypeError(f'a {self.kind} needs {needs}, not {x}')
        if not (x > 0).all() or np.isinf(x).any():
            raise ValueError(f'a {self.kind} needs a size over 0, not {x}{f" as at {_at(p)}" if self.varies else ""}')
        return x if self.pair else float(x)


def _shape(manifold):
    """The number of pieces, and of tunnels through them"""
    n = len(manifold.decompose())
    return n, manifold.genus() + n - 1


# small helpers

def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)

def _units(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1), 1e-300)[..., None]

def _at(p):
    return '({:.4g}, {:.4g}, {:.4g})'.format(*p)

def _slerp(a, b, t):
    w = np.arccos(np.clip(a @ b, -1, 1))
    return a if w < ROUND else (np.sin((1-t)*w)*a + np.sin(t*w)*b) / np.sin(w)

def _along(a, d, x):
    """How far along each line from a to a+d is nearest to x, from 0 to 1"""
    return np.clip(((x-a)*d).sum(-1) / np.maximum((d*d).sum(-1), 1e-300), 0, 1)

def _solid(manifold, names):
    from .badcad import Solid
    if manifold.status() != Error.NoError: raise FilletError(f'the result is no closed shape: {manifold.status().name}')
    return Solid(manifold, names)

def _new(manifold, kind):
    return _solid(*_names.whole(manifold.as_original(), kind))

def _backwards(slices):
    return [{**s, 'tan': -s['tan'], 'a': s['b'], 'b': s['a'], **({'arc': s['arc'][::-1]} if 'arc' in s else {}),
        'into_a': s.get('into_b'), 'into_b': s.get('into_a')}
        for s in slices[::-1]]

def _far(slices):
    """How far the ball has come at each slice"""
    c = np.array([s['c'] for s in slices])
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]

def _at_length(slices, x):
    """The slice that far on, or before the first one, and the way that the ball goes there"""
    s = slices[0]
    if x <= 0:
        moved = {z: s[z] + x*s['tan'] for z in ('c', 'a', 'b', 'arc') if z in s}
        return {**s, **moved, 'way': s['tan']}
    far = _far(slices)
    j = min(max(int(np.searchsorted(far, x)), 1), len(far)-1)
    s, t = slices[j-1], slices[j]
    u = (x - far[j-1])/max(far[j] - far[j-1], 1e-300)
    between = {z: s[z]*(1-u) + t[z]*u for z in ('p', 'c', 'a', 'b', 'r', 'arc') if z in s and z in t}
    return {'tan': s['tan'], **between, 'bulge': max(s['bulge'], t['bulge']), 'way': _unit(t['c'] - s['c'])}

def _nearest(tris, x):
    """The nearest point of each triangle, and how far that is"""
    a, d = tris, np.roll(tris, -1, axis=1) - tris
    rim = a + _along(a, d, x)[..., None]*d
    away = np.linalg.norm(rim - x, axis=2)
    i = np.arange(len(tris)), away.argmin(1)
    n = _units(np.cross(d[:, 0], d[:, 1]))
    q = x - ((x - a[:, 0])*n).sum(1)[:, None]*n
    inside = ((np.cross(d, q[:, None] - a)*n[:, None]).sum(2) >= 0).all(1)
    q = np.where(inside[:, None], q, rim[i])
    return np.linalg.norm(q - x, axis=1), q

def _closed_mesh(verts, tris):
    tris = np.array(tris, np.uint64)
    m = Manifold(Mesh64(verts, tris))
    if m.volume() < 0: m = Manifold(Mesh64(verts, tris[:, ::-1].copy()))
    if m.is_empty(): raise FilletError(f'the tool is no closed shape: {m.status()}')
    return m

def _groups(n, a, b):
    """Numbers n things so that a[i] and b[i] have the same number"""
    group = np.arange(n)
    while True:
        new = group.copy()
        np.minimum.at(new, a, group[b])
        np.minimum.at(new, b, group[a])
        new = new[new]
        if (new == group).all(): return group
        group = new

def _joined_corners(manifold, near):
    """
    Rounding can leave two corners in one place, and then the edges between and beside them lead astray. This makes 
    them one, and each face keeps its number, by which it has its name. simplify() alone only does so for the nearest
    """
    mesh = manifold.to_mesh64()
    V, T, face = np.array(mesh.vert_properties), np.array(mesh.tri_verts).astype(np.int64), np.array(mesh.face_id)
    count = np.diff(np.array(mesh.run_index).astype(np.int64))//3
    run = np.repeat(np.arange(len(count)), count)
    to = np.arange(len(V))
    if len(mesh.merge_from_vert): to[np.array(mesh.merge_from_vert).astype(int)] = np.array(mesh.merge_to_vert).astype(int)
    T = to[T]
    while True:    # to join two can bring another one near
        a, b = T.ravel(), np.roll(T, -1, axis=1).ravel()
        short = np.linalg.norm(V[a, :3] - V[b, :3], axis=1) < near
        if not short.any(): break
        T = _groups(len(V), a[short], b[short])[T]
        keep = (T != np.roll(T, 1, axis=1)).all(1)
        T, run, face = T[keep], run[keep], face[keep]
    ends = np.r_[0, np.cumsum(np.bincount(run, minlength=len(count)))]*3
    return Manifold(Mesh64(V, T.astype(np.uint64), run_index=ends.astype(np.uint64), 
        run_original_id=np.array(mesh.run_original_id), run_transform=np.array(mesh.run_transform), face_id=face,
        tolerance=manifold.get_tolerance())).simplify()

def _trim(tool, normal, offset):
    """The part of the tool in front of a plane. Rounding can break a cut, and it then works on a turned copy"""
    out = tool.trim_by_plane(normal, offset)
    for angles in ((11, 23, 37), (41, 7, 19)):
        if out.status() == Error.NoError: return out
        turn = _names.rotation(*angles)[:3, :3]
        there, back = np.c_[turn, np.zeros(3)], np.c_[turn.T, np.zeros(3)]
        out = tool.transform(there).trim_by_plane(turn @ normal, offset).transform(back)
    if out.status() != Error.NoError: raise FilletError('the end of the edge could not be cut to shape')
    return out


class _Net:
    """The triangles of a part, their neighbours, and which edges end a face: its walls"""
    def __init__(self, part, mask, job, first=None):
        """`first`: the half edges with a face of the query's first choice on their left. By default, that is the mask"""
        self.job, r = job, job.r
        self.first, self.reach = mask if first is None else first, {}
        s = self.s = _names.Surfaces(part.manifold, part.names)
        self.P, self.T = s.verts, s.tris
        self.start, self.end, self.twin, *_ = s.half_edges
        own = np.arange(len(self.twin))//3
        across = self.twin//3

        # A flat facet has one normal, so that its slivers do not count
        a, b, c = (self.P[self.T[:, i]] for i in range(3))
        cross = np.cross(b-a, c-a)
        area = np.linalg.norm(cross, axis=1)
        _, first, facet = np.unique(np.c_[s.surface, s.face_id], axis=0, return_index=True, return_inverse=True)
        facet = facet.ravel()
        total = np.zeros((len(first), 3))
        np.add.at(total, facet, cross)
        size = np.linalg.norm(total, axis=1)
        self.n = (total/np.maximum(size, 1e-300)[:, None])[facet]
        # A facet that was bent after it was made is no longer one plane, and then each triangle is one
        height = abs(((np.stack((a, b, c), 1) - self.P[self.T[first, 0]][facet][:, None])*self.n[:, None]).sum(2)).max(1)
        off = np.zeros(len(first))
        np.maximum.at(off, facet, height)
        bent = (off[facet] > FINE*r) & (area > (ROUND*r)**2)
        self.n[bent] = cross[bent]/area[bent][:, None]
        facet[bent] = len(first) + np.arange(bent.sum())
        self.facet = facet

        order = np.argsort(area, kind='stable')    # so that the largest triangle speaks for its facet
        self.normal = {int(f): self.n[i] for f, i in zip(facet[order], order)}
        self.point = {int(f): self.P[self.T[i, 0]] for f, i in zip(facet[order], order)}
        self.shared = {}    # the half edges between two facets
        for h in np.flatnonzero(facet[own] != facet[across]):
            self.shared.setdefault((int(facet[own[h]]), int(facet[across[h]])), []).append(int(h))

        # Sharp bends are walls, but a shallow fold inside one face is only uneven
        side = np.linalg.norm(self.P[self.end] - self.P[self.start], axis=1).reshape(-1, 3).max(1)
        longest = np.zeros(facet.max() + 1)
        np.maximum.at(longest, facet, side)
        width = np.where(bent, area/side, size[np.where(bent, 0, facet)]/np.maximum(longest[facet], 1e-300))
        slim = width < job.uneven
        level = (self.n[own]*self.n[across]).sum(1)
        same = s.surface[own] == s.surface[across]
        # A slim facet is only a fold on its long sides. It ends at its short sides, and those can be edges
        shallow = np.zeros(len(own), bool)
        h = np.flatnonzero(same & slim[own])
        shallow[h] = self._depth(h) < job.uneven
        fold = same & (shallow | shallow[self.twin])
        self.chosen = mask | mask[self.twin]
        self.sharp = level < job.sharp
        self.wall = self.sharp & ~fold | self.chosen
        # and so is a crease inside one face that is no deeper than that at r from it
        flat = np.sqrt(1 - min(1, job.uneven/r)**2)
        self.crease = (level < np.where(same, min(flat, PARALLEL), PARALLEL)) & ~fold
        inward = np.cross(self.n[across], self.P[self.start] - self.P[self.end])
        self.convex = (self.n[own]*inward).sum(1) < 0
        self.at = {}
        for h, v in enumerate(self.start.tolist()): self.at.setdefault(v, []).append(h)
        self._follow_creases()
        self._find_ends()
        self.rims = None
        self.next_to = {}
        for (f, g), hs in self.shared.items():
            if not all(self.wall[h] for h in hs): self.next_to.setdefault(f, []).append(g)

    def _depth(self, hs):
        """How far the facet of each half edge goes away from that edge"""
        order = np.argsort(self.facet, kind='stable')
        f, sorted_ = self.facet[hs//3], self.facet[order]
        first, count = np.searchsorted(sorted_, f), np.searchsorted(sorted_, f, side='right') - np.searchsorted(sorted_, f)
        which = np.repeat(np.arange(len(hs)), count)
        tri = order[np.repeat(first - np.cumsum(count) + count, count) + np.arange(count.sum())]
        at, along = self.P[self.start[hs]], _units(self.P[self.end[hs]] - self.P[self.start[hs]])
        x = self.P[self.T[tri]] - at[which][:, None]
        x = x - (x*along[which][:, None]).sum(2)[..., None]*along[which][:, None]
        far = np.zeros(len(hs))
        np.maximum.at(far, which, np.linalg.norm(x, axis=2).max(1))
        return far

    def clear(self, h, reach):
        """
        Where the face beside edge h has nothing but its own flat facet for that far from the edge. Gives a function that
        tells it for distances along the edge, with a margin
        """
        if self.rims is None:
            hs = np.flatnonzero((self.facet[np.arange(len(self.twin))//3] != self.facet[self.twin//3]) | self.wall)
            hs = hs[np.argsort(self.facet[hs//3], kind='stable')]
            self.rims = hs, self.facet[hs//3]
        hs, of = self.rims
        f = self.facet[h//3]
        hs = hs[np.searchsorted(of, f):np.searchsorted(of, f, side='right')]
        at, d = self.P[self.start[h]], _unit(self.P[self.end[h]] - self.P[self.start[h]])
        inward = np.cross(self.n[h//3], d)
        a, b = self.P[self.start[hs]] - at, self.P[self.end[hs]] - at
        # the part of each rim that is that near to the edge, but not on the line of the edge itself
        y0, y1, low = a @ inward, b @ inward, ROUND*self.job.r
        rise = np.where(y1 == y0, 1, y1-y0)
        t0, t1 = ((np.where(y1 == y0, z, y) - y0)/rise for y, z in ((low, -np.inf), (reach, np.inf)))
        t0, t1 = np.clip(np.minimum(t0, t1), 0, 1), np.clip(np.maximum(t0, t1), 0, 1)
        near = (np.maximum(y0, y1) > low) & (np.minimum(y0, y1) < reach)
        x0, x1 = a @ d, b @ d
        u, w = (x0 + (x1-x0)*t for t in (t0, t1))
        first, last = np.minimum(u, w)[near], np.maximum(u, w)[near]
        return lambda x, margin: ~((x[:, None] > first - margin) & (x[:, None] < last + margin)).any(1)

    def _follow_creases(self):
        """Where the chosen edges turn a corner, a shallow crease that runs into it ends a face too"""
        todo = [v for v in {int(v) for v in self.start[self.chosen]} if self.smooth(v) is None]
        for v in todo:
            for h in self.at[v]:
                if self.wall[h] or not self.crease[h]: continue
                while True:    # for as long as it goes on
                    self.wall[h] = self.wall[self.twin[h]] = True
                    w = int(self.end[h])
                    d = _unit(self.P[w] - self.P[self.start[h]])
                    on = [x for x in self.at[w] if self.crease[x] and not self.wall[x]
                        and _unit(self.P[self.end[x]] - self.P[w]) @ d > self.job.sharp]
                    if not on or any(self.chosen[x] for x in self.at[w]): break
                    h = on[0]

    def _find_ends(self):
        """Which corners each wall runs to"""
        self.wall_ends = {}
        for first in np.flatnonzero(self.wall).tolist():
            if first in self.wall_ends: continue
            back = int(self.twin[first])
            run, ends = {first, back}, set()
            for h in (first, back):
                while True:
                    v = int(self.end[h])
                    pair = self.smooth(v)
                    if pair is None:
                        ends.add(v)
                        break
                    h = next(x for x in pair if x != self.twin[h])
                    if h in run: break
                    run |= {h, int(self.twin[h])}
            for h in run: self.wall_ends[h] = ends

    def walls_at(self, v):
        return [h for h in self.at[v] if self.wall[h]]

    def way(self, h):
        return _unit(self.P[self.end[h]] - self.P[self.start[h]])

    def smooth(self, v):
        """The two walls at v, if they go on as one"""
        w = self.walls_at(v)
        if len(w) != 2 or self.chosen[w[0]] != self.chosen[w[1]] or self.convex[w[0]] != self.convex[w[1]]: return None
        a, b = (_unit(self.P[self.end[h]] - self.P[v]) for h in w)
        return w if -a @ b > self.job.sharp else None

    def sectors(self, v):
        """The faces round a corner in order, each as (wall that it starts at, its triangles there, wall after it)"""
        found = {}
        for h in self.walls_at(v):
            tris, x = [], h
            while True:
                tris.append(x//3)
                x = int(self.twin[3*(x//3) + (x+2) % 3])    # over the side that comes back to v
                if self.wall[x]: break
            found[h] = h, tris, x
        order = [next(iter(found.values()))]
        while len(order) < len(found): order.append(found[order[-1][2]])
        return order

    def paths(self):
        """The chosen edges, joined where they go on as one"""
        used, out = set(), []
        def follow(h):
            path = [h]
            while True:
                pair = self.smooth(int(self.end[path[-1]]))
                if pair is None: return path, False
                h = next(x for x in pair if x != self.twin[path[-1]])
                if h == path[0]: return path, True
                path.append(h)
        for h in np.flatnonzero(self.chosen).tolist():
            if h in used: continue
            path, closed = follow(h)
            if not closed: path, closed = follow(int(self.twin[path[-1]]))
            for x in path: used |= {x, int(self.twin[x])}
            out.append((path, closed))
        return out

    def walk(self, h, p, across):
        """
        The line that a plane through p cuts into the face beside edge h, going straight out from the edge.
        Gives (point, facet before it, wall that it is on or None) for each edge that it crosses
        """
        t, e = h//3, h % 3
        while True:
            q = self.P[self.T[t]]
            d = (q-p) @ across
            for i in range(3):
                j = (i+1) % 3
                if i != e and (d[i] < 0) != (d[j] < 0): break
            else: raise FilletError(f'lost the face near {_at(p)}')
            x = 3*t+i
            yield q[i] + (q[j]-q[i])*d[i]/(d[i]-d[j]), int(self.facet[t]), x if self.wall[x] else None
            if self.wall[x]: return
            x = int(self.twin[x])
            t, e = x//3, x % 3

    def route(self, f, g):
        """The facets on the shortest way from f to g within the face. Two that only share a corner have others between"""
        came, todo = {f: None}, [f]
        while todo and g not in came:
            new = []
            for a in todo:
                for b in self.next_to.get(a, ()):
                    if b not in came:
                        came[b] = a
                        new.append(b)
            todo = new
        if g not in came: return None
        out = [g]
        while out[-1] != f: out.append(came[out[-1]])
        return out[::-1]

    def same(self, f, g):
        return f == g or self.normal[f] @ self.normal[g] > PARALLEL

    def linked(self, x, y):
        """Whether nothing was missed between two contacts, each in a facet or on the crease between two"""
        if x is None or y is None or set(x) & set(y): return True
        return any((a, b) in self.shared or self.same(a, b) for a in x for b in y)


class _Side:
    """The line through the face on one side of the edge, square to the edge"""
    def __init__(self, net, h, p, across):
        self.walk = net.walk(h, p, across)
        self.points, self.facets, self.wall = [p], [], None
        self.length, self.done = 0, False

    def reach(self, far):
        """Goes on until the line is that long, or ends"""
        while not self.done and self.length < far:
            x, facet, self.wall = next(self.walk)
            self.length += np.linalg.norm(x - self.points[-1])
            self.points.append(x)
            self.facets.append(facet)
            self.done = self.wall is not None
        self.lay(self.points)

    def go_on(self, far, r):
        """Past the end of the face, straight on"""
        k = len(self.points) - 1
        while k > 1 and np.linalg.norm(self.points[-1] - self.points[k-1]) < FINE*r: k -= 1
        self.lay(self.points + [self.points[-1] + far*_unit(self.points[-1] - self.points[k-1])])

    def lay(self, points):
        line = np.array(points)
        self.a, self.d = line[:-1], np.diff(line, axis=0)
        self.long = np.linalg.norm(self.d, axis=1)
        self.before = np.r_[0, np.cumsum(self.long)]

    def nearest(self, x, r):
        """Distance, direction, point, and how far along the line it is"""
        u = _along(self.a, self.d, x)
        q = self.a + u[:, None]*self.d
        d = np.linalg.norm(x-q, axis=1)
        i = d.argmin()
        w = np.clip(1 - (d-d[i])/(FINE*r), 0, None)    # changes gently from one piece to the next
        c = (q*w[:, None]).sum(0)/w.sum()
        return d[i], (x-c)/max(np.linalg.norm(x-c), 1e-300), c, self.before[i] + u[i]*self.long[i]

    def where(self, net, p, r):
        """The facet that p is in, or the two whose crease it is on. None at the far end of the face"""
        n, u = len(self.facets), _along(self.a, self.d, p)
        away = np.linalg.norm(p - self.a - u[:, None]*self.d, axis=1)
        near = np.flatnonzero(away < away.min() + 2*FINE*r)
        if near[-1] >= n or near[-1] == n-1 and u[n-1] > 1 - ROUND: return None
        out = []
        for i in near:
            if not any(net.same(self.facets[i], f) for f in out): out.append(self.facets[i])
        return tuple(out) if len(out) < 3 else (out[0], out[-1])

    def out_to(self, far, edge):
        """The first point that is this far from the line of the edge, or the end. Also its direction and way from the edge"""
        flat = lambda v: v - (v @ edge)[:, None]*edge
        a, d = flat(self.a - self.a[0]), flat(self.d)
        i = int(np.argmax(np.r_[np.linalg.norm(a+d, axis=1)[:-1] >= far, True]))
        dd, ad, aa = d[i] @ d[i], a[i] @ d[i], a[i] @ a[i]
        u = min((np.sqrt(max(0, ad*ad + dd*(far*far - aa))) - ad)/max(dd, 1e-300), 1)
        return self.a[i] + u*self.d[i], self.d[i], self.before[i] + u*self.long[i]

    def bulge(self, p, out, contact, length):
        """How far the face goes `out` beyond the straight line from the edge to the contact"""
        x = np.array(self.points)[self.before[:len(self.points)] < length] - p
        if not len(x): return 0.
        w = contact - p
        return max(0., float(((x - w*_along(0*x, w, x)[:, None]) @ out).max()))


class _Faces:
    """All of the faces from one edge at a corner round to another, near that corner"""
    def __init__(self, net, tris, at, far, on):
        """If they go `on`, then each is as if it had no other end than its edges at the corner"""
        if on:
            q = net.P[net.T[tris]]
            i = np.linalg.norm(q - at, axis=2).argmin(1)
            q = np.stack([q[np.arange(len(q)), (i+j) % 3] for j in range(3)], 1)
            q[:, 1:] = at + _units(q[:, 1:] - at)*far
        else:
            found, todo = set(tris), list(tris)
            while todo:
                t = todo.pop()
                for x in range(3*t, 3*t+3):
                    u = int(net.twin[x])//3
                    if net.wall[x] or u in found: continue
                    found.add(u)
                    if _nearest(net.P[net.T[u]][None], at)[0][0] < far: todo.append(u)
            q = net.P[net.T[sorted(found)]]
        self.tris = q

    def nearest(self, x, r):
        d, q = _nearest(self.tris, x)
        i = d.argmin()
        return d[i], (x-q[i])/max(d[i], 1e-300), q[i], 0.


class _Job:
    """One fillet or chamfer, with its choices"""
    def __init__(self, size, sharp, uneven, fn, bend, kind):
        self.kind, self.flat, self.size = kind, kind == 'chamfer', size
        # r is the largest there is, and only a unit for lengths. A slice has its own
        self.r, self.sharp, self.uneven, self.follow = size.most, sharp, uneven, True
        # flat strips across the widest fillet. Samples are as far apart as those strips are wide
        self.k = 1 if self.flat else max(2, int(np.ceil(fn*bend/(2*np.pi) - ROUND)))
        self.step, self.sagitta = 2*np.pi*self.r/fn, self.r*(1 - np.cos(np.pi/fn))
        self.turn = 2*np.pi/fn

    def fillet(self, part, mask):
        new = self.round(part, mask)
        return self.tidy(new)

    def round(self, part, mask, first=None, again=False):
        net, r = _Net(part, mask, self, first), self.r
        paths, cut, add = net.paths(), [], []
        corners = {int(v) for path, closed in paths if not closed for v in (net.start[path[0]], net.end[path[-1]])}

        # Where outside and inside edges meet, the rarer kind goes first, and the rest run round it
        early = set()
        for v in corners:
            w = net.walls_at(v)
            out, ins = [h for h in w if net.convex[h]], [h for h in w if not net.convex[h]]
            if out and ins and all(net.chosen[h] for h in w): early |= set(min(out, ins, key=len))
        if early and not again:
            now = np.zeros(len(mask), bool)
            for path, _ in paths:
                if any(h in early or int(net.twin[h]) in early for h in path): now[path] = True
            new = self.round(part, now, net.first, True)
            new = _solid(_joined_corners(new.manifold, ROUND*r/2), new.names)
            rest, first = self.rest_of(part, net, now, new)
            if not rest.any(): raise FilletError('the outside edges were lost when the inside edges were filled')
            return self.round(new, rest, first, True)

        faces, runs, round_corners = {v: net.sectors(v) for v in corners}, [], {}
        for v, around in faces.items():
            w = [h for h, *_ in around]
            if len(w) > 2 and all(net.chosen[h] for h in w) and len({bool(net.convex[h]) for h in w}) == 1:
                sign = 1 if net.convex[w[0]] else -1
                round_corners[v] = sign, self.corner_points(net, v, around, sign)
        for path, closed in paths:
            sign = 1 if net.convex[path[0]] else -1
            slices = self.sections(net, path, closed, sign, (False, False))
            if sign > 0:    # a cut that misses a face everywhere rests on that face's far edge instead
                rest = [not any(s['on'][i] for s in slices) for i in (0, 1)]
                if any(rest): slices = self.sections(net, path, closed, sign, rest)
            if self.follow and not self.size.pair:
                v = int(net.start[path[0]]), int(net.end[path[-1]])
                slices = self.align(net, slices, closed, sign, [not closed and self.fades(net, faces[x]) for x in v])
            runs.append(([] if closed else [path[0], int(net.twin[path[-1]])], sign, slices))
        turned = {}
        for sign, two, slices in [] if self.flat else self.turns(net, faces, runs):
            ball = self.path_of(slices, two)
            (cut if sign > 0 else add).append(self.corner(slices, two) - ball)
            for h, _, past in two: turned[h] = slices[0], past, ball
        for way, sign, slices in runs:
            planes, more, balls = ([], []), [0, 0], []
            for e, h in enumerate(way):
                if h in turned:
                    slices = self.up_to(slices, e, *turned[h][:2])
                    balls.append(turned[h][2])
                else:
                    out = slices[-1]['tan'] if e else -slices[0]['tan']
                    planes[e][:], more[e] = self.end_planes(net, faces[int(net.start[h])], h, out, sign)
            for tool in self.tool(slices, not way, sign, planes, more):
                (cut if sign > 0 else add).append(Manifold.batch_boolean([tool, *balls], OpType.Subtract) if balls else tool)
        for v, (sign, points) in round_corners.items():
            (cut if sign > 0 else add).append(self.ball(net, v, faces[v], sign, points))

        if add: part = self.joined(part, add, OpType.Add)
        if cut: part = self.joined(part, cut, OpType.Subtract)
        return part

    def joined(self, part, tools, op):
        tool = _new(Manifold.batch_boolean(tools, OpType.Add), self.kind)
        m = Manifold.batch_boolean([part.manifold, tool.manifold], op)
        return _solid(m, _names.join(m, part.names, tool.names))

    def rest_of(self, part, net, done, new):
        """The chosen edges that are still to do, in a part where some are done, and those with the first face on their left"""
        def sides(net):
            who = _identity(net.s)
            own = [who[i] for i in net.s.surface[np.arange(len(net.twin))//3]]
            return own, [own[t] for t in net.twin]
        done = done | done[net.twin]
        own, across = sides(net)
        want = {frozenset((own[h], across[h])) for h in np.flatnonzero(net.chosen & ~done)}
        sides_of = {(own[h], across[h]) for h in np.flatnonzero(net.first & ~done)}
        s = _names.Surfaces(new.manifold, new.names)
        old = _names.Named(part)._mask(s, new)
        plain = _Net(new, np.zeros(len(s.half_edges[0]), bool), self)
        a, b = sides(plain)
        left = np.array([frozenset(x) in want for x in zip(a, b)]) & plain.wall
        first = np.array([x in sides_of for x in zip(a, b)]) & left

        # and the short edges round the new fillets. Such an edge turns a corner on one face, from the edge with another
        # face to the edge with a third, where those two met in an edge that is done. The seams along a new fillet also
        # go from one of the rest to another, but not between two such faces. That one face may have come from two solids
        # that lie flush, so here all faces with no edge in between are one
        into = {}
        def flush(x):
            while x in into: x = into[x]
            return x
        for h in np.flatnonzero(~net.wall):
            x, y = flush(own[h]), flush(across[h])
            if x != y: into[x] = y
        own, across, a, b = ([flush(x) for x in row] for row in (own, across, a, b))
        sides_of = {(flush(x), flush(y)) for x, y in sides_of}
        met = set()
        for v in {int(v) for v in net.start[done]}:
            groups = []
            for h in net.at[v]:
                if not done[h]: continue
                pair = {own[h], across[h]}
                groups = [g for g in groups if not g & pair] + [pair.union(*(g for g in groups if g & pair))]
            met |= {frozenset(g) for g in groups}
        fresh = ~old[np.arange(len(left))//3] | ~old[plain.twin//3]
        # The end of a fillet can be so slim that its edges pass for folds, but it is known here where they lead
        ways, at = {}, {}    # the edges that it may take from each corner, and the (face, other face) of the rest there
        for h in np.flatnonzero(plain.sharp & fresh & ~left).tolist(): ways.setdefault(int(plain.start[h]), []).append(h)
        for h in np.flatnonzero(left).tolist():
            for v in (int(plain.start[h]), int(plain.end[h])):
                if v in ways: at.setdefault(v, set()).update(((a[h], b[h]), (b[h], a[h])))
        for v, here in at.items():
            for face, other in here:
                for faces in met:
                    if other not in faces: continue
                    to = {(face, x) for x in faces if x != other or len(faces) == 1}
                    if len(faces) > 1 and to & here: continue    # they still meet
                    for h in self.shortest(plain, ways, v, lambda w: w != v and to & at.get(w, set())):
                        g = int(plain.twin[h])
                        left[[h, g]] = True
                        first[h if (a[h] == face) == ((face, other) in sides_of) else g] = True
        return left, first

    def shortest(self, net, ways, v, there):
        """The shortest way from a corner to one that is `there`, over some of the edges. Coarse ones have many bends"""
        todo, came = [(0., v, None)], {}
        while todo:
            far, w, h = heapq.heappop(todo)
            if w in came: continue
            came[w] = h
            if there(w):
                out = []
                while came[w] is not None:
                    out.append(came[w])
                    w = int(net.start[came[w]])
                return out
            for h in ways.get(w, ()):
                x = int(net.end[h])
                if x not in came: heapq.heappush(todo, (far + float(np.linalg.norm(net.P[x] - net.P[w])), x, h))
        return []

    # the ends of an edge

    def normal(self, net, tris):
        return _unit(sum(net.n[t] for t in dict.fromkeys(tris)))

    def fades(self, net, around):
        """No bend at this corner is sharp, so the edge runs out into a smooth face, and the fillet to a point"""
        n = np.array([self.normal(net, tris) for _, tris, _ in around])
        return (n @ n.T).min() > self.sharp

    def end_planes(self, net, around, h, out, sign):
        """The planes that cut a tool to shape at a corner, and how far the tool has to go on before that"""
        q, r = len(around), self.r
        if q < 2 or self.follow and self.fades(net, around): return [], 0
        v = net.start[h]
        at = net.P[v]
        i = next(i for i, (w, *_) in enumerate(around) if w == h)
        mine, skip, planes = {i, (i-1) % q}, set(), []    # face i is on this edge's left, i-1 on its right
        for face, j, beyond in (i, (i+1) % q, (i+1) % q), (i-1, (i-1) % q, (i-2) % q):
            other = around[j][0]    # the next edge along a face that both share
            if not net.chosen[other] or net.convex[other] != net.convex[h]: continue
            if q == 2 or self.angle(net, v, around[face][1]) > np.pi*(1 + FINE):    # the edges turn away from each other: go on to the plane halfway
                n = _unit(-out - _unit(net.P[net.end[other]] - at))
                planes.append((n, n @ at))
                skip.add(beyond)
        for j, (_, tris, _) in enumerate(around):
            if j in mine or j in skip: continue
            for n in {net.facet[t]: net.n[t] for t in tris}.values():
                if any(n @ self.normal(net, around[x][1]) > PARALLEL for x in mine): continue
                past = OVERLAP*r/2    # a cut goes on a little into the open, and what is added a little into the part
                if n @ out > 0: planes.append((-n, -(n @ at + (past if sign > 0 else 0))))
                else: planes.append((n, n @ at - (0 if sign > 0 else past)))
        return planes, REACH*r if planes else 0

    def angle(self, net, v, tris):
        """The angle of a face at a corner"""
        sides = ([_unit(net.P[w] - net.P[v]) for w in net.T[t] if w != v] for t in tris)
        return sum(np.arccos(np.clip(a @ b, -1, 1)) for a, b in sides)

    def turns(self, net, faces, runs):
        """
        Where two edges of a face turn away from each other, as at the foot of a box, the ball leaves the one wall and
        turns round the corner to the next. Gives (sign, both edges, slices), with for each edge its slices from the corner
        on, and how far past the corner the ball leaves it
        """
        ends, out = {}, []
        for way, sign, slices in runs:
            for h, row in zip(way, (slices, _backwards(slices))): ends[h] = sign, row
        for v, around in faces.items():
            if len(around) > 2 and all(h in ends for h, *_ in around) or self.fades(net, around): continue
            for i, (h, tris, _) in enumerate(around):
                g = around[(i+1) % len(around)][0]
                if not (h in ends and g in ends and ends[h][0] == ends[g][0]): continue
                if any(x in (h, g) for _, two, _ in out for x, *_ in two) or self.angle(net, v, tris) < np.pi*(1 + FINE): continue
                walls = [t for j, w in enumerate(around) if j != i for t in w[1]]
                sign = ends[h][0]
                for on in (sign > 0, sign < 0):    # a cut goes on past the end of a face
                    found = self.turn_round(net, v, tris, walls, ends[h][1], ends[g][1], sign, on)
                    if found: break
                if found: out.append((sign, [(x, ends[x][1], y) for x, y in zip((h, g), found[0])], found[1]))
        # the ball may leave an edge at one end before it comes to it at the other
        for way, _, slices in runs:
            past = [y for _, two, _ in out for h, _, y in two if h in way]
            if past and _far(slices)[-1] + sum(min(y, 0) for y in past) < FINE*self.r:
                out = [w for w in out if not any(h in way for h, *_ in w[1])]
        return out

    def turn_round(self, net, v, floor, walls, first, last, sign, on):
        """How far past the corner it starts and ends, and the slices, or None if it cannot turn there"""
        r, at, n = self.r, net.P[v], self.normal(net, floor)
        sides = _Faces(net, walls, at, REACH*r, on), _Faces(net, floor, at, REACH*r, on)
        past = [self.leaves(sides[0], row) for row in (first, last)]
        if None in past: return None
        x, y = _backwards([_at_length(first, -past[0])])[0], _at_length(last, -past[1])
        if any(abs(side.nearest(s['c'], r)[0] - s['r']) > OVERLAP*r for side in sides for s in (x, y)): return None
        flat = lambda c: c - at - (c - at) @ n*n
        a, b = flat(x['c']), flat(y['c'])
        if min(np.linalg.norm(a), np.linalg.norm(b)) < FINE*r: return None
        a = _unit(a)
        side = np.cross(n, a)
        angle = np.arctan2(b @ side, b @ a) % (2*np.pi)
        if angle > 1.5*np.pi: return None
        c, slices = x['c'], [x]
        for t in np.linspace(0, angle, max(1, int(np.ceil(angle/self.turn - ROUND))) + 1)[1:-1]:
            way, size = a*np.cos(t) + side*np.sin(t), x['r'] + (y['r']-x['r'])*t/angle
            found = self.rest_on(sides, at, np.cross(n, way), c - flat(c) + np.linalg.norm(flat(c))*way, size)
            if not found: return None
            c, (p, _), (q, _) = found
            slices.append(dict(c=c, a=p, b=q, r=size, tan=np.cross(n, way)))
        slices.append(y)
        # all of it can be seen from the corner
        bulge = max(x['bulge'], y['bulge'])
        tip = at + ((1 if sign > 0 else 5)*OVERLAP*r + bulge)*sum(_unit(s[z]-s['c']) for s in slices for z in 'ab')/len(slices)
        # into the middle of the walls, since they may be as thin as a knife there
        mean = _unit(sum(_unit(s['a']-s['c']) for s in slices))
        return past, [dict(s, p=at, tip=tip, bulge=bulge, into_a=mean) for s in slices]

    def leaves(self, walls, slices):
        """How far past the corner the ball leaves the wall of an edge, that starts at the corner. Less than 0 if before"""
        r, end = self.r, _far(slices)[-1]
        past = REACH*r
        for _ in range(300):
            if past < -end: break
            s = _at_length(slices, -past)
            gap = (walls.nearest(s['c'], r)[2] - s['c']) @ s['way']
            if gap < ROUND*r/10: return past
            past -= gap
        return None

    def up_to(self, slices, end, corner, past):
        """The slices of an edge, up to where the ball leaves it to turn round the corner"""
        if end: return _backwards(self.up_to(_backwards(slices), 0, corner, past))
        near, s = 10*ROUND*self.r, _at_length(slices, -past)
        last = {**corner, **{z: s[z] for z in ('c', 'a', 'b', 'r', 'arc', 'tan') if z in s}}
        into = corner['into_a']    # the walls are on either side, as the edge goes
        if into @ (s['b'] - s['a']) > 0: last.update(into_a=None, into_b=into)
        out = [x for x, y in zip(slices, _far(slices)) if y > near + max(-past, 0)]
        if past < -near: out.insert(0, {**last, 'p': s['p'], 'tip': corner['tip'] + s['p'] - corner['p']})
        return [last] + out

    def corner(self, slices, two):
        """A block that covers all between the corner and the ball, in pieces that go from slice to slice"""
        r, rows = self.r, []
        for s in slices:
            past, da, db = OVERLAP*r + s['bulge'], _unit(s['a']-s['c']), _unit(s['b']-s['c'])
            meet = s['c'] + s['r']*(da+db)/max(1 + da @ db, ROUND)    # the arc is between this and the line from a to b
            rows.append(np.array([s['tip'], meet, s['a'], s['b'], s['a'] + past*s['into_a'], s['b'] + past*db]))
        first, last = (x + OVERLAP*r*row[0]['tan'] for x, (_, row, _) in zip((rows[0], rows[-1]), two))
        rows = [first, *rows, last]
        return Manifold.batch_boolean([Manifold.hull_points(np.vstack(x)) for x in zip(rows, rows[1:])], OpType.Add)

    def path_of(self, slices, two):
        """All that the ball reaches as it comes along one edge, turns round the corner and goes on along the next"""
        def disc(s, off=0):
            da, db = _unit(s['a']-s['c']), _unit(s['b']-s['c'])
            ta, tb = _unit(da*(da @ db) - db), _unit(db*(da @ db) - da)
            arc = self.arc(s)
            # not just on the corner of the walls, where rounding would decide
            if not off: arc = np.vstack((arc[0] + 10*ROUND*self.r*s['into_a'], arc[1:]))
            return np.vstack((arc, s['c'] + s['r']*np.array([ta, tb, -da, -db]))) + off*(ta + tb)
        discs = [disc(x) for x in slices]
        out = [Manifold.hull_points(np.vstack(x)) for x in zip(discs, discs[1:])]
        for s, (_, row, past) in zip((slices[0], slices[-1]), two):
            # as far along the edge as it may meet the other one, and just clear of the strip that is there already
            far, near = _far(row), 10*ROUND*self.r
            end = min(2*self.r - past, far[-1])
            along = [s, *(x for x, y in zip(row, far) if near - past < y < end - near), _at_length(row, end)]
            discs = [disc(x, near) for x in along]
            out += [Manifold.hull_points(np.vstack(x)) for x in zip(discs, discs[1:])]
        return Manifold.batch_boolean(out, OpType.Add)

    def corner_points(self, net, v, around, sign):
        """
        All edges at v are rounded: move its faces in by r, and put a ball wherever three of them meet. This gives points
        on the balls, and net.reach is how far along each edge its ball lies. With two distances there is no ball, but the
        point on each face where two rims meet
        """
        at, edges = net.P[v], [h for h, *_ in around]
        n, ways = np.array([self.normal(net, tris) for _, tris, _ in around])*sign, [net.way(h) for h in edges]
        if self.size.pair:
            rims = np.array([(a*self.beside(net, h, at)[1] + b*self.beside(net, g, at)[0])/np.linalg.norm(np.cross(a, b))
                for g, h, a, b in zip(edges, edges[1:] + edges[:1], ways, ways[1:] + ways[:1])])
            net.reach.update((h, max(rims[i] @ way, rims[i-1] @ way)) for i, (h, way) in enumerate(zip(edges, ways)))
            return at + rims - 3*FINE*self.r*n
        r, centres, points = self.size(at), {}, []
        for t in itertools.combinations(range(len(n)), 3):
            if abs(np.linalg.det(n[list(t)])) < ROUND**1.5: continue
            x = np.linalg.solve(n[list(t)], -r*np.ones(3))
            if (n @ x < -r + ROUND*r).all(): centres[frozenset(np.flatnonzero(abs(n @ x + r) < ROUND*r).tolist())] = x
        for touches, x in centres.items():
            f = n[sorted(touches)]    # the faces are in order round the corner
            mid = _unit(f.sum(0))
            patches = [tuple(f)] if len(f) == 3 else [(a, b, mid) for a, b in zip(f, np.roll(f, -1, 0))]
            # it cuts just deeper than the strips that it meets
            patch = f if self.flat else [q for p in patches for q in _ball_patch(*p, self.k)]
            points += [at + x + r*(1 - 3*FINE)*q for q in patch]
        for i, (h, way) in enumerate(zip(edges, ways)):
            net.reach[h] = max((x @ way for touches, x in centres.items() if {i, (i-1) % len(n)} <= touches), default=0)
        return points

    def ball(self, net, v, around, sign, points):
        """The tool for a corner where all edges are rounded"""
        r, at = self.r, net.P[v]
        n = np.array([self.normal(net, tris) for _, tris, _ in around])*sign
        if not len(points):
            if self.fades(net, around): return Manifold()
            raise FilletError(f'no ball of r={self.size(at):g} fits the corner at {_at(at)}')
        # The tool is all between the balls and a point just outside the corner: what of them can be seen from there, and
        # flat sides from its outline. The corner has to be right between that point and the balls, however much it leans
        way = _unit(np.mean(points, 0) - at)
        tip = at - OVERLAP*r*way/max(-(n @ way).max(), OVERLAP)
        # The sides begin just under the faces. There they first go straight out, or they would leave a film on the faces
        over = lambda x: x + 4*FINE*r*(((x-at) @ n.T > -4*FINE*r) @ n)
        points = np.array(points)
        behind = Manifold.hull_points(points)
        if abs(behind.volume()) < ROUND*r**3:    # a flat corner
            return Manifold.hull_points(np.vstack((points, over(points), tip)))
        mesh = behind.to_mesh64()
        verts, tris = np.array(mesh.vert_properties)[:, :3], np.array(mesh.tri_verts).astype(np.int64)
        a, b, c = verts[tris].transpose(1, 0, 2)
        seen = tris[(np.cross(b-a, c-a)*(tip-a)).sum(1) > 0]
        sides = np.vstack([seen[:, [i, (i+1) % 3]] for i in range(3)])
        inner = {(y, x) for x, y in sides.tolist()}
        outline = [e for e in sides.tolist() if tuple(e) not in inner]
        m = len(verts)
        up = np.where((over(verts) != verts).any(1), m, 0) + np.arange(m)
        sides = [t for x, y in outline for t in ((x, y, up[y]), (x, up[y], up[x]), (up[x], up[y], 2*m)) if len({*t}) == 3]
        tool = _closed_mesh(np.vstack((verts, over(verts), tip)), np.vstack((seen[:, ::-1], sides)))
        # If the corner leans so much that a ball lies behind the end of an edge, then the strip begins at the ball
        for h, *_ in around:
            if net.reach[h] < 0: tool = tool.trim_by_plane(-net.way(h), FINE*r - net.reach[h] - at @ net.way(h))
        return tool

    # slices

    def beside(self, net, h, p):
        """The distances on the face to the left of an edge, and on the one to the right"""
        return self.size(p) if net.first[h] else self.size(p)[::-1]

    def sizes(self, net, path, closed):
        """
        The size at each distance along an edge. Next to a round corner it is that of the corner, so the rest of it has 
        to fit in between
        """
        P = net.P[[*net.start[path], net.end[path[-1]]]]
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        skip = [0, 0] if closed else [max(net.reach.get(int(h), 0), 0) for h in (path[0], net.twin[path[-1]])]
        def size(x):
            x = np.clip((x-skip[0])/max(far[-1]-sum(skip), 1e-300), 0, 1)*far[-1]
            return self.size(np.array([np.interp(x, far, y) for y in P.T]))
        return far, size if self.size.varies else lambda x: self.size(P[0])

    def flat_section(self, net, ends, ha, hb, p, tan, na, nb, sign, rest, size, edge):
        """Two points in the plane square to the edge at p, each at its distance from the line of the edge"""
        found = []
        for h, out, far, stay in zip((ha, hb), (na, nb), size if net.first[ha] else size[::-1], rest):
            side = _Side(net, h, p, tan)
            side.reach(far)
            while not side.done and np.linalg.norm(np.cross(side.points[-1] - p, edge)) < far: side.reach(2*side.length)
            real = side.length
            if side.done and (ends & net.wall_ends[side.wall] or (sign > 0 and not stay)): side.go_on(2*far, self.r)
            x, way, length = side.out_to(far, edge)
            up = lambda way: _unit(np.cross(way, tan))
            out = sign*up(way)*np.sign(up(side.d[0]) @ out)    # out of the part, or into it for one that is added
            on = length <= real + ROUND*self.r
            found.append((x, out, length, on, side.where(net, x, self.r), side.bulge(p, out, x, length)))
        (a, da, la, on_a, fa, up_a), (b, db, lb, on_b, fb, up_b) = found
        return dict(p=p, tan=tan, c=(a+b)/2, a=a, b=b, la=la, lb=lb, on=(on_a, on_b), fa=fa, fb=fb, bulge=max(up_a, up_b),
            out=(da, db), arc=np.array([a, b]))

    def section(self, net, ends, ha, hb, p, tan, na, nb, sign, rest, r, edge=None):
        """The ball in the plane square to the edge at p"""
        sides = _Side(net, ha, p, tan), _Side(net, hb, p, tan)
        reach = [r + r*np.sqrt(max(0, 1 - na @ nb)/max(1 + na @ nb, ROUND))]*2    # enough if both faces are flat
        while True:
            real = []
            for i, (side, far) in enumerate(zip(sides, reach)):
                side.reach(far)
                real.append(side.length)
                # Beyond the face's end it goes straight on: at the edge's own ends, where the tool is cut to shape 
                # later, and for a cut, which does no harm where there is nothing
                if side.done and (ends & net.wall_ends[side.wall] or (sign > 0 and not rest[i])): side.go_on(far, r)
            c, (a, la), (b, lb) = self.settle(sides, p, tan, na, nb, sign, r)
            # The ball cannot touch anything more than r past its contact
            short = [not s.done and s.length < l + r for s, l in zip(sides, (la, lb))]
            if not any(short): break
            reach = [max(f, 2*(l + r)) if x else f for f, l, x in zip(reach, (la, lb), short)]
        return dict(p=p, tan=tan, c=c, a=a, b=b, r=r, la=la, lb=lb, on=(la <= real[0] + ROUND*r, lb <= real[1] + ROUND*r),
            fa=sides[0].where(net, a, r), fb=sides[1].where(net, b, r),
            bulge=max(side.bulge(p, _unit(x-c), x, l) for side, x, l in zip(sides, (a, b), (la, lb))))

    def settle(self, sides, p, tan, na, nb, sign, r):
        """Newton's method for the centre that is r from both sides"""
        for start in (1, .5, .25, 1.5):
            found = self.rest_on(sides, p, tan, p - sign*start*r*(na+nb)/max(1 + na @ nb, ROUND), r)
            if found: return found
        raise FilletError(f'r={r:g} does not fit near {_at(p)}')

    def rest_on(self, sides, p, tan, c, r):
        """The ball that touches both sides, in the plane through p, with its centre near c"""
        for _ in range(60):
            (da, ga, a, la), (db, gb, b, lb) = (s.nearest(c, r) for s in sides)
            miss = np.array([da-r, db-r, (c-p) @ tan])
            if not np.isfinite(miss).all(): return None    # as on a face without any width
            if abs(miss).max() < 1e-3*ROUND*r: break
            step = np.linalg.lstsq(np.array([ga, gb, tan]), miss, rcond=None)[0]
            c = c - step*min(1, r/3/max(np.linalg.norm(step), 1e-300))
        return (c, (a, la), (b, lb)) if abs(miss).max() < ROUND*r else None

    def sections(self, net, path, closed, sign, rest):
        """Slices all along an edge, close enough to notice each facet that the ball comes to"""
        r, P, n, pair = self.r, net.P, len(path), self.size.pair
        ends = set() if closed else {int(net.start[path[0]]), int(net.end[path[-1]])}
        twins = [int(net.twin[h]) for h in path]
        d = [_unit(P[net.end[h]] - P[net.start[h]]) for h in path]
        na, nb = [net.n[h//3] for h in path], [net.n[h//3] for h in twins]
        def corner(x, i):    # at the start of piece i, shared with the one before
            return _unit(x[i % n] + x[i-1]) if closed or 0 < i < n else x[min(i, n-1)]
        far, size = self.sizes(net, path, closed)
        out, last = [], None
        for i, h in enumerate(path):
            a, b = P[net.start[h]], P[net.end[h]]
            length = np.linalg.norm(b-a)
            (t0, t1), (a0, a1), (b0, b1) = ((corner(x, i), corner(x, i+1)) for x in (d, na, nb))
            def at(t):
                inside = min(max(t, eps), 1-eps)    # so that the walk starts in the triangles of this piece
                s = (self.flat_section if pair else self.section)(net, ends, h, twins[i], a + (b-a)*inside, 
                    _unit(t0+(t1-t0)*t), _unit(a0+(a1-a0)*t), _unit(b0+(b1-b0)*t), sign, rest, size(far[i] + t*length), d[i])
                s['p'] = a + (b-a)*t
                return s
            def bent(t, u):
                """How far the size in the middle is from that of a straight line"""
                x, y, z = (np.array(size(far[i] + w*length)) for w in (t, (t+u)/2, u))
                return abs(x + z - 2*y).max()/2
            def split(t, x, u, y):
                """x, and what has to be between x and y"""
                if pair: near = all(v == w or v and w and set(v) & set(w) for v, w in ((x['fa'], y['fa']), (x['fb'], y['fb'])))
                else: near = ((self.follow or max(abs(x['la']-y['la']), abs(x['lb']-y['lb'])) < self.step)
                    and net.linked(x['fa'], y['fa']) and net.linked(x['fb'], y['fb']))
                if pair: near = near and self.twist(x, y) < self.sagitta
                if self.size.varies: near = near and bent(t, u) < FINE*r
                if near or (u-t)*length < (ROUND*r if pair else self.step/32): return [x]
                z = at((t+u)/2)
                return split(t, x, (t+u)/2, z) + split((t+u)/2, z, u, y)
            eps = min(ROUND*r/length, FINE)
            ts = np.linspace(0, 1, int(np.ceil(length/self.step)) + 1)
            if len(ts) > 3 and not self.size.varies:
                # Along flat faces nothing changes, so that the slices at both ends of a clear stretch are enough
                level = min(na[i] @ nb[i], a0 @ b0, a1 @ b1)
                reach = (r if pair else r + r*np.sqrt(max(0, 1 - level)/max(1 + level, ROUND)))*(1 + FINE)
                lean = min(t0 @ d[i], t1 @ d[i])    # a slice that leans meets the face further along
                margin = self.step + reach*np.sqrt(max(0, 1 - lean**2))/max(lean, ROUND)
                clear = net.clear(h, reach)(ts*length, margin) & net.clear(twins[i], reach)(length - ts*length, margin)
                clear[[0, len(ts)//2, -1]] = False
                ts = ts[~(clear & np.r_[True, clear[:-1]] & np.r_[clear[1:], True])]
            row = [at(t) for t in ts]
            facets = lambda s: (s['fa'], s['fb'])
            if self.follow and last and facets(last) != facets(row[0]): out.append(last)
            last = row[-1]
            for j in range(len(ts)-1): out += split(ts[j], row[j], ts[j+1], row[j+1])
        if not closed or self.follow and facets(last) != facets(out[0]): out.append(last)
        return out if self.follow else self.straightened(out)

    def straightened(self, slices):
        """Leaves out those that lie straight between their neighbours"""
        V, keep = np.array([np.r_[s['c'], s['a'], s['b'], s['p']] for s in slices]), [0]
        for i in range(1, len(V)-1):
            x, y, z = V[keep[-1]], V[i], V[i+1]
            u = np.linalg.norm(y[9:]-x[9:])/max(np.linalg.norm(z[9:]-x[9:]), 1e-300)
            if abs(x + (z-x)*u - y).max() > ROUND*self.r or (
                self.size.pair and self.twist(slices[keep[-1]], slices[i+1]) > self.sagitta): keep.append(i)
        return [slices[i] for i in keep] + slices[-1:]

    def twist(self, x, y):
        """How far two triangles between these slices are from the twisted face that goes straight from each to the other"""
        a, b = x['a'] - x['b'], y['a'] - y['b']
        return abs((a-b) @ _unit(np.cross(a+b, y['p'] - x['p'])))/4

    # slices that follow the creases

    def changes(self, net, slices, side):
        """
        Where one side goes from one facet to the next, as (from slice, to slice, facet before, facet after), and the 
        slices between which that cannot be told
        """
        F, n = [s[side] for s in slices], len(slices)
        out, unclear, i, last = [], [], 0, None    # last: the facet that the side is in by now
        def go(i, j, f, g):
            if net.same(f, g): return
            way = net.route(f, g)
            if way: out.extend((i, j, a, b) for a, b in zip(way, way[1:]))
            else: unclear.extend((i, j))
        while i < n:
            if F[i] is None:
                unclear.append(i)
                last = None
            elif len(F[i]) == 2:    # on the crease between two facets
                j = i
                while j+1 < n and F[j+1] is not None and set(F[j+1]) == set(F[i]): j += 1
                f, g = F[i]
                after = F[j+1] if j+1 < n and F[j+1] else ()
                if last in (f, g): turn = last == g
                elif f in after or g in after: turn = f in after
                elif last is not None: turn = (last, g) in net.shared and (last, f) not in net.shared
                else: turn = any((f, x) in net.shared for x in after) and not any((g, x) in net.shared for x in after)
                if turn: f, g = g, f
                if last is not None: go(i-1, i, last, f)
                if 0 < i and j < n-1: go(i, j, f, g)
                else: unclear += [i, j]
                i, last = j, g
            else:
                if last is not None: go(i-1, i, last, F[i][0])
                last = F[i][0]
            i += 1
        return out, unclear

    def trace(self, net, A, B, sign, slices, tan):
        """
        Follows the ball's centre from crease to crease. While the ball touches one facet on each side, its centre 
        moves in a straight line, at r from both planes. It turns where the next facet of either side comes in, at r 
        from all three. A and B list what each side goes through. If a turn would lie behind the one before, then 
        either the two are the other way round, or the ball never rests in between and the two are one turn: it meets a
        crease on each side at once, or rolls over a facet that is too small for it, or over a corner of the mesh.
        """
        r = self.r
        def meet(facets, near, off):
            facets = list(dict.fromkeys(facets))
            n = np.array([net.normal[f] for f in facets])
            d = [net.normal[f] @ (net.point[f] - near) - sign*off for f in facets]
            return near + np.linalg.lstsq(n, np.array(d), rcond=ROUND**2)[0]
        def rest(facets, i, j):
            """The ball that touches these, and its radius, which depends on how far along it is"""
            size = slices[i]['r']
            far, sizes = [(s['p'] - slices[i]['p']) @ tan[i] for s in slices[i:j+1]], [s['r'] for s in slices[i:j+1]]
            for _ in range(20):
                c, was = meet(facets, slices[i]['c'], size), size
                size = float(np.interp((c - slices[i]['p']) @ tan[i], far, sizes))
                if abs(size - was) < ROUND*r: break
            return c, was
        def way(f, g, i):
            d = np.cross(net.normal[f], net.normal[g])
            if np.linalg.norm(d) < ROUND: return tan[i]
            return _unit(d) if d @ tan[i] >= 0 else -_unit(d)
        def turn(a, b, f0, f1, g0, g1):
            i, j = min(w[0] for w in a+b), max(w[1] for w in a+b)
            c, size = rest((f0, f1, g0, g1), i, j)
            return dict(a=a, b=b, f=(f0, f1), g=(g0, g1), c=c, r=size,
                before=way(f0, g0, i), after=way(f1, g1, j))
        ahead = lambda p, q: (q['c']-p['c']) @ p['after'] > ROUND*r
        out = []
        def push(q):
            while out and not ahead(out[-1], q):
                p = out.pop()
                if len(p['a']+p['b']) == len(q['a']+q['b']) == 1 and len(p['a']) != len(q['a']):    # perhaps the other is first
                    if q['a']: 
                        x = turn(q['a'], [], *q['f'], p['g'][0], p['g'][0])
                        y = turn([], p['b'], q['f'][1], q['f'][1], *p['g'])
                    else: 
                        x = turn([], q['b'], p['f'][0], p['f'][0], *q['g'])
                        y = turn(p['a'], [], *p['f'], q['g'][1], q['g'][1])
                    if ahead(x, y):
                        push(x)
                        q = y
                        continue
                q = turn(p['a']+q['a'], p['b']+q['b'], p['f'][0], q['f'][1], p['g'][0], q['g'][1])
            out.append(q)
        A, B = list(A), list(B)
        f = A[0][2] if A else slices[B[0][0]]['fa'][0]
        g = B[0][2] if B else slices[A[0][0]]['fb'][0]
        while A or B:
            if A and (not B or A[0][0] <= B[0][0]):
                w = A.pop(0)
                push(turn([w], [], f, w[3], g, g))
                f = w[3]
            else:
                w = B.pop(0)
                push(turn([], [w], f, f, g, w[3]))
                g = w[3]
        # where each crease meets the facet on the other side: a corner of the edge, if the crease does come from it
        def corner(w, f): return None if f in w[2:] else meet((w[2], w[3], f), slices[w[0]]['p'], 0)
        for q in out: q['corners'] = [corner(w, q['g'][0]) for w in q['a']], [corner(w, q['f'][0]) for w in q['b']]
        return out

    def align(self, net, slices, closed, sign, stops):
        """
        One slice for each place where the ball comes to a crease. So no crease comes up through the fillet, and the 
        rims are straight within each facet
        """
        r, k, n = self.r, self.k, len(slices)
        if n < 3: return slices
        P = np.array([s['p'] for s in slices])
        steps = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        T, total = np.r_[0, np.cumsum(steps[:-1])], steps.sum()
        # where either side rests on the end of its face the ball slides and does not roll, so keep all slices there
        slices = [dict(s, fa=None, fb=None) if s['fa'] is None or s['fb'] is None else s for s in slices]
        # a closed edge goes round three times, so that the middle one has no ends
        many = slices
        if closed: many, T = slices*3 + slices[:1], np.r_[T-total, T, T+total, 2*total]
        N = len(many)
        tan, edge = (np.array([s[x] for s in many]) for x in ('tan', 'p'))
        def at_edge(V, y): return np.array([np.interp(y, T, V[:, i]) for i in range(3)]).T

        plain, events = set() if closed else {0, N-1}, []
        for side in ('fa', 'fb'):
            found, unclear = self.changes(net, many, side)
            events.append(found)
            plain |= set(unclear)
        turns, gaps = [], [-1, *(i for i, s in enumerate(many) if s['fa'] is None), N]
        for x, y in zip(gaps, gaps[1:]):
            inside = [[w for w in found if x < w[0] and w[1] < y] for found in events]
            if any(inside): turns += self.trace(net, *inside, sign, many, tan)
        def on_crease(w, c):    # the point of the crease that is nearest to the ball
            h = net.shared[w[2], w[3]]
            a = net.P[net.start[h]]
            d = net.P[net.end[h]] - a
            x = a + d*_along(a, d, c)[:, None]
            return x[np.linalg.norm(x-c, axis=1).argmin()]
        # A ball as large as the round face that it goes along stays in place there, or goes backwards, while its line of
        # contact goes on. If a whole slice would fit in between, then one slice is not enough for the turn
        moving = []
        for q in turns:
            x = np.array([on_crease(w, q['c']) for w in q['a'] or q['b']])
            if q['a'] and q['b'] or np.linalg.norm(x - x[:, None], axis=2).max() <= 2*self.step: moving.append(q)
            else:
                seen = [i for w in q['a']+q['b'] for i in w[:2]]
                plain |= set(range(min(seen), max(seen)+1))
        turns = moving

        # Where the radius changes, a slice for each step of it. It takes its place between the creases beside it
        steps = [i for i, s in enumerate(many) if i not in plain and all(s[z] and len(s[z]) == 1 for z in ('fa', 'fb'))]
        if not self.size.varies: steps = []

        nodes, key = [], -np.inf
        for q in turns:
            seen, c = [i for w in q['a']+q['b'] for i in w[:2]], q['c']
            key = max(key, (T[min(seen)] + T[max(seen)])/2)
            touch = {z: [on_crease(w, c) for w in q[z]] for z in 'ab'}
            for i in range(max(map(len, touch.values()))):    # one for each crease, if there are more in one turn
                node = dict(key=key, c=c, r=q['r'], before=q['before'], after=q['after'], corners=[], crease={})
                for z, facet, corners in ('a', q['f'][0], q['corners'][0]), ('b', q['g'][0], q['corners'][1]):
                    if touch[z]:
                        j = min(i, len(touch[z])-1)
                        node[z], node['mid'+z] = touch[z][j], np.mean(touch[z], axis=0)
                        node['crease'][z] = q[z][j]
                        node['corners'].append(corners[j])
                    else: node[z] = node['mid'+z] = c + sign*q['r']*net.normal[facet]
                nodes.append(node)
        for i in sorted([*plain, *steps]):
            s = many[i]
            nodes.append(dict(key=T[i], c=s['c'], r=s['r'], a=s['a'], b=s['b'], mida=s['a'], midb=s['b'], before=tan[i], after=tan[i],
                corners=[], crease=None if i in plain else {}))
        nodes.sort(key=lambda q: q['key'])
        if steps:    # these must not lie behind the turn before them, or beyond the next
            step, ahead, keep = (lambda q: q['crease'] == {}), (lambda p, q, way: (q['c']-p['c']) @ way > FINE*r), []
            for q in nodes:
                if step(q):
                    if keep and not step(keep[-1]) and not ahead(keep[-1], q, keep[-1]['after']): continue
                else: 
                    while keep and step(keep[-1]) and not ahead(keep[-1], q, q['before']): keep.pop()
                keep.append(q)
            nodes = keep

        def along(nodes):    # how far the ball has come at each slice
            c = np.array([q['c'] for q in nodes])
            return np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1) + 1e-3*ROUND*r)]
        # At a crease that sticks out, the ball's line of contact runs past the crease, and starts too early on the next
        # facet. So shift the line within each facet to begin and end on the facet's own creases
        X = along(nodes)
        for z in 'ab':
            known = [i for i, q in enumerate(nodes) if q['crease'] is None or z in q['crease']]
            for i, j in zip(known, known[1:]):
                x, y = nodes[i], nodes[j]
                if j == i+1 or not (x['crease'] or y['crease']): continue
                n = net.normal[x['crease'][z][3] if x['crease'] else y['crease'][z][2]]
                foot = lambda q: q['c'] + sign*q['r']*n
                u, w = (q[z] - foot(q) if q['crease'] else 0*n for q in (x, y))
                for m in range(i+1, j):
                    t = (X[m]-X[i])/(X[j]-X[i])
                    nodes[m][z] = nodes[m]['mid'+z] = foot(nodes[m]) + u*(1-t) + w*t
        keep = nodes[:1]
        for q, after in zip(nodes[1:], nodes[2:] + [None]):    # leave out plain slices that change nothing
            if not q['crease'] and after:
                three = [keep[-1], q, after]
                V, X = np.array([np.r_[s['a'], s['b'], s['c']] for s in three]), along(three)
                if abs(V[0] + (V[2]-V[0])*X[1]/X[2] - V[1]).max() < 10*ROUND*r: continue
            keep.append(q)
        nodes = keep

        # The inner side of the tool runs along the edge itself, and has to pass each of its corners
        at = np.array([q['key'] for q in nodes])
        for i, q in enumerate(nodes):
            found = []
            for v in q['corners']:
                if v is None: continue
                a, d = edge[:-1], np.diff(edge, axis=0)
                u = _along(a, d, v)
                away = np.linalg.norm(a + u[:, None]*d - v, axis=1)
                there = T[:-1] + u*np.diff(T)
                away[abs(there - q['key']) > total/2] = np.inf    # not a round too early or too late
                if away.min() < 10*ROUND*r: found.append(there[away.argmin()])
            if found: at[i] = np.mean(found)
        at = _ordered(at[:, None])[:, 0]
        tips, more = at_edge(edge, at), []
        for i, x in enumerate(T):
            if not at[0] < x < at[-1]: continue
            j = int(np.searchsorted(at, x))
            d = tips[j] - tips[j-1]
            if np.linalg.norm(edge[i] - tips[j-1] - d*_along(tips[j-1], d, edge[i])) > OVERLAP*r/2:
                more.append((j, (x-at[j-1])/max(at[j]-at[j-1], 1e-300), x))

        # Between two turns the ball sweeps a cylinder along each of the two facets. A slice is where two of these
        # cylinders meet: a plane cut, halfway between the two directions
        C, mida, midb, before, after = (np.array([q[x] for q in nodes])[:, None] for x in ('c', 'mida', 'midb', 'before', 'after'))
        half = _units(before + after)
        flat = lambda v: _units(v - (v*half).sum(-1)[..., None]*half)
        p, q = flat(mida - C), flat(midb - C)
        w = np.maximum(np.arccos(np.clip((p*q).sum(-1), -1, 1)), ROUND)[..., None]
        t = np.linspace(0, 1, k+1)[None, :, None]
        e = _units(np.sin((1-t)*w)*p + np.sin(t*w)*q)
        R = np.array([q['r'] for q in nodes])[:, None, None]
        arcs = C + e*R/np.linalg.norm(e - (e*before).sum(-1)[..., None]*before, axis=-1)[..., None]
        # Slices may touch, but not cross: along each line of the fillet the ball only goes forward
        went = np.vstack((np.zeros(k+1), np.cumsum(((arcs[1:]-arcs[:-1])*after[:-1]).sum(-1), axis=0)))
        goes = _ordered(went)
        arcs = arcs + (goes-went)[..., None]*half
        for z in range(k+1):    # where they touch they share the point
            group = np.r_[0, np.cumsum(np.diff(goes[:, z]) > 0)]
            arcs[:, z] = np.stack([np.bincount(group, arcs[:, z, i])/np.bincount(group) for i in range(3)], 1)[group]
        arcs[:, 0], arcs[:, -1] = [q['a'] for q in nodes], [q['b'] for q in nodes]

        arcs = list(arcs)
        for j, u, x in more[::-1]:    # where the tool has to pass a corner in between, a slice in between
            a, b = nodes[j-1], nodes[j]
            nodes.insert(j, {z: a[z]*(1-u) + b[z]*u for z in ('key', 'a', 'b', 'c', 'r')})
            arcs.insert(j, arcs[j-1]*(1-u) + arcs[j]*u)
            at = np.insert(at, j, x)
        out, keys, bulge = [], [q['key'] for q in nodes], np.array([s['bulge'] for s in many])
        for i, q in enumerate(nodes):
            if closed and not -1e-3*ROUND*r <= q['key'] < total - 1e-3*ROUND*r: continue
            near = (T >= keys[max(i-1, 0)] - ROUND*r) & (T <= keys[min(i+1, len(keys)-1)] + ROUND*r)
            s = dict(p=at_edge(edge, at[i]), tan=_unit(at_edge(tan, q['key'])), a=q['a'], b=q['b'], c=q['c'], r=q['r'], arc=arcs[i],
                bulge=bulge[near].max(initial=0))
            if not closed and i in (0, len(nodes)-1) and stops[i > 0]: s['arc'] = np.array([s['p']]*(k+1))
            out.append(s)
        return out if len(out) > 1 else slices

    # tools

    def tool(self, slices, closed, sign, ends, more):
        """
        The tool along one edge, in one or more parts. The planes at an end only cut that end: an edge that comes back
        past its own end, as round a teardrop, is not cut there again
        """
        r, n, parts, whole = self.r, len(slices), [], 0
        points = [np.vstack((self.arc(s), s['p'], s['a'], s['b'])) for s in slices]
        beyond = lambda i, e: any((points[i] @ a).min() < o - 1e-3*ROUND*r for a, o in ends[e])
        near = next((i for i in range(1, n) if not beyond(i, 0)), n-1) if ends[0] else 0
        far = next((i for i in range(n-2, -1, -1) if not beyond(i, 1)), 0) if ends[1] else n-1
        again = any(beyond(i, 0) for i in range(near, n)) or any(beyond(i, 1) for i in range(far+1))
        if not again or near > far:
            part = self.strip(slices, closed, sign, more)
            whole = part.volume()
            for plane in ends[0] + ends[1]: part = _trim(part, *plane)
            parts = [part]
        else:
            for x, y, planes in (0, near, ends[0]), (near, far, []), (far, n-1, ends[1]):
                if x == y: continue
                part = self.strip(slices[x:y+1], False, sign, (more[0] if x == 0 else 0, more[1] if y == n-1 else 0))
                whole += part.volume()
                for plane in planes: part = _trim(part, *plane)
                parts.append(part)
        if not sum(p.volume() for p in parts) > FINE*whole:
            raise FilletError(f'nothing is left of the {self.kind} near {_at(slices[n//2]["p"])}')
        return parts

    def arc(self, s):
        if 'arc' in s: return s['arc']
        a, b = s['a']-s['c'], s['b']-s['c']
        ra, rb = np.linalg.norm(a), np.linalg.norm(b)
        return np.array([s['c'] + (ra+(rb-ra)*t)*_slerp(a/ra, b/rb, t) for t in np.linspace(0, 1, self.k+1)])

    def strip(self, slices, closed, sign, more):
        r, rows = self.r, []
        for s in slices:
            c, arc = s['c'], self.arc(s)
            da, db = s['out'] if 'out' in s else (_unit(s['a']-c), _unit(s['b']-c))
            open_ = 1 + da @ db    # 0 if the two faces are back to back
            if np.linalg.norm(da-db) < ROUND: raise FilletError(f'the two faces run into each other near {_at(s["p"])}')
            # The tip is the edge itself, or where the tangents meet if that is further out, as on a round face
            meet = (s['b']-s['a']) @ db/(1 - (da @ db)**2)*(db - da*(da @ db)) + s['a'] if 'out' in s else c + s['r']*(da+db)/open_
            tips = [s['p']] + ([meet] if open_ > ROUND else [])
            tip = max(tips, key=lambda x: (x-c) @ (da+db))
            past = OVERLAP*r + s['bulge']
            tip = s['tip'] if 'tip' in s else tip + ((1 if sign > 0 else 5)*OVERLAP*r + s['bulge']/max(open_, ROUND))*(da+db)
            into = [da, db]
            for i, z in enumerate(('into_a', 'into_b')):
                if s.get(z) is None: continue
                into[i], arc = s[z], arc.copy()
                arc[-i] += 10*ROUND*r*s[z]    # not just on the corner of the walls, where rounding would decide
            rows.append(np.array([tip, arc[0]+past*into[0], *arc, arc[-1]+past*into[1]]))
        if not closed:
            if more[0]: rows.insert(0, rows[0] - more[0]*slices[0]['tan'])
            if more[1]: rows.append(rows[-1] + more[1]*slices[-1]['tan'])
        rows = np.array(rows)
        n, m, _ = rows.shape
        tris = []
        for i in range(n if closed else n-1):
            for j in range(m):
                a, b, c, d = i*m+j, i*m+(j+1) % m, (i+1) % n*m+j, (i+1) % n*m+(j+1) % m
                tris += [[a, c, d], [a, d, b]]
        if not closed:
            for j in range(1, m-1): tris += [[0, j, j+1], [(n-1)*m, (n-1)*m+j+1, (n-1)*m+j]]
        return _closed_mesh(rows.reshape(-1, 3), tris)

    # the result

    def tidy(self, part):
        """
        Without the threads and shells that are too thin to see, which rounding leaves where two surfaces nearly
        coincide. Simplifying numbers the faces anew, so find the old name of each by its place
        """
        r = self.r
        s = _names.Surfaces(part.manifold, part.names)
        mesh = part.manifold.simplify(FINE*r).to_mesh64()
        V, T = np.array(mesh.vert_properties)[:, :3], np.array(mesh.tri_verts).astype(np.int64)
        if len(mesh.merge_from_vert):
            to = np.arange(len(V))
            to[np.array(mesh.merge_from_vert).astype(int)] = np.array(mesh.merge_to_vert).astype(int)
            T = to[T]
        q, old = V[T], s.verts[s.tris]
        cross, was = (np.cross(x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]) for x in (q, old))
        size, was_size = np.linalg.norm(cross, axis=1), np.linalg.norm(was, axis=1)
        shell = _groups(len(V), T.ravel(), np.roll(T, 1, axis=1).ravel())[T[:, 0]]
        volume = np.bincount(shell, (q[:, 0]*np.cross(q[:, 1], q[:, 2])).sum(1)/6)
        depth = volume/np.maximum(np.bincount(shell, size/4), 1e-300)    # half of the skin is on either side
        drop = abs(depth) < FINE*r

        # the largest triangle speaks for its facet
        run, was_run = np.zeros(len(T), int), np.array([p for p, _ in s.names])[s.surface]
        for a, b, id, move in _names._runs(mesh):
            run[a:b] = next(i for i, (j, m) in enumerate(s.placed) if j == id and np.allclose(m, move, atol=ROUND))
        # Between a fillet and an uneven face there may be a sealed gap, or a bit of the tool that is joined to nothing
        round_ = np.array([w[0] == self.kind for w in self.kinds(s)])[run]
        some, all_ = np.zeros(len(volume), bool), np.zeros(len(volume), bool)
        some[shell[round_]] = all_[shell[round_]] = True
        all_[shell[~round_]] = False
        drop |= some & (depth < 0) & (depth > -self.uneven) | all_ & (volume < volume.max())
        keep = ~drop[shell]
        _, facet = np.unique(np.c_[run, np.array(mesh.face_id).astype(np.int64)], axis=0, return_inverse=True)
        facet, order = facet.ravel(), np.argsort(size)
        largest = np.zeros(facet.max() + 1, int)
        largest[facet[order]] = order
        place = lambda q: [tuple(x) for x in np.round(q.mean(1)/(ROUND*r)).tolist()]
        same = {(int(i), *x): j for j, (i, x) in enumerate(zip(was_run, place(old)))}
        middle, found = place(q), np.zeros(len(largest), int)
        for f, t in enumerate(largest):
            j = same.get((int(run[t]), *middle[t]))
            if j is None: j = self.under(q[t], cross[t], np.flatnonzero(was_run == run[t]), old, was, was_size, s.surface)
            found[f] = j
        return _solid(*_names.replace_mesh(part.manifold, part.names, V, T[keep], found[facet][keep]))

    def kinds(self, s):
        """The name of the first face of each original"""
        out = [('',)]*len(s.placed)
        for i, name in s.names[::-1]: out[i] = name
        return out

    def under(self, tri, cross, among, old, was, size, surface):
        """The old triangle that a new one lies on"""
        if (surface[among] == surface[among[0]]).all(): return among[0]
        among = among[size[among] > (ROUND*self.r)**2]
        x, q, n = tri.mean(0), old[among], was[among]/size[among][:, None]
        away = np.linalg.norm(q-x, axis=2).max()
        off = abs(((x-q[:, 0])*n).sum(1)) + away*np.maximum(0, 1 - n @ (cross/max(np.linalg.norm(cross), 1e-300)))
        side = np.roll(q, -1, axis=1) - q
        inside = ((np.cross(n[:, None], side)*(x-q)).sum(2)/np.maximum(np.linalg.norm(side, axis=2), 1e-300)).min(1)
        return among[np.argmin(off + np.maximum(0, -inside))]


def _identity(s):
    """Which original each surface is of, where it sits, and which of its faces it is, since names are not unique"""
    return [(s.placed[p][0], tuple(np.round(s.placed[p][1], 6).ravel().tolist()), name) for p, name in s.names]

def _ordered(V):
    """The nearest list to V that never goes down, for each column"""
    V = V.copy()
    for z in range(V.shape[1]):
        out = []
        for v in V[:, z]:
            out.append((v, 1))
            while len(out) > 1 and out[-2][0] > out[-1][0]:
                (b, q), (a, p) = out.pop(), out.pop()
                out.append(((a*p+b*q)/(p+q), p+q))
        V[:, z] = np.concatenate([[v]*q for v, q in out])
    return V

def _ball_patch(a, b, c, k):
    """Points on the ball between three directions, that has k+1 of them along each side"""
    def one(p, q, s, wp, wq, ws):
        return s if wp+wq == 0 else _slerp(_slerp(p, s, ws/k), _slerp(q, s, ws/k), wq/(wp+wq))
    return [_unit(one(a, b, c, k-i, i-j, j) + one(b, c, a, i-j, j, k-i) + one(c, a, b, j, k-i, i-j))
        for i in range(k+1) for j in range(i+1)]
