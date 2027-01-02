"""
Fillets as a walk over a graph.

The chosen edges are a graph, and its nodes are the corners where they end, branch, or change between inside and
outside. Along each run of edges a ball rolls between the two sides, and its contacts are traced over the mesh: that is
the halfpipe. Where the ball is stopped by another facet of the same side its path turns, and the two halfpipes meet in
a miter. At a node the pipes are joined by a patch. Then the strips and patches replace what is between their rims.

Nothing here asks what kind of shape it is. Inside or outside is only the sign of an edge.
"""
import numpy as np
from manifold3d import Error, Manifold, get_circular_segments, triangulate

from . import names as _names
from .names import FilletError

EPS = 1e-7      # the same place, in units of r
ON = 2e-5       # a contact is on a crease
SAME = 1e-6     # two points of the new surface are one
EXACT = 1e-6    # as much as rounding may take off a radius that fits exactly


def _unit(v):
    return v/max((v @ v)**.5, 1e-300)

def _dot(a, b):
    return np.einsum('...i,...i', a, b)

def _at(p):
    return '({:.4g}, {:.4g}, {:.4g})'.format(*p)


def _solid(manifold, names):
    from .badcad import Solid
    if manifold.status() != Error.NoError: raise FilletError(f'the result is no closed shape: {manifold.status().name}')
    return Solid(manifold, names)


class Pinch(Exception):
    """The edge fades out at a vertex, where the ball has both contacts in one point, and comes back behind it"""


class Net:
    """The triangles of a part, their neighbours, the chosen edges, and which edges end a face: its walls"""
    def __init__(self, part, s, mask, r, sharp, uneven):
        self.s = s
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
        bent = (off[facet] > 1e-4*r) & (area > (1e-6*r)**2)
        self.n[bent] = cross[bent]/area[bent][:, None]
        facet[bent] = len(first) + np.arange(bent.sum())
        self.facet = facet

        order = np.argsort(area, kind='stable')    # so that the largest triangle speaks for its facet
        self.normal = {int(f): self.n[i] for f, i in zip(facet[order], order)}
        self.point = {int(f): self.P[self.T[i, 0]] for f, i in zip(facet[order], order)}

        # Sharp bends are walls, but a shallow fold inside one face is only uneven
        side = np.linalg.norm(self.P[self.end] - self.P[self.start], axis=1).reshape(-1, 3).max(1)
        longest = np.zeros(facet.max() + 1)
        np.maximum.at(longest, facet, side)
        width = np.where(bent, area/side, size[np.where(bent, 0, facet)]/np.maximum(longest[facet], 1e-300))
        slim = width < uneven
        level = (self.n[own]*self.n[across]).sum(1)
        same = s.surface[own] == s.surface[across]
        # A slim facet is only a fold on its long sides. It ends at its short sides, and those can be edges
        shallow = np.zeros(len(own), bool)
        h = np.flatnonzero(same & slim[own])
        shallow[h] = self._depth(h) < uneven
        fold = same & (shallow | shallow[self.twin])
        self.chosen = mask | mask[self.twin]
        self.wall = (level < np.cos(np.radians(sharp))) & ~fold | self.chosen
        inward = np.cross(self.n[across], self.P[self.start] - self.P[self.end])
        self.convex = (self.n[own]*inward).sum(1) < 0

    def _depth(self, hs):
        """How far the facet of each half edge goes away from that edge"""
        order = np.argsort(self.facet, kind='stable')
        f, sorted_ = self.facet[hs//3], self.facet[order]
        first, count = np.searchsorted(sorted_, f), np.searchsorted(sorted_, f, side='right') - np.searchsorted(sorted_, f)
        which = np.repeat(np.arange(len(hs)), count)
        tri = order[np.repeat(first - np.cumsum(count) + count, count) + np.arange(count.sum())]
        at, along = self.P[self.start[hs]], self.P[self.end[hs]] - self.P[self.start[hs]]
        along = along/np.maximum(np.linalg.norm(along, axis=1), 1e-300)[:, None]
        x = self.P[self.T[tri]] - at[which][:, None]
        x = x - (x*along[which][:, None]).sum(2)[..., None]*along[which][:, None]
        far = np.zeros(len(hs))
        np.maximum.at(far, which, np.linalg.norm(x, axis=2).max(1))
        return far

    def way(self, h):
        d = self.P[self.end[h]] - self.P[self.start[h]]
        return d/np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-300)


class Side:
    """Triangles that a ball rolls on"""
    def __init__(self, net, rows):
        self.rows = np.asarray(rows, int)
        q = net.P[net.T[self.rows]]
        self.a, self.d = q, np.roll(q, -1, axis=1) - q
        self.dd = np.maximum((self.d**2).sum(2), 1e-300)
        self.n, self.facet = net.n[self.rows], net.facet[self.rows]
        self.inward = np.cross(self.n[:, None], self.d)
        self.each = np.arange(len(q))

    def nearest(self, x):
        """The nearest point of each triangle, and how far that is"""
        w = x - self.a
        u = np.minimum(np.maximum(_dot(w, self.d)/self.dd, 0), 1)
        rim = u[..., None]*self.d - w
        away = _dot(rim, rim)
        i = self.each, away.argmin(1)
        h = _dot(w[:, 0], self.n)
        inside = _dot(w, self.inward).min(1) >= 0
        return np.where(inside, abs(h), np.sqrt(away[i])), x + np.where(inside[:, None], -h[:, None]*self.n, rim[i])

    def comes(self, x, t, far, rows=slice(None)):
        """How far a point at x can go along t until it is that near to one of some triangles"""
        a, d, n, dd, inward = (z[rows] for z in (self.a, self.d, self.n, self.dd, self.inward))
        if not len(a): return np.inf
        w, down = x - a, n @ t
        best = np.inf
        with np.errstate(all='ignore'):
            h = (w[:, 0]*n).sum(1)      # their planes
            z = np.where(h*down < 0, (np.sign(h)*far - h)/down, np.inf)
            q = w + np.where(np.isfinite(z), z, 0)[:, None, None]*t
            ok = (z > -1e-9*far) & np.isfinite(z) & ((q*inward).sum(2) >= 0).all(1)
            if ok.any(): best = z[ok].min()
            # their edges, and then their corners
            u, v = (w*d).sum(2)/dd, (d @ t)/dd
            m, k = w - u[..., None]*d, t - v[..., None]*d
            for p, g, edge in (m, k, True), (w, np.broadcast_to(t, w.shape), False):
                A, B, C = (g*g).sum(2), (p*g).sum(2), (p*p).sum(2) - far*far
                z = np.where(B < 0, (-B - np.sqrt(B*B - A*C))/A, np.inf)
                ok = z > -1e-9*far
                if edge: ok &= (u + z*v >= 0) & (u + z*v <= 1)
                if ok.any(): best = min(best, z[ok].min())
        return max(best, 0)

    def leaves(self, x, t, rows):
        """How far a point at x on some triangles in one plane can go along t until it is on none of them"""
        w, far, lo, hi = x - self.a[rows], np.sqrt(self.dd[rows]), None, None
        h, g = (w*self.inward[rows]).sum(2)/far, (self.inward[rows] @ t)/far
        with np.errstate(all='ignore'): z = -h/g
        tol = 1e-9*far.max()
        lo = np.where(g > 1e-12, z, np.where((abs(g) <= 1e-12) & (h < -tol), np.inf, -np.inf)).max(1)
        hi = np.where(g < -1e-12, z, np.inf).min(1)
        at = 0.
        for i in np.argsort(lo):
            if lo[i] > at + tol: break
            if hi[i] > lo[i]: at = max(at, hi[i])
        return at

    def near(self, x, far):
        """Only the triangles within that distance"""
        return self.only(self.nearest(x)[0] < far)

    def round(self, x, far):
        """At least the triangles within that distance. The same as the last time, if those are among them"""
        last = self.__dict__.get('last')
        if last is None or np.linalg.norm(x - last[0]) + far > last[1]: last = self.last = x, 2*far, self.near(x, 2*far)
        return last[2]

    def only(self, keep):
        out = object.__new__(Side)
        for z in ('rows', 'a', 'd', 'dd', 'n', 'facet', 'inward'): setattr(out, z, getattr(self, z)[keep])
        out.each = np.arange(len(out.a))
        return out


def level(net, r):
    """Makes one facet of those that lie in one plane, as earlier cuts leave a face in pieces"""
    own = np.arange(len(net.twin))//3
    f, g = net.facet[own], net.facet[net.twin//3]
    count = net.facet.max() + 1
    cross = np.cross(net.P[net.T[:, 1]] - net.P[net.T[:, 0]], net.P[net.T[:, 2]] - net.P[net.T[:, 0]])
    area = np.bincount(net.facet, np.linalg.norm(cross, axis=1), count)
    surface = net.s.surface
    h = np.flatnonzero((f != g) & ~net.chosen & (surface[own] == surface[net.twin//3]) & (area[f] >= area[g]))
    if not len(h): return
    corners, root = {}, list(range(count))
    for t, x in enumerate(net.facet.tolist()): corners.setdefault(x, []).append(t)
    def find(x):
        while root[x] != x: x = root[x]
        return x
    for a, b in {(int(x), int(y)) for x, y in zip(f[h], g[h])}:
        if net.normal[a] @ net.normal[b] < 1 - 1e-4: continue
        p = net.P[net.T[corners[b]].ravel()]
        if abs((p - net.point[a]) @ net.normal[a]).max() < EPS*r: root[find(a)] = find(b)
    new = np.array([find(x) for x in range(count)])[net.facet]
    total = np.zeros((count, 3))
    np.add.at(total, new, cross)
    for x in np.flatnonzero(np.bincount(new, minlength=count)).tolist():
        if x == find(x) and np.linalg.norm(total[x]) > 1e-12*r*r and (new != net.facet)[new == x].any(): net.normal[x] = _unit(total[x])
    net.facet = new
    net.n = np.array([net.normal[x] for x in new.tolist()])


def _loops(net, f):
    """The borders of a flat facet, as loops of its half edges. Those that go round a hole in it are marked"""
    h = np.flatnonzero(net.facet == f)
    h = (3*h[:, None] + np.arange(3)).ravel()
    out, n, found = {}, net.normal[f], []
    for x in h[net.facet[net.twin[h]//3] != f].tolist(): out.setdefault(int(net.start[x]), []).append(x)
    while out:
        loop = [next(iter(out.values()))[0]]
        while int(net.end[loop[-1]]) in out and net.end[loop[-1]] != net.start[loop[0]]: loop.append(out[int(net.end[loop[-1]])][0])
        for x in loop:
            out[int(net.start[x])].remove(x)
            if not out[int(net.start[x])]: del out[int(net.start[x])]
        p = net.P[net.start[loop]] - net.P[net.start[loop[0]]]
        found.append((loop, np.cross(p, np.roll(p, -1, 0)).sum(0) @ n < 0))
    return found


def features(net, r, sizes, kind):
    """
    The holes and posts on the flat faces beside the edges that are where the new face will be, as the triangles of each,
    and the loops where it meets the rest. Nothing there is beside the edges, so it can wait until they are done
    """
    beside, found, seen = {}, [], set()
    for h in np.flatnonzero(net.chosen).tolist(): beside.setdefault(int(net.facet[h//3]), []).append(h)
    for f, edges in beside.items():
        inner = [l for l, hole in _loops(net, f) if hole and not net.chosen[l].any()]
        if not inner: continue
        edges = np.array(edges)
        angle = np.arccos(np.clip((net.n[edges//3]*net.n[net.twin[edges]//3]).sum(1), -1, 1))
        reach = sizes[edges] if kind == 'chamfer' else r*np.tan(angle/2)
        a, t, long = net.P[net.start[edges]], net.way(edges), np.linalg.norm(net.P[net.end[edges]] - net.P[net.start[edges]], axis=1)
        for loop in inner:
            x, y = net.P[net.start[loop]], net.P[net.end[loop]]
            p = (x[:, None] + np.linspace(0, 1, 9)[:, None]*(y-x)[:, None]).reshape(-1, 3)[:, None]
            q = a + np.clip(((p-a)*t).sum(2), 0, long)[..., None]*t
            if not (np.linalg.norm(p-q, axis=2) < reach).any() or loop[0] in seen: continue
            # all that hangs on it, up to where that ends in other flat faces
            mouths, tris, todo = [], {int(net.twin[x])//3 for x in loop}, [int(net.twin[x])//3 for x in loop]
            ends = set(loop)
            mouths.append(loop)
            while todo and mouths:
                k = todo.pop()
                for x in range(3*k, 3*k+3):
                    y = int(net.twin[x])
                    if y in ends or y//3 in tris: continue
                    if net.chosen[x]: mouths = []; break
                    g = int(net.facet[y//3])
                    other = next((l for l, hole in _loops(net, g) if hole and y in l), None) if g != net.facet[k] and net.wall[y] else None
                    if other:
                        mouths.append(other)
                        ends |= set(other)
                    else:
                        tris.add(y//3)
                        todo.append(y//3)
            if not mouths: continue
            hole = all(net.convex[x] for l in mouths for x in l)
            if not hole and (any(net.convex[x] for l in mouths for x in l) or net.convex[edges].any()): continue
            seen |= ends
            found.append((sorted(tris), mouths))
    return found


def without(part, net, found):
    """The part without some of its features, with flat faces where they were"""
    gone, tris, parent = set(), [], []
    for rows, mouths in found:
        gone |= set(rows)
        for loop in mouths:
            f = int(net.facet[loop[0]//3])
            v = net.twin[loop[::-1]]
            v, n = net.start[v], net.normal[f]
            x = _unit(np.cross(n, np.eye(3)[abs(n).argmin()]))
            tris += v[triangulate([net.P[v] @ np.array([x, np.cross(n, x)]).T], 0, False)].tolist()
            parent += [loop[0]//3]*(len(tris)-len(parent))
    keep = np.array(sorted(set(range(len(net.T))) - gone))
    return _solid(*_names.stitched(net.s, part.names, net.P, np.vstack((net.T[keep], tris)), np.r_[keep, parent], 'fillet'))


class Graph:
    """The chosen edges as runs of half edges between nodes, and the nodes with what is around them"""
    def __init__(self, net):
        self.net = net
        out = {}
        for h in np.flatnonzero(net.chosen).tolist(): out.setdefault(int(net.start[h]), []).append(h)
        self.out = out
        through = lambda v: len(out[v]) == 2 and net.convex[out[v][0]] == net.convex[out[v][1]]
        self.nodes = {v for v in out if not through(v)}
        self.pinched = set()
        self.split()

    def split(self):
        net, out = self.net, self.out
        self.runs, used = [], set()
        def follow(h):
            path = [h]
            while int(net.end[path[-1]]) not in self.nodes:
                h = next(x for x in out[int(net.end[path[-1]])] if x != net.twin[path[-1]])
                if h == path[0]: return path, True
                path.append(h)
            return path, False
        starts = [h for v in sorted(self.nodes) for h in out[v]] + np.flatnonzero(net.chosen).tolist()
        for h in starts:
            if h in used: continue
            path, closed = follow(h)
            for x in path: used |= {x, int(net.twin[x])}
            self.runs.append((path, closed))

    def around(self, v):
        """The chosen edges out of v in order, each with the triangles between it and the next one"""
        net, found = self.net, {}
        for h in self.out[v]:
            tris, x = [], h
            while True:
                tris.append(x//3)
                x = int(net.twin[3*(x//3) + (x+2) % 3])
                if net.chosen[x]: break
            found[h] = tris, x
        order = [self.out[v][0]]
        while len(order) < len(found): order.append(found[order[-1]][1])
        return [(h, found[h][0]) for h in order]


class Station:
    """The ball at rest: its centre, a contact on each side with the facets that it is on, and the way that it goes"""
    def __init__(self, c, a, b, fa, fb, t):
        self.c, self.a, self.b, self.fa, self.fb, self.t = c, a, b, fa, fb, t
        self.turn = None    # a second station in the same place, where the path turns

    def back(self):
        s = Station(self.c, self.b, self.a, self.fb, self.fa, -self.t)
        if hasattr(self, 'row'): s.row = self.row[0][::-1], self.row[1][-1] - self.row[1][::-1]
        return s


def _turn(f, lo, hi, end, tol):
    """
    Two places next to each other where the values of f go from all over 0 to not so. Each mostly goes evenly, or does
    so from where it goes below 0
    """
    low, past = None, None
    for count in range(1000):
        if hi - lo <= tol: break
        mid = (lo+hi)/2
        if count % 3 < 2 and low is not None and end is not None:
            k = np.flatnonzero(end <= 0)
            if count % 3 == 0: guess = lo + (hi-lo)*(low[k]/(low[k]-end[k])).min()
            else:
                down = (past[1][k] - end[k])/(past[0] - hi) if past is not None and past[1] is not None else np.zeros(1)
                guess = (hi - end[k][down < 0]/down[down < 0]).min() if (down < 0).any() else mid
            # right beside that place, so that it is soon between two that are next to each other
            if lo < guess < hi: mid = guess + tol*.4*(1 if guess - lo < hi - guess else -1)
            mid = min(max(mid, lo + tol*.3), hi - tol*.3)
        x = f(mid)
        if x is not None and (x > 0).all(): lo, low = mid, x
        else: past, hi, end = (hi, end), mid, x
    return lo, hi


class Roll:
    """A ball that rolls between two sides"""
    def __init__(self, r, sign, sides, others, step):
        self.r, self.sign, self.sides, self.others, self.step = r, sign, sides, others, step
        self.at = self.wide = None

    def local(self, c):
        if self.at is None or np.linalg.norm(c - self.at) > self.r:
            self.at = c
            self.here = [s.near(c, 5*self.r) for s in self.sides]
            self.third = self.others.near(c, 5*self.r) if self.others is not None and len(self.others.rows) else None
            if not all(len(s.rows) for s in self.here): raise FilletError(f'r={self.r:g} does not fit near {_at(c)}')
        return self.here

    def rest(self, c, t, last=None, jump=None):
        """The ball near c in the plane across t that touches both sides. With `last`, near its old contacts"""
        sides, r, c0 = self.local(c), self.r, c
        for _ in range(40):
            found = []
            for s, q0 in zip(sides, last or (None, None)):
                d, q = s.nearest(c)
                if q0 is not None: d = np.where(((q-q0)**2).sum(1) < jump*jump, d, np.inf)
                i = d.argmin()
                if not np.isfinite(d[i]): return None
                found.append((d[i], q[i]))
            (da, a), (db, b) = found
            miss = np.array([da-r, db-r, (c-c0) @ t])
            if abs(miss).max() < 1e-11*r: return c, a, b
            m = np.array([(c-a)/max(da, 1e-300), (c-b)/max(db, 1e-300), t])
            move = np.linalg.lstsq(m, miss, rcond=None)[0]
            c = c - move*min(1, r/3/max(np.linalg.norm(move), 1e-300))
        return (c, a, b) if abs(miss).max() < 1e-8*r else None

    def facets(self, side, q):
        d, _ = self.here[side].nearest(q)
        return frozenset(self.here[side].facet[d < ON*self.r].tolist())

    def flat(self, i, s):
        """Whether the ball lies on the plane of its one facet there, and not on the border of it"""
        (f,), q = (s.fb, s.b) if i else (s.fa, s.a)
        side = self.here[i]
        at = np.flatnonzero(side.facet == f)
        return not len(at) or abs((s.c - q) @ side.n[at[0]]) > self.r*(1 - 1e-9)

    def station(self, c, a, b, t=None):
        fa, fb = self.facets(0, a), self.facets(1, b)
        if t is not None:
            way = np.cross(c-a, c-b)
            if np.linalg.norm(way) > 1e-9*self.r**2: t = _unit(way)*(1 if way @ t > 0 else -1)
        return Station(c, a, b, fa, fb, t)

    def blocked(self, c):
        """Whether the ball at c has gone into one of its sides, or touches another face"""
        for s in self.local(c):
            if s.nearest(c)[0].min() < self.r*(1 - 3*EPS): return 'side'
        if self.third is not None and len(self.third.rows) and self.third.nearest(c)[0].min() < self.r*(1 - 3*EPS): return 'other'

    def go(self, s, stop, start=None):
        """Rolls on from a station until `stop(c)` is over 0, or another face is touched, or it is back at the start"""
        try: return self.roll(s, stop, start)
        finally: self.widen()

    def narrow(self, c):
        """Only what a ball can touch within a few steps, which is much less to look at"""
        self.local(c)
        self.wide = self.at, self.here, self.third
        far = self.r + 3*self.step
        self.here = [x.near(c, far) for x in self.here]
        self.third = self.third.near(c, far) if self.third is not None and len(self.third.rows) else None

    def widen(self):
        if self.wide: self.at, self.here, self.third = self.wide
        self.wide = None

    def roll(self, s, stop, start):
        r, out, seen = self.r, [s], {}
        for count in range(20000):
            self.widen()
            s = out[-1]
            if start is not None:
                # A ball that just fits may leave the place where it started for good, and go round without it
                for i in seen.setdefault((s.fa, s.fb), []):
                    z = out[i]
                    if all(np.linalg.norm(x-y) < 1e-6*r for x, y in ((s.c, z.c), (s.a, z.a), (s.b, z.b))) and s.t @ z.t > 0 and len(out)-i > 3:
                        return out[i:-1], 'closed'
                seen[s.fa, s.fb].append(len(out)-1)
            s = s.turn or s
            # also on the one facet at the border of a side the ball may pivot
            single = len(s.fa) == len(s.fb) == 1 and all(self.flat(i, s) for i in (0, 1))
            if single:    # two planes: the path is straight, up to the next event
                def fine(x):
                    c = s.c + x*s.t
                    if stop(c) > 0 or self.blocked(c): return False
                    return self.facets(0, s.a + x*s.t) == s.fa and self.facets(1, s.b + x*s.t) == s.fb
                x, y = self.event(s, stop, fine) or (0, None)
                while y is None:
                    y = x + r/6
                    if not fine(y): break
                    x, y = y, None
                    if x > 1e4*r: raise FilletError('the edge has no end')
                move = lambda x: self.moved(s, x*s.t)
            else:
                self.narrow(s.c)
                x, y = 0, self.step
                def at(x):
                    found = self.rest(s.c + x*s.t, s.t, (s.a, s.b), 6*x + 1e-3*r)
                    return found and self.station(*found, s.t)
                def fine(x):
                    """How far each of the things that can end this is from doing so. None where the ball cannot be"""
                    found = self.rest(s.c + x*s.t, s.t, (s.a, s.b), 6*x + 1e-3*r)
                    if found is None or (found[2] - found[1]) @ (s.b - s.a) <= 0: return None
                    c, near = found[0], r*(1 - 3*EPS)
                    left = [-stop(c) or 1.]
                    left.append(self.third.nearest(c)[0].min() - near if self.third is not None and len(self.third.rows) else 1.)
                    for side, f, q in zip(self.here, (s.fa, s.fb), found[1:]):
                        rows = np.isin(side.facet, list(f))
                        d = side.nearest(c)[0]
                        left += [d[rows].min() - near if rows.any() else -1., d[~rows].min() - near if not rows.all() else 1.]
                        d = side.nearest(q)[0]
                        left += [d[~rows].min() - ON*r if not rows.all() else 1.]
                        left += [ON*r - max((d[side.facet == x].min(initial=r) for x in f), default=0)]
                    return np.array(left)
                end = fine(y)
                if end is not None and (end > 0).all():
                    out.append(at(y))
                    x = None
                move = at
            far = y
            if start is not None and count > 2 and s.fa & start.fa and s.fb & start.fb and s.t @ start.t > 0:
                back = start.c - s.c
                u = back @ s.t
                if -1e-6*r < u <= far + 1e-6*r + (self.step if not single else 0) and np.linalg.norm(back - u*s.t) < (1e-3*r if single else .3*self.step):
                    if x is None: out.pop()
                    return out, 'closed'
            if x is None: continue
            lo, hi = x, y
            if single:
                while hi - lo > EPS*r/30:
                    mid = (lo+hi)/2
                    if fine(mid): lo = mid
                    else: hi = mid
            else: lo, hi = _turn(fine, lo, hi, end, EPS*r/30)
            z = move(lo) if lo > 0 else s
            c = z.c
            after = move(hi) if not single else None
            moved = np.linalg.norm(c - s.c) > 3*EPS*r
            probe = c + (hi-lo+EPS*r*30)*(z.t)
            why = self.blocked(probe)
            if stop(probe) > 0 or why == 'other':
                if why == 'other':
                    d, q = self.third.nearest(z.c)
                    self.exactly(z, self.third, q[d.argmin()])
                if moved: out.append(z)
                return out, why or 'stop'
            if moved:
                out.append(z)
            if np.linalg.norm(z.a - z.b) < 1e-3*r: return out, 'pinch'
            if why == 'side':
                turned = self.turned(z)
                if turned is not None:
                    if not moved and np.linalg.norm(z.c - out[-1].c) > 3*EPS*r: out.append(z)
                    out[-1].turn = turned
                    continue
            # it goes over a crease, or starts or ends to pivot
            if moved and len(z.fa | z.fb) > len(s.fa | s.fb): continue
            for push in (1e-4*r, 1e-3*r):
                found = self.rest(c + push*z.t, z.t, (z.a, z.b), .1*r)
                if found is None: continue
                n = self.station(*found, z.t)
                if (n.fa, n.fb) != (z.fa, z.fb) or push == 1e-3*r: break
            else: raise FilletError(f'the ball of r={r:g} gets stuck near {_at(c)}')
            if max(np.linalg.norm(n.a - z.a), np.linalg.norm(n.b - z.b)) > 30*push:      # a turn that is next to nothing
                turned = self.turned(z)
                if turned is not None:
                    if not moved: out.append(z)
                    out[-1].turn = turned
                    continue
            n.skip = True
            out.append(n)
        raise FilletError(f'the ball of r={r:g} never comes to an end near {_at(s.c)}')

    def exactly(self, z, third, near):
        """Puts a ball that touches something else near a point right where it touches both sides and that. Gives the contact there"""
        r, (one, two) = self.r, self.here
        on = [(one.only(np.isin(one.facet, list(z.fa))), z.a), (two.only(np.isin(two.facet, list(z.fb))), z.b), (third, near)]
        c = z.c
        for _ in range(20):
            found = []
            for x, q in on:
                d, p = x.nearest(c)
                d = np.where(((p-q)**2).sum(1) < (1e-3*r)**2, d, np.inf)
                found.append((d.min(), p[d.argmin()]))
            miss = np.array([d for d, _ in found]) - r
            if not np.isfinite(miss).all() or abs(miss).max() < 1e-13*r: break
            m = np.array([_unit(c-p) for _, p in found])
            c = c - np.linalg.lstsq(m, miss, rcond=1e-6)[0]
        if np.isfinite(miss).all() and abs(miss).max() < 1e-9*r and np.linalg.norm(c - z.c) < 1e-4*r:
            z.c, z.a, z.b = c, found[0][1], found[1][1]
            return found[2][1]

    def event(self, s, stop, fine):
        """For a ball on two planes, just before and just after the place where something changes"""
        r, x, t = self.r, 0., s.t
        for _ in range(10000):
            sides = self.local(s.c + x*t)
            far = [2*r]     # what is near is known that far
            for side, q, f in zip(sides, (s.a, s.b), (s.fa, s.fb)):
                own = np.isin(side.facet, list(f))
                if not own.any(): return None
                far += [side.comes(s.c + x*t, t, r*(1 - 3*EPS)), side.comes(q + x*t, t, ON*r, ~own), side.leaves(q + x*t, t, own)]
            if self.third is not None and len(self.third.rows): far.append(self.third.comes(s.c + x*t, t, r*(1 - 3*EPS)))
            y = x + min(far)
            if stop(s.c + y*t) > 0:
                lo, hi = x, y
                while hi - lo > EPS*r/60:
                    mid = (lo+hi)/2
                    if stop(s.c + mid*t) > 0: hi = mid
                    else: lo = mid
                y = hi
            elif min(far) == 2*r:
                x = y
                continue
            lo, hi = max(y - EPS*r/80, 0), y + EPS*r/80
            return (lo, hi) if not fine(hi) and (lo == 0 or fine(lo)) else None

    def moved(self, s, by):
        return Station(s.c+by, s.a+by, s.b+by, self.facets(0, s.a+by), self.facets(1, s.b+by), s.t)

    def turned(self, z):
        """Where a side stops the ball, it leaves its old contact there and goes on along the new one"""
        # what it has gone into, rather than what it is just near to
        return self.turning(z, 1 - 2.5*EPS) or self.turning(z, 1 + 20*EPS)

    def turning(self, z, near):
        r, best = self.r, None
        for i, old in enumerate((z.a, z.b)):
            d, q = self.here[i].nearest(z.c)
            on = np.flatnonzero((d < r*near) & (((q-old)**2).sum(1) > (1e-4*r)**2))
            for j in on:
                if int(self.here[i].facet[j]) in (z.fb if i else z.fa): continue     # a plane is touched in one place
                if z.t @ (z.c - q[j]) > 0: continue     # it goes away from that
                new = (q[j], z.b) if i == 0 else (z.a, q[j])
                way = np.cross(z.c - new[0], z.c - new[1])
                if np.linalg.norm(way) < 1e-9*r*r: continue
                way = _unit(way)
                # away from the old contact. Between two that are almost in one plane that is the way it came
                away = way @ (z.c - old)
                if abs(away) < 1e-9*r: continue
                way = way*np.sign(away if abs(away) > 1e-3*r else way @ z.t)
                # of several, the one that leaves all others
                worst = min((way @ (z.c - q[k]) for k in on), default=0)
                if best is None or worst > best[0] + 1e-9*r: best = worst, new, way, self.sides[i], i, j
        if best is None: return None
        _, (a, b), way, side, i, j = best
        # right where it touches all three
        q = self.exactly(z, self.here[i].only([j]), a if i == 0 else b)
        if q is not None: a, b = (q, z.b) if i == 0 else (z.a, q)
        out = Station(z.c, a, b, self.facets(0, a), self.facets(1, b), way)
        out.side = side
        return out


def run_out(arc, places, both, t, side, c, m, z, net, r):
    """
    Where the lines along t from the points of an arc stop: at the miter with the next pipe, or at a facet of the side if
    that comes first, or if the next pipe is not as wide as `both`. There is a point wherever that goes over from one to the other. Gives the points, their places, and
    what each is on, where -1 is the miter
    """
    inside = (z.c - z.a) @ net.normal[min(z.fa)] > 0
    if places[-1] <= both:      # nothing goes past the miter
        side = side.round(c, 1.1*r + max(abs((c - arc(w)) @ m) for w in places)/abs(t @ m))
    down = side.n @ t
    faces = np.flatnonzero((down < -1e-9) if inside else (down > 1e-9))
    a, d, n, dd, inward, facet = side.a[faces], side.d[faces], side.n[faces], side.dd[faces], side.inward[faces], side.facet[faces]
    down, wide = down[faces], np.sqrt(dd)
    def hit(w):
        q = arc(w)
        far, on = ((c - q) @ m)/(t @ m), {-1}
        x = _dot(a[:, 0] - q, n)/down
        ok = (x > -1e-7*r) & ((x < far + 1e-7*r) | (w > both + 1e-7))
        if ok.any():
            k = np.flatnonzero(ok)
            p = q + x[k, None]*t
            ok[k] = (_dot(p[:, None] - a[k], inward[k])/wide[k] > -SAME*r).all(1)
        if ok.any():
            x0 = x[ok].min()
            if w > both + 1e-7: far = x0 + r
            if x0 < far + 1e-7*r:
                if x0 < far - 1e-7*r: far, on = x0, set()
                on |= set(facet[ok & (x < x0 + 1e-7*r)].tolist())
        return q + far*t, frozenset(on)
    points, found, faces = _changes(hit, places, z.fb)
    # where it ends past its facet, over one that is lower
    far, q = side.nearest(points[-1])
    if far.min() < 1e-2*r:
        if far.min() > 1e-7*r: points[-1] = q[far.argmin()]
        faces[-1] = faces[-1] - z.fb | frozenset(side.facet[side.nearest(points[-1])[0] < 1e-7*r].tolist())
    return points, found, faces


def _changes(hit, places, last=None):
    """The points at some places and what each is on, with a point wherever that changes"""
    p, on = hit(places[0])
    points, found, faces = [p], [places[0]], [on]
    for i, w in enumerate(places[1:]):
        p, on = hit(w)
        if i == len(places)-2 and last:     # it ends along a facet, next to what it came to before
            q, g = hit(w - 1e-6)
            if not g & on: p, on = q, g
            on = on | last
        for _ in range(20):      # one facet after the other
            if faces[-1] & on: break
            lo, hi, best, over = found[-1], w, None, on
            for _ in range(45):
                mid = (lo+hi)/2
                y, g = hit(mid)
                if g & faces[-1]: lo, best = mid, (y, g)
                else: hi, over = mid, g
                if len(g) > 1 and g & faces[-1]:
                    over = g
                    break
            points.append(best[0] if best else points[-1])
            faces.append((best[1] if best else faces[-1]) | over)
            found.append(lo)
        points.append(p)
        found.append(w)
        faces.append(on)
    return np.array(points), found, faces


def lay(line, places, t, side, at, normal, r):
    """
    Where the lines along t from the points of an arc come to a side. The plane at `at` stands in where there is nothing,
    as facet -1
    """
    down = side.n @ t
    def hit(w):
        q = line(w)
        far = ((at - q) @ normal)/(t @ normal)
        with np.errstate(all='ignore'): x = ((side.a[:, 0] - q)*side.n).sum(1)/down
        x = np.where(down*(t @ normal) > 1e-9*abs(t @ normal), x, np.nan)
        p = q + x[:, None]*t
        inside = ((p[:, None] - side.a)*side.inward).sum(2)/np.sqrt(side.dd)
        ok = np.flatnonzero((inside > -1e-7*r).all(1))
        if not len(ok): return q + far*t, frozenset([-1])
        x0 = x[ok[abs(x[ok] - far).argmin()]]
        return q + x0*t, frozenset(side.facet[ok[abs(x[ok] - x0) < 1e-7*r]].tolist())
    return _changes(hit, places)


def wall_between(net, t, u, v):
    """Whether the edge from v between two triangles is a wall"""
    return any(net.wall[x] for x in range(3*t, 3*t+3) if int(net.twin[x])//3 == u and v in (net.start[x], net.end[x]))


def sides_of(net, graph, path, closed, whole=True):
    """The triangles that belong to the left and to the right of a run, and all that an open end runs out into"""
    import heapq
    left, right = [h//3 for h in path], [int(net.twin[h])//3 for h in path]
    label, beyond = {}, {}
    for end in () if closed else (0, 1):
        h = int(net.twin[path[-1]]) if end else path[0]
        v = int(net.start[h])
        if len(graph.out[v]) != 1: continue
        # Round the corner from one side to the other. What is behind a wall on both ways is not rolled on
        (_, tris), = graph.around(v)
        cuts = [i for i in range(len(tris)-1) if wall_between(net, tris[i], tris[i+1], v)]
        if len(cuts) < 2:   # no wall on one way, but still another face, as where a fillet made before comes to this edge
            cuts = [i for i in range(len(tris)-1) if net.facet[tris[i]] != net.facet[tris[i+1]]]
        if not cuts: continue
        rest = tris[cuts[0]+1:cuts[-1]+1]
        beyond[end] = rest, rest[:]
        mine, todo = {net.facet[tris[0]], net.facet[tris[-1]]}, list(rest)
        seen = set(rest)
        while todo:
            t = todo.pop()
            label[t] = 2
            for x in range(3*t, 3*t+3):
                u = int(net.twin[x])//3
                if not net.wall[x] and u not in seen and net.facet[u] not in mine:
                    seen.add(u)
                    todo.append(u)
                    beyond[end][1].append(u)
    # at a node with more edges, what is not beside this one stops the ball
    others = []
    for end in () if closed else (0, 1):
        h = int(net.twin[path[-1]]) if end else path[0]
        around = graph.around(int(net.start[h]))
        i = [x for x, _ in around].index(h)
        others += [t for j, (_, tris) in enumerate(around) if j not in (i, (i-1) % len(around)) for t in tris]
    mid = net.P[net.T].mean(1)
    heap = [(0., i, t) for i, ts in ((0, left), (1, right), (3, others)) for t in ts]
    # and what comes after an end belongs to neither side
    for t in label:
        for x in range(3*t, 3*t+3):
            if not net.chosen[x] and int(net.twin[x])//3 not in label: heap.append((0., 2, int(net.twin[x])//3))
    heapq.heapify(heap)
    while heap:
        far, i, t = heapq.heappop(heap)
        if t in label: continue
        label[t] = i
        for x in range(3*t, 3*t+3):
            u = int(net.twin[x])//3
            if not net.chosen[x] and u not in label and (whole or not net.wall[x]):
                heapq.heappush(heap, (far + (np.linalg.norm(mid[t]-mid[u]) if net.facet[t] != net.facet[u] else 0), i, u))
    left, right, _, others = (sorted(t for t, i in label.items() if i == z) for z in range(4))
    return (left, right), others, beyond


class Walk:
    def __init__(self, part, net, r, fn, sizes, kind, miter):
        self.part, self.net, self.r, self.sizes, self.kind, self.limit = part, net, r, sizes, kind, miter
        self.flat = kind == 'chamfer'
        self.turn = 2*np.pi/fn
        self.graph = Graph(net)
        self.verts = list(net.P)
        self.grid, self.known = {}, {}
        self.cell = SAME*r
        for i, p in enumerate(net.P): self.grid.setdefault(tuple(np.floor(p/self.cell).astype(np.int64).tolist()), i)
        self.rims, self.tris = [], []
        self.around = self.trace = None
        self.parts, self.beside = {}, {}
        a, b, c = net.P[net.T].transpose(1, 0, 2)
        self.corner = a, b-a, c-a, np.cross(b-a, c-a)

    def point(self, p):
        """The number of a vertex, which may be there already"""
        key = np.asarray(p, float).tobytes()
        if key not in self.known: self.known[key] = self.place(p)
        return self.known[key]

    def place(self, p):
        x = np.floor(p/self.cell).astype(np.int64)
        for i in (0, -1, 1):
            for j in (0, -1, 1):
                for k in (0, -1, 1):
                    n = self.grid.get((int(x[0]+i), int(x[1]+j), int(x[2]+k)))
                    if n is not None and np.linalg.norm(self.verts[n]-p) < self.cell: return n
        self.verts.append(np.array(p))
        self.grid[tuple(x.tolist())] = len(self.verts)-1
        return len(self.verts)-1

    # halfpipes

    def halfpipe(self, path, closed):
        """
        The pipe along a run. A ball inside the part only needs room for its contacts on the two faces beside the edge. What
        is behind them does not matter: it may be thicker than a plate, or come through to a hole
        """
        first = bool(self.flat or not self.net.convex[path[0]])
        try: return self.pipe(path, closed, first)
        except FilletError as e:
            try: return self.pipe(path, closed, not first)
            except FilletError:
                e.run = path, closed
                raise e

    def largest(self, path, closed):
        """The largest ball that rolls along a run"""
        r, low, high = self.r, 0, self.r
        for _ in range(14):
            self.r = (low+high)/2
            try: self.halfpipe(path, closed)
            except (FilletError, Pinch): high = self.r
            else: low = self.r
        self.r = r
        return low

    def pipe(self, path, closed, whole):
        from . import flats
        from .joins import turned_back
        net, r = self.net, self.r
        (left, right), others, beyond = sides_of(net, self.graph, path, closed, whole)
        self.beside[path[0]] = left, right
        sign = -1 if net.convex[path[0]] else 1
        if self.flat:
            sizes = [self.sizes[path], self.sizes[net.twin[path]]]
            sides = Side(net, left), Side(net, right)
            return sign, self.onto(flats.whole(self, path, closed, sides, sizes), sides), beyond
        sides = Side(net, left), Side(net, right)
        roll = Roll(r, sign, sides, Side(net, others) if others else None, self.turn*r)
        order = sorted(path, key=lambda h: -np.linalg.norm(net.P[net.end[h]] - net.P[net.start[h]]))
        for h in order[:40]:
            found = self.start(roll, h)
            if found: break
        else: raise FilletError(f'r={r:g} does not fit anywhere along the edge at {_at((net.P[net.start[h]] + net.P[net.end[h]])/2)}')
        p, s = (net.P[net.start[h]] + net.P[net.end[h]])/2, roll.station(*found, net.way(h))
        if closed:
            out, why = roll.go(s, lambda c: -1, s)
            if why == 'pinch': raise Pinch(self.vertex(path, out[-1].a))
            if why != 'closed': raise FilletError(f'the ball does not come round the edge at {_at(p)}')
            out = [x for x in self.onto(out, sides) if not getattr(x, 'skip', False)]
            lost = self.slips(path, out, whole)
            if lost is not None: raise FilletError(f'the wall at {_at(lost)} is too thin for a ball of {r:g}, which goes on along another edge')
            return sign, out, beyond
        ends = []
        for end, first in (0, s.back()), (1, s):
            h = path[-1] if end else int(net.twin[path[0]])
            v, d = net.P[net.end[h]], net.way(h)
            if not end: roll.sides = roll.sides[::-1]; roll.at = None
            pinched = int(net.end[h]) in self.graph.pinched
            node = self.graph.out[int(net.end[h])]
            why = None
            if len(node) > 2 and not pinched and len(set(net.convex[node].tolist())) == 1:
                # in a sharp corner the ball comes to the next face only after it has passed the corner
                try: out, why = roll.go(first, lambda c: (c-v) @ d - 30*r)
                except FilletError: pass
            if why not in ('other', 'pinch'): out, why = roll.go(first, lambda c: (c-v) @ d if np.linalg.norm(c-v) < 6*r and not pinched else -1)
            if why == 'pinch':
                z = out[-1]
                x = self.vertex(path, z.a)
                if x != int(net.end[h]): raise Pinch(x)
                last = Station(z.c, v, v, z.fa, z.fb, z.t)
                last.row = np.array([v, v]), np.array([0, 1e-9])
                out.append(last)
            if not end: roll.sides = roll.sides[::-1]; roll.at = None
            ends.append(self.onto([x for x in out if not getattr(x, 'skip', False)], sides if end else sides[::-1]))
        return sign, [turned_back(x) for x in ends[0][:0:-1]] + ends[1], beyond

    def start(self, roll, h):
        """The ball at rest beside the middle of an edge, as its centre and contacts, or None if it does not fit there"""
        net = self.net
        p, na, nb = (net.P[net.start[h]] + net.P[net.end[h]])/2, net.n[h//3], net.n[int(net.twin[h])//3]
        roll.at = None
        try: found = roll.rest(p + roll.sign*self.r*(na+nb)/max(1 + na @ nb, 1e-9), net.way(h))
        except FilletError: return None
        return found if found and not roll.blocked(found[0]) else None

    def slips(self, path, stations, whole):
        """
        Where a wall is thinner than the ball, it can slip over to the edge on the other side, and come home along that one.
        Then it leaves out some of its own edges, and is where it would be for edges of another run. Gives a place on an edge
        that it left out
        """
        net = self.net
        if len(self.graph.runs) < 2: return None
        at = [x for s in stations for x in ([s, s.turn] if s.turn is not None else [s])]
        c, t = np.array([s.c for s in at]), np.array([s.t for s in at])
        out = np.array([s.a + s.b for s in at]) - 2*c       # from the ball to its edge
        for h in path:
            e = (net.P[net.start[h]] + net.P[net.end[h]])/2
            w = e - c
            ahead = _dot(w, t) > 0
            by = np.flatnonzero((ahead != np.roll(ahead, -1)) & (_dot(w, out) > 0))
            if not any(self.clear(c[i], e) for i in by[np.argsort(_dot(w[by], w[by]))[:5]]): break
        else: return None
        d = np.roll(c, -1, 0) - c
        for other, closed in self.graph.runs:
            if other is path or net.convex[other[0]] != net.convex[path[0]]: continue
            sides, others, _ = sides_of(net, self.graph, other, closed, whole)
            roll = Roll(self.r, -1 if net.convex[path[0]] else 1, [Side(net, x) for x in sides], Side(net, others) if others else None, self.turn*self.r)
            for h in other:
                found = self.start(roll, h)
                if not found: continue
                w = found[0] - c
                w = w - np.clip(_dot(w, d)/np.maximum(_dot(d, d), 1e-300), 0, 1)[:, None]*d
                if _dot(w, w).min() < (.01*self.r)**2: return e
        return None

    def clear(self, p, q):
        """Whether no triangle is between two points, the second of which is on the surface"""
        a, u, v, n = self.corner
        d, w = q-p, p-a
        down = n @ d
        with np.errstate(all='ignore'):
            x = -_dot(w, n)/down
            m = np.cross(w, d)
            y, z = -_dot(m, v)/down, _dot(m, u)/down
            return not ((x > 1e-6) & (x < .999) & (y > 0) & (z > 0) & (y + z < 1)).any()

    def vertex(self, path, p):
        """The corner along the edges that is next to a point"""
        v = [int(self.net.start[h]) for h in path] + [int(self.net.end[path[-1]])]
        return min(v, key=lambda x: np.linalg.norm(self.net.P[x] - p))

    def creases(self, f):
        """The half edges round a facet that lead to another"""
        net = self.net
        if self.around is None:
            self.around = {}
            h = np.arange(len(net.twin))
            for x in np.flatnonzero(net.facet[h//3] != net.facet[net.twin//3]).tolist():
                self.around.setdefault(int(net.facet[x//3]), []).append(x)
        return self.around[f]

    def onto(self, stations, sides):
        """Puts each contact that is next to a crease or a corner right on it"""
        for s in stations:
            for z in (s, s.turn) if s.turn else (s,):
                for name, side in zip('ab', sides):
                    q = getattr(z, name)
                    here = side.round(q, self.r)
                    on = sorted(set(here.facet[here.nearest(q)[0] < 3*ON*self.r].tolist()))
                    if len(on) < 2: continue
                    # the corner that these facets have in common, or else the nearest point of their crease
                    h = np.concatenate([self.creases(f) for f in on])
                    x, y = self.net.P[self.net.start[h]], self.net.P[self.net.end[h]]
                    t = np.clip(((q-x)*(y-x)).sum(1)/((y-x)**2).sum(1), 0, 1)
                    to = np.vstack((x, x + t[:, None]*(y-x)) if len(on) > 2 else (x + t[:, None]*(y-x),))
                    far = np.linalg.norm(to - q, axis=1)
                    if len(on) > 2 and far[:len(x)].min() < 9*ON*self.r: far[len(x):] = np.inf
                    limit = 9*ON*self.r
                    if far.min() >= limit and len(on) == 2:
                        # In a sharp wedge the other facet is near long before the crease that they share is
                        far[~np.isin(self.net.facet[self.net.twin[h]//3], on)] = np.inf
                        limit = .01*self.r
                    if far.min() < limit:
                        setattr(z, name, to[far.argmin()])
                        setattr(z, 'f'+name, frozenset(on))
        return stations

    def arc(self, s, angles=None):
        """Points along the ball from one contact to the other, and the angle of each"""
        if self.flat: return np.array([s.a, s.b]), np.array([0., 1.]), 1.
        x = (s.a - s.c)/self.r
        y = (s.b - s.c)/self.r
        y = y - (x @ y)*x
        w = float(np.arctan2(np.linalg.norm(y), x @ (s.b - s.c)/self.r))
        y = _unit(y)
        if angles is None: angles = np.linspace(0, w, max(2, int(np.ceil(w/self.turn - 1e-3))) + 1)
        return s.c + self.r*(np.cos(angles)[:, None]*x + np.sin(angles)[:, None]*y), np.asarray(angles), w

    def steady(self, stations, closed):
        """
        While the ball pivots on a crease its contact can come back over where it was. The rim only goes forward there. Gives
        the contact of each station on each side
        """
        n, out = len(stations), []
        for name in 'ab':
            p = [getattr(s, name) for s in stations]
            on = [getattr(s, 'f'+name) for s in stations]
            plain = [s.turn is None for s in stations]
            first = next((i for i in range(n) if len(on[i]) < 2 or not plain[i]), 0) if closed else 0
            i = first
            while i < first + n:
                j = i
                both = on[i % n]
                while j+1 < first + n and (closed or j+1 < n) and len(both & on[(j+1) % n]) > 1 and plain[j % n] and plain[(j+1) % n]:
                    j += 1
                    both = both & on[j % n]
                if j > i + 1 or j == i+1:
                    a, d, t = p[i % n], p[j % n] - p[i % n], 0.
                    # far out and back again is the way that it really takes
                    far = [(p[k % n] - a) @ _unit(d) for k in range(i, j+1)] if d @ d > 0 else [np.linalg.norm(p[k % n] - a) for k in range(i, j+1)]
                    wide = max(max(far) - np.linalg.norm(d), -min(far)) > .25*self.r
                    for k in range(i, j+1 if not wide else i):
                        t = np.clip((p[k % n] - a) @ d/max(d @ d, 1e-300), t, 1.) if d @ d > (1e-6*self.r)**2 else 0.
                        p[k % n] = a + t*d
                i = max(j, i+1)
            out.append(p)
        return out

    def rows(self, stations, closed):
        """
        Lines of points across the pipe, as (points, angles), None where the next one does not go on from there. And its
        rims, as (point, facets that the line to it is on)
        """
        if closed:      # start in the middle of the longest straight piece, where nothing folds
            n = len(stations)
            gap = [np.linalg.norm(stations[i].c - stations[i-1].c) for i in range(n)]
            i = int(np.argmax(gap))
            s, e = stations[i-1].turn or stations[i-1], stations[i]
            mid = Station(*((getattr(s, k) + getattr(e, k))/2 for k in 'cab'), s.fa & e.fa, s.fb & e.fb, s.t)
            stations = [mid] + stations[i:] + stations[:i]
        out, rims, last, planes, passed = [], ([], []), None, [], None
        todo = stations if not closed else stations + [stations[0]]
        steady = self.steady(stations, closed)
        for i, s in enumerate(todo):
            for side, name in enumerate('ab'):
                z = None if last is None else getattr(last, 'f'+name) & getattr(s, 'f'+name)
                if side == passed: z = frozenset()
                rims[side].append((steady[side][i % len(stations)], z))
            passed = None
            if s.turn is None or i == len(todo)-1 and closed and False:
                q, w = s.row if hasattr(s, 'row') else self.arc(s)[:2]
                if not hasattr(s, 'row'): q[0], q[-1] = steady[0][i % len(stations)], steady[1][i % len(stations)]
                out.append((q, w))
                planes.append((s.c, not hasattr(s, 'row')))
                last = s
                continue
            n = s.turn
            last = n
            flip = np.linalg.norm(s.a - n.a) > 1e-5*self.r      # then the contact on the right goes on
            if flip and np.linalg.norm(s.b - n.b) > 1e-5*self.r: raise FilletError(f'the ball is stopped on both sides near {_at(s.c)}')
            x, y = (Station(s.c, s.b, s.a, s.fb, s.fa, s.t), Station(n.c, n.b, n.a, n.fb, n.fa, n.t)) if flip else (s, n)
            m = _unit(s.t + n.t)
            if s.t @ m < 1e-3: raise FilletError(f'the ball of r={self.r:g} turns back near {_at(s.c)}')
            (qx, wx, wwx), (qy, wy, wwy) = self.arc(x), self.arc(y)
            grid = wx if wwx <= wwy else wy
            ends = []
            for z, t, w, top in (x, s.t, wx, wwx), (y, -n.t, wy, wwy):
                if top > grid[-1] + 1e-6:
                    more = np.linspace(grid[-1], top, max(1, int(np.ceil((top-grid[-1])/self.turn - 1e-3))) + 1)[1:]
                    w = np.r_[grid, more]
                else: w = grid if z is x and wwx <= wwy or z is y and wwy < wwx else w
                arc = lambda u, z=z: self.arc(z, np.array([u]))[0][0]
                ends.append(run_out(arc, w.tolist(), grid[-1], t, n.side, s.c, m, z, self.net, self.r))
            kept, moved = (1, 0) if flip else (0, 1)
            for end in ends: end[0][0] = x.a
            jump = np.linalg.norm(x.b - y.b)
            for e, (p, u, f) in enumerate(ends):
                # the wider piece goes on to where its face ends. Not over a dent though, far behind both contacts
                z = (x, y)[e]
                past = [k for k in range(len(p)) if u[k] > grid[-1] + 1e-7]
                if past and max(np.linalg.norm(p[k] - z.b) for k in past) > 3*jump:
                    k = past[0]
                    ends[e] = np.vstack((p[:k], [z.b])), [*u[:k], u[-1]], [*f[:k], z.fb]
            old = rims[moved].pop()[1]
            rims[kept][-1] = (ends[0][0][0], rims[kept][-1][1])
            (p, u, f), (q, v, g) = ends
            if old and not old & f[-1]: old = frozenset()       # it ends over another facet
            passed = moved if not g[-1] & (n.fa if flip else n.fb) else None
            i, j = (max(k for k, e in enumerate(e) if -1 in e) for e in (f, g))      # where the miter ends
            over = False
            if i < len(p)-1 or j < len(q)-1:
                # past where the narrower piece ends the other one goes on, and may come to a facet far behind the miter
                here = n.side.round(p[i], self.r)
                d, near = here.nearest(p[i])
                over = i < len(p)-1 and j < len(q)-1 and d.min() > 1e-3*self.r
                if not over and d.min() < 1e-2*self.r:
                    if d.min() > 1e-9*self.r:
                        same = [k for k in range(i+1) if np.linalg.norm(p[k] - p[i]) < 1e-4*self.r]
                        for k in same: p[k] = near[d.argmin()]
                    f[i] = f[i] | frozenset(here.facet[here.nearest(p[i])[0] < 1e-6*self.r].tolist())
            q, v = np.vstack((p[:i+1], q[j+1:])), [*u[:i+1], *v[j+1:]]
            g, j = [*f[:i+1], *g[j+1:]], i
            rims[moved].append((p[-1], old))
            line = [(p[k], f[k] & f[k+1]) for k in range(len(p)-2, i-1, -1)] + [(q[k], g[k] & g[k-1]) for k in range(j+1, len(q))]
            if over:    # the miter ends over a facet: the rim passes by it
                a, b, c = (self.point(x) for x in (p[i+1], p[i], q[j+1]))
                self.tri(a, *((b, c) if moved == 0 else (c, b)))
                k = len(p)-2 - i
                line[k:k+2] = [(q[j+1], f[i+1] & g[j+1])]
            rims[moved].extend((x, on - {-1}) for x, on in line)
            first, second = (p, np.array(u)), (q, np.array(v))
            if flip: first, second = ((p[::-1], k[-1]-k[::-1]) for p, k in (first, second))
            out.append(first)
            planes.append((s.c, False))
            if i < len(p)-1 or j < len(q)-1:
                out += [None, second]
                planes += [None, (s.c, False)]
        if not self.flat:
            self.ridged = []
            self.miter(out, planes)
            for lo, hi, inner, u, v in self.ridged[::-1]:
                same = np.linspace(0, 1, len(u))
                out[lo:hi+1] = [(inner[0], u), None, *((q, same) for q in inner), None, (inner[-1], v)]
        return out, rims

    def miter(self, rows, planes):
        """
        Each row is the miter of the piece of pipe before it and the one after it. On the inside of a bend a piece may have
        no width left at some angle. Then the pieces on both sides of it meet there instead, and so on until all that are
        left go forward. Rows that are passed over go to where those two meet
        """
        r = self.r
        starts = [-1] + [i for i, x in enumerate(planes) if x is None] + [len(rows)]
        for lo, hi in zip(starts, starts[1:]):
            part = list(range(lo+1, hi))
            if len(part) < 3: continue
            C = np.array([planes[i][0] for i in part])
            D = np.diff(C, axis=0)
            far = np.linalg.norm(D, axis=1)
            D = D/np.maximum(far, 1e-300)[:, None]
            n = max(len(rows[i][0]) for i in part)
            P = []
            for i in part:
                (q, w), (c, plain) = rows[i], planes[i]
                if len(q) < n:
                    u = np.linspace(0, w[-1], n)
                    x = np.array([np.interp(u, w, q[:, k]) for k in range(3)]).T
                    if plain: x[1:-1] = c + r*(x[1:-1]-c)/np.linalg.norm(x[1:-1]-c, axis=1)[:, None]
                    q = x
                P.append(q)
            P = np.array(P)
            wide = ((P[1:] - P[:-1])*D[:, None]).sum(2)
            wide[far < 1e-9*r] = 0
            bent = np.flatnonzero((wide[:, 1:-1] < 0).any(0)) + 1
            if not len(bent): continue
            def meet(i, j, x):
                """The point next to x that is on both pieces"""
                for _ in range(20):
                    f, g = [], []
                    for k in (i, j):
                        y = x - C[k]
                        y = y - (y @ D[k])*D[k]
                        h = np.linalg.norm(y)
                        f.append(h - r)
                        g.append(y/max(h, 1e-300))
                    if max(map(abs, f)) < 1e-10*r: break
                    x = x - np.linalg.lstsq(np.array(g), np.array(f), rcond=1e-6)[0]
                return x
            # the plane of each row
            N = np.cross(P[:, 0] - C, P[:, -1] - C)
            N = N*np.sign((N*np.vstack((D[:1], D[1:] + D[:-1], D[-1:]))).sum(1))[:, None]
            ridges = {}     # per column, (the first and the last row that are passed over, where the two pieces meet instead)
            for k in bent.tolist():
                # (piece, where it starts, the first row of that place)
                left = [(0, P[0, k], 0)]
                last = len(part)-1
                for j in range(1, last):
                    if wide[j, k] <= 0: continue
                    while True:
                        i, a, _ = left[-1]
                        x = P[j, k] if i == j-1 else meet(i, j, (P[i+1, k] + P[j, k])/2)
                        if (x-a) @ D[i] > 0 or len(left) == 1: break
                        left.pop()
                    left.append((j, x, i+1))
                ridges[k] = []
                for i, x, first in left[1:]:
                    if i <= first: continue
                    # the pieces that it is really between: those that it lies on, from row to row
                    a, b = first-1, i
                    for _ in range(40):
                        if a > 0 and (x - C[a]) @ N[a] < 0: a -= 1
                        elif a < last-1 and a+1 < b and (x - C[a+1]) @ N[a+1] > 0: a += 1
                        elif b < last-1 and (x - C[b+1]) @ N[b+1] > 0: b += 1
                        elif b > a+1 and (x - C[b]) @ N[b] < 0: b -= 1
                        else: break
                        x = meet(a, b, x)
                    if b > a+1: ridges[k].append((a+1, b, x))
            self.trim(rows, part, C, ridges, n)

    def trim(self, rows, part, C, ridges, n):
        """
        Lays the columns of points so that they come to the ridge where two pieces of pipe meet and go on from there. On
        both sides of it a column keeps the angle that it has at the ridge, so that none crosses it
        """
        r = self.r
        groups = []
        for f, l in sorted((f, l) for x in ridges.values() for f, l, _ in x):
            if groups and f <= groups[-1][1] + 1: groups[-1][1] = max(groups[-1][1], l)
            else: groups.append([f, l])
        whole = [(q.copy(), np.asarray(w, float)) for q, w in (rows[i] for i in part)]
        def angle(i, x):
            """How far round a row a point is, from 0 to 1"""
            q, w = whole[i]
            a, b = q[1] - C[i], q[-2] - C[i]
            m = _unit(np.cross(a, b)) if len(q) > 3 else _unit(np.cross(q[0] - C[i], q[-1] - C[i]))
            y = np.cross(m, a)
            turn = np.arctan2((x - C[i]) @ y/np.linalg.norm(y), (x - C[i]) @ a/np.linalg.norm(a))
            return np.clip((w[1] + turn)/w[-1], 0, 1)
        def point(i, u):
            q, w = whole[i]
            x = np.array([np.interp(u*w[-1], w, q[:, k]) for k in range(3)])
            far = [np.interp(u*w[-1], w, np.linalg.norm(q - C[i], axis=1))]
            return C[i] + _unit(x - C[i])*far[0]
        def carried(x, rows):
            """Along the pipe from a point on a ridge: how far round each row that line is"""
            out = {}
            for i in rows:
                out[i] = angle(i, x)
                x = point(i, out[i])
            return out
        for lo, hi in groups:
            at, on = np.tile(np.linspace(0, 1, n), (hi-lo+1, 1)), {}
            before, after = at[0].copy(), at[-1].copy()
            for k in range(1, n-1):
                here = [z for z in ridges.get(k, ()) if lo <= z[0] <= hi]
                if not here: continue
                there = [carried(x, range(l+1, hi+1)) for _, l, x in here], [carried(x, range(f-1, lo-1, -1)) for f, _, x in here]
                for i in range(lo, hi+1):
                    z = next((z for z in here if z[0] <= i <= z[1]), None)
                    if z:
                        on[i, k] = z[2]
                        at[i-lo, k] = angle(z[0] if i == lo else z[1], z[2])
                        if i == lo: before[k] = angle(z[0], z[2])
                        if i == hi: after[k] = angle(z[1], z[2])
                        continue
                    a = next((m for m in range(len(here)-1, -1, -1) if here[m][1] < i), None)
                    b = next((m for m in range(len(here)) if here[m][0] > i), None)
                    if a is None: at[i-lo, k] = there[1][b][i]
                    elif b is None: at[i-lo, k] = there[0][a][i]
                    else:
                        x = (i - here[a][1])/(here[b][0] - here[a][1])
                        at[i-lo, k] = there[0][a][i]*(1-x) + there[1][b][i]*x
                    if i == lo: before[k] = at[0, k]
                    if i == hi: after[k] = at[-1, k]
            at = np.maximum.accumulate(at, 1)
            inner = []
            for i in range(lo, hi+1):
                q = whole[i][0]
                inner.append(np.array([q[0], *(on[i, k] if (i, k) in on else point(i, at[i-lo, k]) for k in range(1, n-1)), q[-1]]))
            self.ridged.append((part[lo], part[hi], inner, np.maximum.accumulate(before), np.maximum.accumulate(after)))

    def strip(self, rows):
        """Triangles between each row and the next, going along by angle"""
        for x, y in zip(rows, rows[1:]):
            if x is None or y is None: continue
            (p, u), (q, v) = x, y
            p, q = [self.point(z) for z in p], [self.point(z) for z in q]
            u, v = u/max(u[-1], 1e-300), v/max(v[-1], 1e-300)
            i = j = 0
            while i < len(p)-1 or j < len(q)-1:
                if j == len(q)-1 or i < len(p)-1 and u[i+1] <= v[j+1] + 1e-9:
                    self.tri(p[i], p[i+1], q[j])
                    i += 1
                else:
                    self.tri(p[i], q[j+1], q[j])
                    j += 1

    def tri(self, a, b, c):
        if a != b and b != c and a != c: self.tris.append((a, b, c))

    def rim(self, points, run, left):
        """A line that the remaining faces end at. They are on the left of it, or else on the right"""
        ids, line = [self.point(p) for p, _ in points], []
        for (a, b), (_, on) in zip(zip(ids, ids[1:]), points[1:]):
            if a == b: continue
            on = frozenset(f for f in on or () if self.has(f, a) and self.has(f, b))
            path = [(b, on)] if on else self.over(a, b)
            for (x, _), (y, on) in zip([(a, None)] + path, path):
                line.append((x, y, on))
                if x != a: self.tri(a, *((y, x) if left else (x, y)))
        for x, y, on in line if self.flat else self.uncrossed(line, left):
            self.rims.append((x, y, on, run) if left else (y, x, on, run))

    def uncrossed(self, line, left):
        """On a rough face a contact can go back a little and come to the other side of its own path. Cuts off such loops"""
        V, out = self.verts, []
        for x, y, on in line:
            out.append((x, y, on))
            k, cut = len(out)-1, None
            for i in range(k-2, max(k-80, -1), -1):
                a, b, f = out[i]
                if np.linalg.norm(V[a] - V[y]) > .4*self.r: break
                f = f & on
                if not f or {a, b} & {x, y} - ({a} & {y}): continue
                n = self.net.normal[min(f)]
                u, v, w = V[b] - V[a], V[y] - V[x], V[x] - V[a]
                area = np.cross(u, v) @ n
                if abs(area) < 1e-12*self.r**2: continue
                p, q = np.cross(w, v) @ n/area, np.cross(w, u) @ n/area
                e, g = (SAME*self.r/max(np.linalg.norm(z), 1e-300) for z in (u, v))
                if -e <= p <= 1+e and -g <= q <= 1+g: cut = i, V[a] + min(max(p, 0), 1)*u
            if cut:
                i, p = cut
                p = self.point(p)
                for a, b, _ in out[i:]: self.tri(p, *((a, b) if left else (b, a)))
                out[i:] = [(a, b, f) for a, b, f in ((out[i][0], p, out[i][2]), (p, y, on)) if a != b]
        return out

    def has(self, f, a):
        """Whether a vertex is on a facet"""
        if f not in self.parts: self.parts[f] = Side(self.net, np.flatnonzero(self.net.facet == f))
        return self.parts[f].nearest(self.verts[a])[0].min() < 2*SAME*self.r

    def lies(self, points, facets):
        """Whether a line can be a rim: on its facets, or with a way over others"""
        ids = [self.point(p) for p in points]
        try: return all(a == b or any(self.has(f, a) and self.has(f, b) for f in on) or self.over(a, b) for a, b, on in zip(ids, ids[1:], facets))
        except FilletError: return False

    def over(self, a, b):
        """The way over the facets between two places next to each other on a rim, where the pipe passes over some of them"""
        p, q = self.verts[a], self.verts[b]
        if self.trace is None:
            from .flats import Trace
            self.trace = Trace(self.net, self.r), Side(self.net, np.arange(len(self.net.T)))
        trace, side = self.trace
        side = side.round(p, self.r + 2*np.linalg.norm(q - p))
        here, there = (side.rows[side.nearest(x)[0] < 2*SAME*self.r].tolist() for x in (p, q))
        up = sum(self.net.n[k] for k in here + there)
        m = np.cross(up, q-p)
        found = here and there and np.linalg.norm(m) > 1e-9*self.r and trace.shortest(here, p, q, _unit(m).tolist())
        if not found: raise FilletError(f'lost the face near {_at(q)}')
        points = [(a, frozenset(np.unique(self.net.facet[here]).tolist()))] + [(self.point(x), on) for x, on in found[:-1]] + [(b, found[-1][1])]
        return [(y, f & g) for (x, f), (y, g) in zip(points, points[1:]) if x != y]

    # the whole

    def run(self):
        net, graph = self.net, self.graph
        whole = graph.runs[0] if graph.runs else None
        for _ in range(len(graph.out)):
            try: return self.build()
            except Pinch as e:
                graph.pinched.add(e.args[0])
                graph.nodes.add(e.args[0])
                graph.split()
        graph.pinched = set()
        e = FilletError(f'r={self.r:g} does not fit along {self.named(0)}')
        e.run = whole
        raise e

    def build(self):
        from .joins import Pipe, join
        net, graph = self.net, self.graph
        pipes, at = [], {}
        for n, (path, closed) in enumerate(graph.runs):
            sign, stations, beyond = self.halfpipe(path, closed)
            pipes.append(Pipe(sign, stations))
            if closed: continue
            at[path[0]] = n, 1, beyond.get(0)
            at[int(net.twin[path[-1]])] = n, 2, beyond.get(1)
        from . import flats
        join(self, [(v, [(h, tris, *at[h]) for h, tris in graph.around(v)]) for v in sorted(graph.nodes - graph.pinched)], pipes)
        for n, pipe in enumerate(pipes):
            whole, closed = pipe.stations, n < len(graph.runs) and graph.runs[n][1]
            if not whole: continue
            if self.flat: flats.slim(whole, self.r)
            rows, rims = self.rows(whole, closed)
            self.strip(rows)
            self.rim(rims[0], n, True)
            self.rim(rims[1], n, False)
        return self.sew()

    def named(self, run):
        if run >= len(self.graph.runs): return 'a corner'
        h = self.graph.runs[run][0][0]
        s = self.net.s
        return ' & '.join('faces.' + '.'.join(s.paths[s.surface[t]]) for t in (h//3, int(self.net.twin[h])//3))

    def sew(self):
        """
        Cuts the old facets along the rims, and puts the new triangles between them. Around each corner of a facet as
        many lines of its new border come in as go out. So going from the chosen edges, which are gone, each rim that
        meets an old border says where it lives on, and no choice is left to make
        """
        net, r = self.net, self.r
        V = np.array(self.verts)
        ends = np.array(sorted({x for a, b, *_ in self.rims for x in (a, b)}))
        def split(a, b):
            """The line from a to b by way of the rim points on it"""
            d, q = V[b]-V[a], V[ends]-V[a]
            t = q @ d/(d @ d)
            on = (t > 0) & (t < 1) & (np.linalg.norm(q - t[:, None]*d, axis=1) < 2*SAME*r) & (ends != a) & (ends != b)
            return [a, *ends[on][np.argsort(t[on])].tolist(), b]
        parts = {}      # the rims that are split, both ways round
        rims = {}       # per facet, how often each line is in its border that way round less the other way
        for a, b, on, run in self.rims:
            d = rims.setdefault(next(iter(on)), {})
            points = split(a, b) if len(on) > 1 else [a, b]
            if len(points) > 2: parts[a, b], parts[b, a] = points, points[::-1]
            for a, b in zip(points, points[1:]):
                way = (a, b) if a < b else (b, a)
                d[way] = d.get(way, 0) + (1 if a < b else -1)
        touched = set().union(*(on for _, _, on, _ in self.rims))
        self.crossings(V)
        # the old borders, cut where a rim comes to them
        own = np.arange(len(net.twin))
        half = np.flatnonzero((net.facet[own//3] != net.facet[net.twin//3]) & (own < net.twin))
        pieces, at = [], {}     # (a, b, facet on the left, facet on the right), and those at each corner of a facet
        alive, todo, changed = [], [], set(rims)
        for h in half.tolist():
            a, b = int(net.start[h]), int(net.end[h])
            f, g = int(net.facet[h//3]), int(net.facet[net.twin[h]//3])
            points = [a, b]
            if net.chosen[h]: changed |= {f, g}
            if f in touched or g in touched:
                points = split(a, b)
                if len(points) > 2: changed |= {f, g}
            for u, v in zip(points, points[1:]):
                i = len(pieces)
                pieces.append((u, v, f, g))
                alive.append(0 if net.chosen[h] else None)
                if net.chosen[h]: todo.append(i)
                for x in ((f, u), (f, v), (g, u), (g, v)): at.setdefault(x, []).append(i)
        into = {}       # at each corner of a facet, the rims that come in less those that go out
        for f, lines in rims.items():
            for (a, b), k in lines.items():
                into[f, b] = into.get((f, b), 0) + k
                into[f, a] = into.get((f, a), 0) - k
        for (f, v), k in into.items():
            if k and (f, v) not in at: raise FilletError(f'the rim is open near {_at(V[v])}')
        def settle(todo):
            """Goes on from the pieces that are known. Gives those that it reached"""
            reached = []
            while todo:
                i = todo.pop()
                reached.append(i)
                u, v, f, g = pieces[i]
                for x in ((f, u), (f, v), (g, u), (g, v)):
                    rest = [j for j in at[x] if alive[j] is None]
                    if len(rest) > 1: continue
                    # a piece has the facet on its left: it comes in at its end
                    way = lambda j: (1 if pieces[j][1] == x[1] else -1)*(1 if pieces[j][2] == x[0] else -1)
                    total = into.get(x, 0) + sum(way(j)*alive[j] for j in at[x] if alive[j] is not None)
                    if rest:
                        alive[rest[0]] = -total*way(rest[0])
                        todo.append(rest[0])
                    elif total: raise FilletError(f'the rims do not fit together near {_at(V[x[1]])}')
            return reached
        settle(todo)
        # What no chosen edge leads to is a border of its own, like the outside of a plate around a rim
        for i in range(len(pieces)):
            if alive[i] is not None: continue
            alive[i] = 1
            reached = settle([i])
            if max(alive[j] for j in reached) > 1:
                for j in reached: alive[j] -= 1
        if any(x not in (0, 1) for x in alive):
            i = next(i for i, x in enumerate(alive) if x not in (0, 1))
            raise FilletError(f'the {self.kind} of {r:g} needs more room near {_at(V[pieces[i][0]])}. Take a smaller one')
        lines = {f: dict(d) for f, d in rims.items()}
        for (u, v, f, g), x in zip(pieces, alive):
            if not x:
                changed |= {f, g}
                continue
            for z, a, b in (f, u, v), (g, v, u):
                d = lines.setdefault(z, {})
                way = (a, b) if a < b else (b, a)
                d[way] = d.get(way, 0) + (1 if a < b else -1)
        tris, parent = [], []
        for f, d in lines.items():
            rows = np.flatnonzero(net.facet == f)
            if f not in changed:
                tris.extend(net.T[rows].tolist())
                parent.extend(rows.tolist())
                continue
            out = {}
            for (a, b), k in d.items():
                if abs(k) > 1: raise FilletError(f'the {self.kind} of {r:g} needs more room near {_at(V[a])}. Take a smaller one')
                if k: out.setdefault(a if k > 0 else b, []).append(b if k > 0 else a)
            if not out: continue
            n = net.normal[f]
            x = _unit(np.cross(n, np.eye(3)[abs(n).argmin()]))
            axes = np.array([x, np.cross(n, x)]).T
            loops = []
            while out:
                loop = [next(iter(out))]
                while True:
                    v, to = loop[-1], out.get(loop[-1])
                    if to is None: raise FilletError(f'the rim does not close near {_at(V[v])}')
                    w = to[0]
                    if len(to) > 1 and len(loop) > 1:       # loops that touch: keep to the left, where the face is
                        c = (V[v] - V[loop[-2]]) @ axes
                        e = (V[to] - V[v]) @ axes
                        w = to[int(np.arctan2(c[0]*e[:, 1] - c[1]*e[:, 0], e @ c).argmax())]
                    to.remove(w)
                    if not to: del out[v]
                    if w == loop[0]: break
                    loop.append(w)
                loops.append(loop)
            flat = [V[l] @ axes for l in loops]
            tri = []
            def size(p): return (p[:, 0]*np.roll(p[:, 1], -1) - p[:, 1]*np.roll(p[:, 0], -1)).sum()/2
            thin = [abs(size(p)) < 1e-6*r*np.ptp(p, axis=0).max() for p in flat]
            for l, x in zip(loops, thin):       # a sliver, where a rim runs beside a border
                if x: tri += [(l[0], b, c) for b, c in zip(l[1:], l[2:])]
            if not all(thin):
                wide = [i for i, x in enumerate(thin) if not x]
                tri += np.concatenate([loops[i] for i in wide])[triangulate([flat[i] for i in wide], 1e-9*r, False)].tolist()
            tri = np.array(tri)
            a, b, c = V[tri].transpose(1, 0, 2)
            area = np.cross(b-a, c-a) @ n/2
            real = sum(map(size, flat))
            if np.any(area < -1e-5*r*r) or abs(area.sum() - real) > 1e-6*(r*r + abs(real)):
                raise FilletError(f'the {self.kind} of {r:g} needs more room on faces.{".".join(net.s.paths[net.s.surface[rows[0]]])}. Take a smaller one')
            tris.extend(tri.tolist())
            parent.extend([rows[0]]*len(tri))
        todo, fresh = self.tris if parts else [], [] if parts else self.tris
        while todo:
            t = todo.pop()
            i = next((i for i in range(3) if (t[i], t[(i+1) % 3]) in parts), None)
            if i is None: fresh.append(t)
            else:
                line = parts[t[i], t[(i+1) % 3]]
                todo += [(a, b, t[(i+2) % 3]) for a, b in zip(line, line[1:]) if t[(i+2) % 3] not in (a, b)]
        self.tris = fresh
        m, table = _names.stitched(net.s, self.part.names, V, np.array(tris + self.tris), np.array(parent, int), self.kind)
        if m.status() != Error.NoError: raise FilletError(f'the new faces do not close: {m.status().name}, {self.holes(tris + self.tris, V)}')
        # where the ball only just cuts through a wall, along a line, slivers can be left on that line
        whole = m.decompose()
        solid = [x for x in whole if abs(x.volume()) > 1e-6*r**3]
        return _solid(Manifold.compose(solid) if 0 < len(solid) < len(whole) else m, table)

    def holes(self, tris, V):
        t = np.array(tris)
        have = {(int(a), int(b)) for i in range(3) for a, b in zip(t[:, i], t[:, (i+1) % 3])}
        bad = [e for e in have if (e[1], e[0]) not in have]
        return f'{len(bad)} open edges' + ''.join(f' {_at(V[a])}-{_at(V[b])}' for a, b in bad[:4])

    def crossings(self, V):
        """Rims of different runs must not cross"""
        of = {}
        for a, b, on, run in self.rims:
            for f in on: of.setdefault(f, []).append((a, b, run))
        for f, segments in of.items():
            if len({x[2] for x in segments}) < 2: continue
            n = self.net.normal[f]
            x = _unit(np.cross(n, np.eye(3)[abs(n).argmin()]))
            axes = np.array([x, np.cross(n, x)]).T
            a, b = (V[[s[i] for s in segments]] @ axes for i in (0, 1))
            run = np.array([s[2] for s in segments])
            cross = lambda p, q: p[..., 0]*q[..., 1] - p[..., 1]*q[..., 0]
            d = b - a
            den = cross(d[:, None], d[None])
            w = a[None] - a[:, None]
            with np.errstate(all='ignore'):
                t, u = cross(w, d[None])/den, cross(w, d[:, None])/den
            hit = (abs(den) > 1e-14) & (t > 1e-6) & (t < 1-1e-6) & (u > 1e-6) & (u < 1-1e-6) & (run[:, None] != run[None])
            if hit.any():
                i, j = np.argwhere(hit)[0]
                raise FilletError(f'the {self.kind} along {self.named(run[i])} and the one along {self.named(run[j])} '
                    f'run out of room on faces.{".".join(self.net.s.paths[self.net.s.surface[np.flatnonzero(self.net.facet == f)[0]]])} near {_at(V[segments[i][0]])}. '
                    'Do them in separate steps, or take a smaller radius')


def fillet(part, query, r, sharp=40, uneven=None, fn=0, kind='fillet', miter=1):
    """
    `sharp`: which bends end a face. `uneven`: which folds are only an uneven face. `miter`: how many times its size a
    chamfer may reach at a corner. Where it would be more, it turns as a cone
    """
    s = _names.Surfaces(part.manifold, part.names)
    mask, sizes = _names.edge_sizes(query, s, part, r, kind)
    least, r = float(sizes[mask].min()), float(sizes[mask].max())
    if kind == 'fillet' and least < r:
        raise NotImplementedError(f'the manifold engine makes fillets of one radius at a time, not {least:g} and {r:g}. '
            'Use one call for each, or the opencascade engine')
    net = Net(part, s, mask, r, sharp, least/10 if uneven is None else uneven)
    out = {}    # where the edges go on as one
    for h in np.flatnonzero(net.chosen).tolist(): out.setdefault(int(net.start[h]), []).append(h)
    for g, h in [x for x in out.values() if len(x) == 2]:
        if net.convex[g] == net.convex[h] and -net.way(g) @ net.way(h) > np.cos(np.radians(sharp)):
            _names.one_size([(float(sizes[a]), float(sizes[b])) for a, b in ((net.twin[g], g), (h, net.twin[h]))], kind)
    level(net, r)
    waiting = features(net, r, sizes, kind)
    if waiting:
        plain = without(part, net, waiting)
        return fillet(plain, query, r, sharp, uneven, fn, kind, miter) - (plain - part) + (part - plain)
    # A ball that exactly fills the space between flat faces has nowhere to roll, by no more than rounding
    first = None
    for less in (0,) if kind == 'chamfer' else (0, EXACT):
        walk = Walk(part, net, r*(1-less), fn or get_circular_segments(r), sizes, kind, miter)
        try: return walk.run()
        except FilletError as e: first = first or e
    if hasattr(first, 'run') and kind == 'fillet':
        fits = walk.largest(*first.run)
        if fits: raise FilletError(f'{first}. The largest radius that fits there is about {np.floor(fits*1e3)/1e3:g}') from None
    raise first
