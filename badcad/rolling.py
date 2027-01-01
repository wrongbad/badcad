"""Roll round a closed inside seam, cutting the two contact curves into the mesh."""
import itertools
import numpy as np
from manifold3d import triangulate

from . import names
from .fillets import _nearest, _groups, _unit, _solid, ROUND


class _Stop(Exception):
    """Leave this seam to the general fillet code."""


def check(ok):
    if not ok: raise _Stop


class Side:
    def __init__(self, net, rows, eps):
        self.tris = net.P[net.T[rows]]
        self.faces, first = np.unique(net.facet[rows], return_index=True)
        self.n = net.n[rows[first]]
        self.p = self.tris[first, 0]
        self.eps = eps
        # Each plane must support this entire side. In particular, don't
        # roll across a re-entrant corner of a star to reach the next point.
        for n, p in zip(self.n, self.p):
            check(np.max((self.tris-p) @ n) < eps)

    def nearest(self, c, r):
        d, q = _nearest(self.tris, c)
        i = d.argmin()
        return d[i], (c-q[i])/max(d[i], 1e-300), q[i], 0.

    def planes(self, q):
        return ((q-self.p)*self.n).sum(1)

    def support(self, q):
        return tuple(self.faces[abs(self.planes(q)) < self.eps])

    def travel(self, q, t):
        speed = self.n @ t
        ahead = speed > ROUND
        return np.min(-self.planes(q)[ahead]/speed[ahead], initial=np.inf)


def trace(job, sides, start):
    """Follow the intersection of the two offsets, one radius from either side."""
    r, step = job.r, job.step
    eps = ROUND*r

    def at(p, t):
        found = job.rest_on(sides, p, t, p)
        check(found is not None)
        c, (a, _), (b, _) = found
        tangent = np.cross(c-a, c-b)
        check(np.linalg.norm(tangent) > ROUND*r*r)
        support = tuple(s.support(q) for s, q in zip(sides, (a, b)))
        check(all(support))
        return dict(c=c, a=a, b=b, tan=_unit(tangent), support=support)

    first = at(start['c'], start['tan'])
    path = [first]
    for _ in range(10000):
        x = path[-1]
        c, t = x['c'], x['tan']
        distance = step
        if all(len(f) == 1 for f in x['support']):
            # Both contacts translate at exactly the speed of the centre.
            distance = min(side.travel(q, t) for side, q in zip(sides, (x['a'], x['b'])))
            check(np.isfinite(distance) and distance > 0)
        back = first['c'] - c
        if len(path) > 3 and first['tan'] @ t > .99 and 0 < back @ t <= distance + .5*step:
            if np.linalg.norm(back - (back @ t)*t) < .1*step: return path
        y = at(c + distance*t, t)
        # While turning, bracket each change of support. Keep the point on
        # the crease so neither rim cuts diagonally across two faces.
        if x['support'] != y['support']:
            lo, hi = 0., distance
            while hi-lo > eps/8:
                mid = (lo+hi)/2
                z = at(c + mid*t, t)
                if z['support'] == x['support']: lo = mid
                else: hi, y = mid, z
            if hi < 4*eps:
                path[-1] = y
                continue
        path.append(y)
    raise _Stop


def seam(net, job, runs):
    free = np.flatnonzero(~net.chosen)
    groups = _groups(len(net.T), free//3, net.twin[free]//3)
    ids = np.unique(groups)
    check(len(ids) == 2)
    chosen = np.flatnonzero(net.chosen)
    check(np.all(groups[chosen//3] != groups[net.twin[chosen]//3]))
    check(np.all(np.unique(net.start[chosen], return_counts=True)[1] == 2))
    check(len(net.s.edge_paths(net.chosen & (net.start < net.end))) == 1)
    sides = [Side(net, np.flatnonzero(groups == i), ROUND*job.r) for i in ids]
    runs = sorted(runs, key=lambda run: np.linalg.norm(run[2][0]['p']-run[2][-1]['p']), reverse=True)
    for _, _, slices in runs:
        start = slices[len(slices)//2]
        c = start['c']
        if job.rest_on(sides, c, start['tan'], c) is not None: break
    else: raise _Stop
    path = trace(job, sides, start)
    for side, key in enumerate('ab'):
        for x in path:
            sup=list(x['support'])
            sup[side]=tuple(sides[side].faces[abs(sides[side].planes(x[key])) < 3*ROUND*job.r])
            x['support']=tuple(sup)
        # Work along each crease from where contact arrives to where it leaves.
        i = next((i for i,x in enumerate(path) if len(x['support'][side])==1), None)
        check(i is not None)
        seq=path[i:]+path[:i]
        for support, block in itertools.groupby(seq, lambda x:x['support'][side]):
            if len(support)!=2: continue
            block=list(block)
            a,b=block[0][key],block[-1][key]
            d=b-a
            last=0.
            for x in block:
                t=np.clip((x[key]-a)@d/max(d@d,1e-300),last,1.)
                x[key]=a+t*d
                last=t
    return path


def stitch(part, net, job, path):
    """Insert the rims in the old facets and join them with circular arcs."""
    eps = 8*ROUND*job.r
    verts = list(net.P)
    def vertex(p):
        i = len(verts)
        verts.append(p)
        return i

    rows = np.array([[vertex(p) for p in job.arc(s)] for s in path])
    rims, cuts = [], set()
    for side, col in enumerate((0, -1)):
        # Where the ball pivots about a vertex, many slices share one endpoint.
        rail = rows[:, col]
        for i, v in enumerate(rail):
            d = np.linalg.norm(net.P-verts[v], axis=1)
            if d.min() < eps: rail[i] = d.argmin()
            elif i and np.linalg.norm(verts[v]-verts[rail[i-1]]) < eps: rail[i] = rail[i-1]
        for i, v in enumerate(rail):
            u = rail[i-1]
            if u == v: continue
            common = set(path[i-1]['support'][side]) & set(path[i]['support'][side])
            check(common)
            if side == 0: u, v = v, u
            rims.append((u, v, common))
            cuts.update((u, v))

    V = np.array(verts)
    # Split the original edges at rim contacts, once for both incident faces.
    border = {}
    cuts = np.array(sorted(cuts))
    for h in np.flatnonzero((net.facet[np.arange(len(net.twin))//3] != net.facet[net.twin//3]) & ~net.chosen):
        a, b = net.start[h], net.end[h]
        d, q = V[b]-V[a], V[cuts]-V[a]
        length = np.linalg.norm(d)
        check(length > eps)
        t = q @ d / length
        on = (t>eps) & (t<length-eps) & (np.linalg.norm(q-t[:, None]*(d/length), axis=1)<eps)
        points = [a, *cuts[on][np.argsort(t[on])], b]
        for u, v in zip(points, points[1:]): border[u, v] = net.facet[h//3]

    # Each directed rim segment has the surviving face on its left. On a
    # crease the direction also decides which of the two faces survives.
    edges = {}
    for (u, v), f in border.items(): edges[f, u] = v
    todo, rim = [], set()
    for u, v, common in rims:
        f = border.get((u, v)) if len(common)>1 else next(iter(common))
        check(f in common)
        edges[f, u] = v
        rim.add((u, v))
        todo.append((f, u))

    # Follow each remaining polygon, crossing uncut edges to visit its neighbors.
    seen, polygons = set(), {}
    while todo:
        f, start = todo.pop()
        if (f, start) in seen: continue
        u, loop = start, []
        while True:
            check((f, u) in edges and (f, u) not in seen)
            seen.add((f, u))
            loop.append(u)
            v = edges[f, u]
            if (u, v) not in rim:
                check((v, u) in border)
                todo.append((border[v, u], v))
            u = v
            if u == start: break
        check(len(loop)>=3)
        polygons.setdefault(f, []).append(loop)
    tris, parent = [], []
    for f, loops in polygons.items():
        n = net.normal[f]
        x = _unit(np.cross(n, np.eye(3)[abs(n).argmin()]))
        axes = np.array([x, np.cross(n, x)]).T
        t = triangulate([V[loop] @ axes for loop in loops], eps/10, False)
        tri = np.concatenate(loops)[t]
        a, b, c = V[tri].transpose(1, 0, 2)
        check(np.all(np.cross(b-a, c-a) @ n >= -eps**2))
        tris.extend(tri)
        parent.extend([np.flatnonzero(net.facet == f)[0]]*len(t))
    for i, row in enumerate(rows):
        last = rows[i-1]
        for a, b, c, d in zip(last, last[1:], row, row[1:]):
            if a != c: tris.append((a, c, d))
            if b != d: tris.append((a, d, b))
    manifold, table = names.stitched(net.s, part.names, V, np.array(tris), parent, job.kind)
    check(not manifold.is_empty() and manifold.volume() > part.manifold.volume())
    return _solid(manifold, table)


def roll(part, net, job, runs):
    try:
        return stitch(part, net, job, seam(net, job, runs))
    except _Stop:
        return None
