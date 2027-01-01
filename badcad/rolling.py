"""Roll round a closed inside seam, cutting the two contact curves into the mesh."""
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
    start = next((s[len(s)//2] for _, _, s in runs
                  if all(abs(side.nearest(s[len(s)//2]['c'], job.r)[0]-job.r) < ROUND*job.r for side in sides)), None)
    check(start is not None)
    path = trace(job, sides, start)
    return path
