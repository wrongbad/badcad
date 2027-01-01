"""Roll round a closed inside seam, cutting the two contact curves into the mesh."""
import itertools
import numpy as np
from manifold3d import Error, triangulate

from . import names
from .fillets import _nearest, _groups, _unit, _solid, ROUND, FINE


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


def trace(job, sides, start, step):
    """Follow the intersection of the two offsets, one radius from either side."""
    r, eps = job.r, ROUND*job.r

    def at(p, t):
        found = job.rest_on(sides, p, t, p)
        check(found is not None)
        c, (a, _), (b, _) = found
        tangent = np.cross(c-a, c-b)
        check(np.linalg.norm(tangent) > ROUND*r*r)
        support = [s.support(q) for s, q in zip(sides, (a, b))]
        check(all(support))
        return dict(c=c, a=a, b=b, tan=_unit(tangent), support=support)

    first = at(start['c'], start['tan'])
    path = [first]
    # Abort a walk that never returns to its starting section.
    for _ in range(10000):
        x = path[-1]
        c, t = x['c'], x['tan']
        distance = step
        straight = all(len(f) == 1 for f in x['support'])
        if straight:
            # Both contacts translate at exactly the speed of the centre.
            distance = min(side.travel(q, t) for side, q in zip(sides, (x['a'], x['b'])))
            check(np.isfinite(distance) and distance > 0)
        back = first['c'] - c
        if len(path) > 3 and first['tan'] @ t > .99 and 0 < back @ t <= distance + .5*step:
            if np.linalg.norm(back - (back @ t)*t) < .1*step: return path
        y = at(c + distance*t, t)
        # While turning, bracket each change of support. Keep the point on
        # the crease so neither rim cuts diagonally across two faces.
        if not straight and x['support'] != y['support']:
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


def seam(net, job, runs, step):
    free = np.flatnonzero(~net.chosen)
    groups = _groups(len(net.T), free//3, net.twin[free]//3)
    chosen = np.flatnonzero(net.chosen)
    check(np.all(groups[chosen//3] != groups[net.twin[chosen]//3]))
    check(np.all(np.unique(net.start[chosen], return_counts=True)[1] == 2))
    loops = net.s.edge_paths(net.chosen & (net.start < net.end))
    check(bool(loops))
    paths = []
    for loop in loops:
        check(loop.closed)
        edges = net.s.on_path(loop)
        ids = np.unique(groups[np.flatnonzero(edges)//3])
        check(len(ids) == 2)
        sides = [Side(net, np.flatnonzero(groups == i), ROUND*job.r) for i in ids]
        candidates, loop_step = runs, step
        if len(loops) > 1:
            points = net.P[loop.vertices]
            candidates = [run for run in runs if (
                edges[run[0][0]] if run[0] else
                np.min(np.linalg.norm(points - run[2][0]['p'], axis=1)) < ROUND*job.r
            )]
            # A short seam can complete a turn before the trace recognizes
            # its return. Keep a radius-based floor for nearly collapsed loops.
            perimeter = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).sum()
            loop_step = min(step, max(perimeter/96, job.r/64))
        paths.append(trace_seam(job, sides, candidates, loop_step))
    return paths


def trace_seam(job, sides, runs, step):
    runs = sorted(runs, key=lambda run: np.linalg.norm(run[2][0]['p']-run[2][-1]['p']), reverse=True)
    for _, _, slices in runs:
        start = slices[len(slices)//2]
        c = start['c']
        if job.rest_on(sides, c, start['tan'], c) is not None: break
    else: raise _Stop
    path = trace(job, sides, start, step)
    # Keep the interior of each arc on its ball. Moving an entire arc when
    # its endpoint doubles back can sweep the strip through the old solid.
    for x in path: x['arc'] = job.arc(x)
    for side, key in enumerate('ab'):
        trim_rim(path, sides[side], side, key)
    for x in path: x['arc'][[0, -1]] = [x['a'], x['b']]
    return path


def trim_rim(path, surface, side, key):
    """Snap changes of support to the exact crease, then remove backtracking.

    As the ball swivels on an edge its contact can come back over points
    already visited. Use one vertex for a pivot instead of overlapping rims.
    """
    for x in path:
        distances = surface.planes(x[key])
        on = abs(distances) < 3*surface.eps
        x['support'][side] = tuple(surface.faces[on])
        x[key] -= np.linalg.lstsq(surface.n[on], distances[on], rcond=None)[0]
    i = next((i for i, x in enumerate(path) if len(x['support'][side]) == 1), None)
    if i is None:
        # A short side can be consumed down to its tip. When the contact
        # leaves that tip along a crease and comes back, it leaves no rim.
        tips = [x for x in path if len(x['support'][side]) >= 3]
        check(bool(tips))
        tip = tips[0]
        support = set(tip['support'][side])
        check(all(np.linalg.norm(x[key] - tip[key]) < surface.eps for x in tips))
        check(all(set(x['support'][side]) <= support for x in path))
        for x in path:
            x[key] = tip[key]
            x['support'][side] = tip['support'][side]
        return
    for support, block in itertools.groupby(path[i:] + path[:i], lambda x: x['support'][side]):
        if len(support) != 2: continue
        block = list(block)
        a = block[0][key]
        d = block[-1][key] - a
        t = 0.
        for x in block:
            t = np.clip((x[key]-a) @ d / max(d @ d, 1e-300), t, 1.)
            x[key] = a + t*d


def stitch(part, net, job, paths):
    """Insert the rims in the old facets and join them with circular arcs."""
    eps = 8*ROUND*job.r
    verts = list(net.P)
    def vertex(p):
        i = len(verts)
        verts.append(p)
        return i

    strips = []
    rims, cuts = [], set()
    for path in paths:
        rows = np.array([[vertex(p) for p in station['arc']] for station in path])
        strips.append((rows, path))
        for side, col in enumerate((0, -1)):
            # Where the ball pivots about a vertex, many slices share one endpoint.
            rail = rows[:, col]
            for i, v in enumerate(rail):
                d = np.linalg.norm(net.P-verts[v], axis=1)
                if d.min() < eps: rail[i] = d.argmin()
                elif i and np.linalg.norm(verts[v]-verts[rail[i-1]]) < eps: rail[i] = rail[i-1]
            if np.linalg.norm(verts[rail[0]]-verts[rail[-1]]) < eps:
                rail[rail == rail[0]] = rail[-1]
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
    between = np.repeat(net.facet, 3) != net.facet[net.twin//3]
    for h in np.flatnonzero(between & ~net.chosen):
        a, b = net.start[h], net.end[h]
        d, q = V[b]-V[a], V[cuts]-V[a]
        length = np.linalg.norm(d)
        check(length > eps)
        t = q @ d / length
        on = (t > eps) & (t < length-eps) & (np.linalg.norm(q-t[:, None]*(d/length), axis=1) < eps)
        points = [a, *cuts[on][np.argsort(t[on])], b]
        for u, v in zip(points, points[1:]): border[u, v] = net.facet[h//3]

    # Each directed rim segment has the surviving face on its left. On a
    # crease the direction also decides which of the two faces survives.
    edges = {}
    for (u, v), f in border.items(): edges[f, u] = v
    todo, rim = [], set()
    for u, v, common in rims:
        f = border.get((u, v)) if len(common) > 1 else next(iter(common))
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
        check(len(loop) >= 3)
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
    for rows, path in strips:
        tris.extend(strip_mesh(V, rows, path, job))
    manifold, table = names.stitched(net.s, part.names, V, np.array(tris), parent, job.kind)
    check(not manifold.is_empty() and manifold.volume() > part.manifold.volume())
    check(manifold.genus() == part.manifold.genus())
    return _solid(manifold, table)


def unfold(V, rows, path, job):
    """Collapse longitudinal edges where the inside of a turn doubles back.

    A shared point can belong to many stations. Check orientation against
    each span's own ball centers, never the last center to visit a vertex.
    Keep the two contact curves fixed throughout.
    """
    centers = np.array([s['c'] for s in path])
    travel = np.roll(centers, -1, axis=0) - centers
    square = np.maximum((travel*travel).sum(1), 1e-300)
    mid = centers + travel/2
    original = V[rows]
    for _ in range(rows.shape[1]+1):
        points = V[rows]
        a, b = points[:, :-1], points[:, 1:]
        c, d = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
        inward = mid[:, None] - (a+b+c+d)/4

        def folded(n):
            return (n*inward).sum(2) < .35*job.r*np.linalg.norm(n, axis=2)

        mask = np.zeros(rows.shape, bool)
        mask[:, :-1] |= folded(np.cross(c-a, d-a))
        mask[:, 1:] |= folded(np.cross(d-a, b-a))
        if not mask.any(): return triangles(rows)
        mask[:, [0, -1]] = False
        following = np.roll(rows, -1, axis=0)
        mask &= rows != following
        check(mask.any())
        group = _groups(len(V), rows[mask], following[mask])
        rows[:] = group[rows]
        for u in np.unique(rows[mask]):
            same = rows == u
            p = original[same].mean(0)
            # Smooth toward the two surviving neighbors, then project
            # back onto the radius around the nearest center segment.
            adjacent = np.roll(same, 1, axis=0) | np.roll(same, -1, axis=0)
            neighbors = points[adjacent & ~same]
            check(len(neighbors) == 2)
            p = .75*p + .25*neighbors.mean(0)
            t = np.clip(((p-centers)*travel).sum(1)/square, 0, 1)
            feet = centers + travel*t[:, None]
            f = feet[np.linalg.norm(p-feet, axis=1).argmin()]
            check(np.linalg.norm(p-f) > ROUND*job.r)
            V[u] = f + job.r*_unit(p-f)
    raise _Stop


def triangles(rows):
    strip = []
    for i, row in enumerate(rows):
        last = rows[i-1]
        for a, b, c, d in zip(last, last[1:], row, row[1:]):
            if a != c: strip.append((a, c, d))
            if b != d: strip.append((a, d, b))
    return np.array(strip)


def strip_mesh(V, rows, path, job):
    """Connect successive arcs. Where the strip folds, retriangulate locally."""
    strip = triangles(rows)
    # Each normal should face its rolling centre
    center = np.zeros_like(V)
    center[rows] = np.array([s['c'] for s in path])[:, None]
    normal = (center[strip]-V[strip]).mean(1)/job.r
    a, b, c = V[strip].transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    bad = np.sum(n*normal, axis=1) < .35*np.linalg.norm(n, axis=1)
    if not bad.any(): return strip
    # Leave straight spans intact. If the boundary still doubles back,
    # widen the patch before trying again.
    short = np.linalg.norm(np.ptp(V[strip], axis=1), axis=1) < 5*job.step
    for _ in range(4):
        for _ in range(3):
            bad |= np.isin(strip, np.unique(strip[bad])).any(axis=1) & short
        try:
            return mend(strip, bad, V/job.r, (center-V)/job.r)
        except _Stop:
            continue
    return unfold(V, rows, path, job)


def mend(strip, bad, points, normals):
    """Each connected set of overturned triangles must have one simple boundary."""
    groups = _groups(len(points), strip[bad].ravel(), np.roll(strip[bad], 1, axis=1).ravel())
    tris = list(strip[~bad])
    for group in np.unique(groups[strip[bad, 0]]):
        mask = bad & (groups[strip[:, 0]] == group)
        border = set()
        for a, b, c in strip[mask]:
            for u, v in ((a, b), (b, c), (c, a)):
                if (v, u) in border: border.remove((v, u))
                else: border.add((u, v))
        loops = names._chain(sorted(border))
        check(len(loops) == 1 and loops[0][1])
        loop = np.array(loops[0][0])
        tris.extend(patch(loop, points[loop], normals[loop]))
    return tris


def patch(loop, p, n):
    """Triangulate a nonplanar loop by minimizing deviation from the ball normals.

    For each subchain i..k, try every possible third vertex j opposite the
    closing edge. Prefer short diagonals in ties. The cubic search is only
    meant for small patches.
    """
    m = len(loop)
    check(3 <= m < 300)
    cost = np.zeros((m, m))
    split = np.zeros((m, m), int)
    for span in range(2, m):
        i = np.arange(m-span)[:, None]
        k = i + span
        j = i + np.arange(1, span)
        a, b, c = p[i], p[j], p[k]
        cross = np.cross(b-a, c-a)
        area = np.linalg.norm(cross, axis=2)
        dot = np.sum(cross*(n[i]+n[j]+n[k]), axis=2)/np.maximum(3*area, 1e-30)
        lengths = ((b-a)**2 + (c-b)**2 + (c-a)**2).sum(2)
        score = cost[i, j] + cost[j, k] + area*(1-dot)**2 + lengths*1e-5
        score[dot < .5] = np.inf
        cost[i[:, 0], k[:, 0]] = score.min(1)
        split[i[:, 0], k[:, 0]] = i[:, 0] + score.argmin(1) + 1
    check(np.isfinite(cost[0, -1]))
    todo = [(0, m-1)]
    while todo:
        i, k = todo.pop()
        if i+1 >= k: continue
        j = split[i, k]
        yield loop[i], loop[j], loop[k]
        todo.extend([(i, j), (j, k)])


def roll(part, net, job, runs):
    """An inside fillet may only add material. A chord across a tight bend
    can cut into a wall. If so, halve the estimated chord error and try once more.
    """
    for step in (job.step, job.step/np.sqrt(2)):
        try:
            new = stitch(part, net, job, seam(net, job, runs, step))
        except _Stop:
            break
        lost = part.manifold - new.manifold
        if lost.status() == Error.NoError and abs(lost.volume()) < FINE*job.r**3: return new
    return None
