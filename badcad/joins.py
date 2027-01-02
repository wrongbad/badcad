"""What joins the halfpipes of a fillet at a node of its graph"""
import numpy as np

from .names import FilletError
from .fillets import Roll, Side, Station, _at, _unit, lay


class Pipe:
    """A halfpipe from end to end, as its stations. At a node it is seen as it comes there, and what the node cuts off is gone"""
    def __init__(self, sign, stations):
        self.sign, self.stations = sign, stations

    def to(self, end):
        """The stations on the way to its first end (1) or its last (2)"""
        return self.stations if end == 2 else [turned_back(s) for s in self.stations[::-1]]

    def put(self, end, stations):
        self.stations = stations if end == 2 else [turned_back(s) for s in stations[::-1]]

    def cut(self, first, last, r):
        """Takes off this much at its first end and at its last, as counted in stations"""
        full = len(self.stations)-1
        place = full - last
        if last: self.stations = cut(self.stations, place, r)
        if not first: return
        end = int(np.floor(place + 1e-9))
        if first > end + 1e-9: first = end + (first-end)/(place-end) if place > end + 1e-9 else end     # both in one piece
        self.put(1, cut(self.to(1), len(self.stations)-1 - first, r))

def turned_back(s):
    """The same station for a ball that comes the other way"""
    if s.turn is None: return s.back()
    out = s.turn.back()
    out.turn = s.back()
    if hasattr(s.turn, 'side'): out.turn.side = s.turn.side
    return out


def rim_of(stations, side):
    """One rim of a pipe from its end at the node backwards, as (point, place along the stations) and the facets between"""
    name, points, on = 'ab'[side], [], []
    for i in range(len(stations)-1, -1, -1):
        s = stations[i]
        for z in ([s.turn, s] if s.turn is not None and i < len(stations)-1 else [s]):
            if points: on.append(getattr(z, 'f'+name) & last)
            points.append((getattr(z, name), float(i)))
            last = getattr(z, 'f'+name)
    return points, on

def crossing(one, two, r):
    """Where two rims first meet: the place on each, the point, and the facets there"""
    (p, f), (q, g) = one, two
    if np.linalg.norm(p[0][0] - q[0][0]) < 1e-5*r: return p[0][1], q[0][1], p[0][0]
    for i in range(len(p)-1):
        best = None
        for j in range(len(q)-1):
            if not f[i] & g[j]: continue
            a, b, c, d = p[i][0], p[i+1][0], q[j][0], q[j+1][0]
            m = np.array([b-a, c-d]).T
            if np.linalg.norm(np.cross(b-a, d-c)) < 1e-9*np.linalg.norm(b-a)*np.linalg.norm(d-c): continue
            t, u = np.linalg.lstsq(m, c-a, rcond=None)[0]
            if -1e-7 <= t <= 1+1e-7 and -1e-7 <= u <= 1+1e-7 and np.linalg.norm(a + t*(b-a) - c - u*(d-c)) < 1e-5*r:
                if best is None or t < best[0]: best = t, u, j
        if best:
            t, u, j = best
            at = lambda x, i, t: x[i][1] + t*(x[i+1][1] - x[i][1])
            return at(p, i, t), at(q, j, u), p[i][0] + t*(p[i+1][0] - p[i][0])
    return None

def cut(stations, place, r):
    """The stations up to there. Also the ends of both rims from there on, for the patch"""
    i = int(np.floor(place + 1e-9))
    u = place - i
    if u < 1e-7: return stations[:i+1]
    s, n = stations[i].turn or stations[i], stations[i+1]
    z = Station(*(getattr(s, k)*(1-u) + getattr(n, k)*u for k in 'cab'), s.fa & n.fa, s.fb & n.fb, s.t)
    return stations[:i+1] + [z]

def between(walk, around, pipes, nodes):
    """
    The ball may come to rest on three faces before it is at the others. Then it rolls on between the two that are not
    beside each other, and that is one more pipe
    """
    r, net = walk.r, walk.net
    if walk.flat or len({pipes[a[2]].sign for a in around}) > 1: return around
    def sides(x):
        left, right = walk.beside[walk.graph.runs[x[2]][0][0]] if x[2] < len(walk.graph.runs) else walk.beside[x[2]]
        return (left, right) if x[3] == 2 else (right, left)
    while len(around) > 3:
        ends = [pipes[n].to(which)[-1] for _, _, n, which, *_ in around]
        k = len(around)
        i = next((i for i in range(k) if np.linalg.norm(ends[i].c - ends[(i+1) % k].c) < 1e-5*r), None)
        if i is None: break
        around = around[i:] + around[:i]
        one, two, rest = around[0], around[1], around[2:]
        x, y = pipes[one[2]].to(one[3])[-1], pipes[two[2]].to(two[3])[-1]
        a, b = sides(one)[0], sides(two)[1]
        others = sorted(set().union(*(sides(z)[1] for z in rest[:-1])) - {*a, *b})
        t = np.cross(x.c - x.a, x.c - y.b)
        if np.linalg.norm(t) < 1e-9*r*r: break
        t = _unit(t)
        if abs(t @ (x.c - x.b)) < 1e-9*r: break
        t = t*np.sign(t @ (x.c - x.b))
        roll = Roll(r, pipes[one[2]].sign, (Side(net, a), Side(net, b)), Side(net, others) if others else None, walk.turn*r)
        try:
            roll.local(x.c)
            out, why = roll.go(roll.station(x.c, x.a, y.b, t), lambda c: np.linalg.norm(c - x.c) - 1e3*r)
        except FilletError: break
        if why != 'other': break
        n = len(pipes)
        walk.beside[n] = a, b
        out = walk.onto([z for z in out if not getattr(z, 'skip', False)], roll.sides)
        pipes.append(Pipe(pipes[one[2]].sign, out))
        nodes.append(Node(walk, None, [one, two, (None, (), n, 1)], pipes))
        around = [(None, (), n, 2)] + rest
    return around

class Node:
    """Where pipes come together, in order round it, and where the rims of each and the next meet"""
    def __init__(self, walk, v, around, pipes):
        self.at, self.around = None if v is None else walk.net.P[v], around
        # before any of them is cut
        self.whole = [pipes[a[2]].to(a[3]) for a in around]
        # each pipe comes to the node, so what is on the left as one leaves is on its right
        self.meet = [crossing(rim_of(x, 1), rim_of(y, 0), walk.r) for x, y in zip(self.whole, self.whole[1:] + self.whole[:1])]

def join(walk, nodes, pipes):
    """
    Cuts the pipes back to where their rims meet, and puts patches between them. What is left of a pipe between the cuts at
    its two ends may be nothing. Then it has no strip, and its two nodes have one patch
    """
    found = []
    for v, around in nodes:
        if len(around) == 1: open_end(walk, v, around[0], pipes)
    for v, around in nodes:
        if len(around) > 1: found.append(Node(walk, v, between(walk, around, pipes, found), pipes))
    full = {n: len(p.stations)-1 for n, p in enumerate(pipes)}
    where = {node.around[i][2:4]: (node, i) for node in found for i in range(len(node.around))}
    # how far back from its end each pipe is cut
    back = dict.fromkeys(where, 0.)
    for (n, end), (node, i) in where.items():
        for x, z in (0, node.meet[i]), (1, node.meet[i-1]):
            if z: back[n, end] = max(back[n, end], full[n] - z[x])
    gone = set()
    while True:
        more = {n for n in full if back.get((n, 1), 0) + back.get((n, 2), 0) > full[n] + 1e-7} - gone
        if not more and not gone: break
        gone |= more
        if any((n, e) not in where for n in gone for e in (1, 2)):
            raise FilletError(f'the {walk.kind} of {walk.r:g} needs more room along {walk.named(next(n for n in gone if (n, 1) not in where or (n, 2) not in where))}')
        seams = {x: Seam(walk, where, x, gone, full) for x in where if x[0] not in gone}
        changed = False
        for seam in seams.values():
            for x, z in (seam.first, seam.start), (seam.last, seam.stop):
                if z is not None and full[x[0]] - z > back[x] + 1e-9:
                    back[x] = full[x[0]] - z
                    changed = True
        if not changed and not more: break
    if not gone: seams = {x: Seam(walk, where, x, gone, full) for x in where}
    upto = {}       # the place where each rim of a pipe ends at a node, as it comes there
    for n, pipe in enumerate(pipes):
        if n in gone:
            if not any(x[0] not in gone and n in seams[x].via for x in seams): raise FilletError(f'there is no room along {walk.named(n)}')
            pipe.stations = []
            continue
        whole = {end: pipe.to(end) for end in (1, 2)}
        pipe.cut(back.get((n, 1), 0.), back.get((n, 2), 0.), walk.r)
        for end in (1, 2):
            if (n, end) not in where: continue
            at = full[n] - back[n, end]
            left = next(x.stop for x in seams.values() if x.last == (n, end))
            upto[n, end] = [at, at]
            if walk.flat: pipe.put(end, slanted(pipe.to(end), whole[end], upto[n, end], (left, seams[n, end].start)))
    for x in list(seams):
        if x not in seams: continue
        loop = [seams.pop(x)]
        while loop[-1].last != x: loop.append(seams.pop(loop[-1].last))
        fill(walk, loop, pipes, upto)


class Seam:
    """
    From the right rim of a pipe that comes to a node to the left rim of the next. Where the next is gone, it goes on along
    the rim of that one to its other node
    """
    def __init__(self, walk, where, first, gone, full):
        r, self.first, self.parts = walk.r, first, []       # (points and facets of a rim, from where, to where) or a curve
        node, i = where[first]
        rim, start, point, self.start, self.corner = rim_of(node.whole[i], 1), None, None, None, node.whole[i][-1].c
        self.via, begin = [], (node, i)
        while True:
            j, z = (i+1) % len(node.around), node.meet[i]
            last = node.around[j][2:4]
            one = z[0] if z else None
            if start is None: self.start = one
            elif (full[self.via[-1]] if one is None else one) < start - 1e-7:
                # the rims of its neighbours cross before they come to it
                n, m = begin
                z = crossing(rim_of(n.whole[m], 1), rim_of(node.whole[j], 0), r) if len(self.via) == 1 and last[0] not in gone else None
                if not z: raise FilletError(f'the {walk.kind} of {r:g} needs more room along {walk.named(self.via[-1])}. Take a smaller one')
                self.parts, self.start = [], z[0]
                self.parts.append((rim_of(n.whole[m], 1), None, z[0], None, z[2]))
                self.parts.append((rim_of(node.whole[j], 0), None, z[1], None, z[2]))
                self.last, self.stop = last, z[1]
                return
            self.parts.append((rim, start, one, point, z and z[2]))
            point = z and z[2]
            if not z: self.parts.append((node, i, j))
            self.last, self.stop = last, z and z[1]
            if last[0] not in gone:
                self.parts.append((rim_of(node.whole[j], 0), None, self.stop, None, z and z[2]))
                return
            n = last[0]
            self.via.append(n)
            if len(self.via) > len(full): raise FilletError(f'there is no room along {walk.named(n)}')
            start = full[n] - z[1] if z else 0.
            node, i = where[n, 3 - last[1]]
            rim = rim_of(node.whole[i], 1)

    def line(self, walk, a, b):
        """The points from one end to the other, and the facets between them"""
        (s, lo), (n, hi) = a, b
        line, ons, fine = [], [], []
        def add(points, facets, smooth):
            nonlocal line
            if not line: line = [points[0]]
            for q, f in zip(points[1:], facets):
                if np.linalg.norm(q - line[-1]) < 1e-5*walk.r: continue
                line.append(q); ons.append(f); fine.append(smooth)
            # an end that was left out because it is the same place
            if np.linalg.norm(points[-1] - line[-1]) > 0 and len(line) > 1: line[-1] = points[-1]
        for k, part in enumerate(self.parts):
            if len(part) == 3:
                node, i, j = part
                x = s if k == 1 else node.whole[i][-1]
                y = n if k == len(self.parts)-2 else node.whole[j][-1]
                try: way = curve(walk, x, y, node.around[i][1], node.at)
                except FilletError: way = None
                if way and not walk.lies(*way): way = None
                if way: add(*way, False); continue
                # cut back that far the two are not beside each other, so first along their rims up to the node
                e, g = node.whole[i][-1], node.whole[j][-1]
                one, two = rim_of(node.whole[i], 1), rim_of(node.whole[j], 0)
                if k == 1: add(*piece(one, lo, one[0][0][1], s.b, e.b), True)
                add(*curve(walk, e, g, node.around[i][1], node.at), False)
                if k == len(self.parts)-2:
                    points, facets = piece(two, hi, two[0][0][1], n.a, g.a)
                    add(points[::-1], facets[::-1], True)
                continue
            rim, start, stop, p, q = part
            if k == 0:
                if stop is None: line = [s.b]; continue
                add(*piece(rim, lo, stop, s.b, q), True)
            elif k == len(self.parts)-1:
                if stop is None: continue
                points, facets = piece(rim, hi, stop, n.a, q)
                add(points[::-1], facets[::-1], True)
            else:
                end = rim[0][0]
                add(*piece(rim, start, end[1] if stop is None else stop, rim[0][-1][0] if p is None else p, end[0] if q is None else q), True)
        if not all(ons): raise FilletError(f'the sides between two pipes at {_at(s.c)} do not hold together')
        return line, ons, fine

def piece(rim, lo, hi, p, q):
    """A rim from one place to another, as points and the facets between them. It is given from its end backwards"""
    points, facets = rim[0][::-1], rim[1][::-1]
    if hi - lo < 1e-9 or not facets: return [p], []
    i = max((k for k in range(len(facets)) if points[k][1] <= lo + 1e-9), default=0)
    j = min((k for k in range(len(facets)) if points[k+1][1] >= hi - 1e-9), default=len(facets)-1)
    return [p, *(x for x, _ in points[i+1:j+1]), q], facets[i:j+1]

def curve(walk, s, n, tris, v):
    """Where two rims do not meet, a curve goes over from one to the other"""
    d = np.linalg.norm(n.a - s.b)
    if d < 1e-5*walk.r: return [s.b], []
    def way(t, on):
        # along the face that it is on there, which may be another one than beside the edge
        m = walk.net.normal[min(on)]
        t = t - (t @ m)*m
        return t/max(np.linalg.norm(t), 1e-300)
    t, u = way(s.t, s.fb), way(n.t, n.fa)
    angle = np.arccos(np.clip(t @ -u, -1, 1))
    h = d*min(1, 2/3/(1 + np.cos(angle/2)))
    a, b, c, e = s.b, s.b + h*t, n.a + h*u, n.a
    bow = lambda x: (1-x)**3*a + 3*x*(1-x)**2*b + 3*x*x*(1-x)*c + x**3*e
    ts = np.linspace(0, 1, max(2, int(np.ceil(angle/walk.turn))) + 1).tolist()
    points = np.array([bow(x) for x in ts])
    line = lambda t: np.array([np.interp(t, ts, points[:, x]) for x in range(3)])
    on = s.fb & n.fa
    if on: return [line(t) for t in ts], [on]*(len(ts)-1)
    return over(walk, tris, v, line, ts, s.fb, n.fa)

def slanted(stations, whole, upto, goals):
    """A flat ends where its rims meet those of the next ones, and that may be farther on one side. Its other rim stays in place"""
    last = stations[-1]
    for side, goal in enumerate(goals):
        if goal is None or goal < upto[side] + 1e-7: continue
        name, rim = 'ab'[side], rim_of(whole, side)
        points, facets = piece(rim, upto[side], goal, getattr(last, name), crossed_at(rim, goal))
        for q, on, more in zip(points[1:], facets, facets[1:] + [None]):
            new = Station(last.c, last.a, last.b, last.fa, last.fb, last.t)
            setattr(new, name, q)
            setattr(new, 'f'+name, on | more if more else on)
            stations = stations + [new]
            last = new
        upto[side] = goal
    return stations

def crossed_at(rim, place):
    """The point at some place on a rim"""
    points = rim[0][::-1]
    i = min((k for k in range(len(points)-1) if points[k+1][1] >= place - 1e-9), default=len(points)-2)
    (p, x), (q, y) = points[i:i+2]
    return p + (q-p)*min(max((place-x)/max(y-x, 1e-300), 0), 1)

def fill(walk, loop, pipes, upto):
    """The patch inside some seams and the pipes between them"""
    r, net = walk.r, walk.net
    def end(x):
        pipe = pipes[x[0]]
        return (pipe.stations[-1] if x[1] == 2 else turned_back(pipe.stations[0])), upto[x]
    boundary, normals = [], []
    def put(points, ns):
        for p, n in zip(points, ns):
            if boundary and np.linalg.norm(boundary[-1]-p) < 1e-5*r: continue
            boundary.append(p)
            normals.append(n)
    ends = [end(seam.first) for seam in loop]
    signs = [pipes[seam.first[0]].sign for seam in loop]
    for seam, sign, (s, place) in zip(loop, signs, ends):
        q, _, _ = walk.arc(s)      # from a to b as it comes, so counterclockwise round the node
        put(q, sign*(s.c - q)/r)
        n, there = end(seam.last)
        line, ons, smooth = seam.line(walk, (s, place[1]), (n, there[0]))
        points, facets = [line[0]], []
        for a, b, on, x in zip(line, line[1:], ons, smooth):
            m = max(1, int(np.ceil(np.linalg.norm(b-a)/(walk.turn*r)))) if x and not walk.flat else 1
            points += [a + (b-a)*x/m for x in range(1, m+1)]
            facets += [on]*m
        if facets:
            put(points, [net.normal[next(iter(f))] for f in facets[:1] + facets])
            walk.rim(list(zip(points, facets[:1] + facets)), seam.first[0], False)
    while len(boundary) > 1 and np.linalg.norm(boundary[-1]-boundary[0]) < 1e-5*r: boundary.pop(); normals.pop()
    if len(boundary) < 3: return
    boundary, normals = np.array(boundary), np.array(normals)
    ball = not walk.flat and len(set(signs)) == 1 and not any(x.via for x in loop) and all(x.start is not None for x in loop) and all(np.linalg.norm(x.corner - loop[0].corner) < 1e-5*r for x in loop)
    if walk.flat: points, tris = flat(boundary, r, -signs[0] if len(set(signs)) == 1 else 0)
    elif ball: points, tris = sphere(boundary, loop[0].corner, r)
    else: points, tris = patch(boundary, normals, r)
    ids = [walk.point(p) for p in points]
    for t in tris: walk.tri(*(ids[x] for x in t))

def over(walk, tris, v, curve, ts, first, last):
    """A curve laid onto a side of several facets, with a point wherever it goes over a crease"""
    net, r = walk.net, walk.r
    seen, todo = set(tris), list(tris)
    far = 2*max(np.linalg.norm(curve(0)-v), np.linalg.norm(curve(1)-v)) + r
    while todo:
        t = todo.pop()
        for x in range(3*t, 3*t+3):
            u = int(net.twin[x])//3
            if u in seen or net.chosen[x]: continue
            if net.facet[u] == net.facet[t] or min(np.linalg.norm(net.P[net.start[x]]-v), np.linalg.norm(net.P[net.end[x]]-v)) < far:
                seen.add(u)
                todo.append(u)
    side = Side(net, sorted(seen))
    def at(t):
        away, q = side.nearest(curve(t))
        q = q[away.argmin()]
        return q, frozenset(side.facet[side.nearest(q)[0] < 2e-6*r].tolist())
    points = [(0., curve(0), first | at(0)[1])]
    for t in ts[1:]:
        z = at(t) if t < 1 else (curve(1), last | at(1)[1])
        for _ in range(50):     # one facet after the other
            u, p, on = points[-1]
            if on & z[1] or np.linalg.norm(z[0]-p) < 1e-7*r: break
            lo, hi, best, over = u, t, None, z[1]
            for _ in range(45):
                m = (lo+hi)/2
                q, g = at(m)
                if g & on: lo, best = m, (q, g)
                else: hi, over = m, g
                if g & on and len(g) > 1:
                    over = g
                    break
            points.append((lo, best[0], best[1] | over) if best else (lo, p, on | over))
        points.append((t, *z))
    line, ons = [points[0][1]], []
    for (_, p, f), (_, q, g) in zip(points, points[1:]):
        if np.linalg.norm(q-line[-1]) < 2e-5*r and len(ons): continue
        line.append(q)
        ons.append(f & g)
    line[-1] = curve(1)
    if not all(ons): raise FilletError(f'the sides between two pipes at {_at(v)} do not hold together')
    return line, ons

def rings(P, n, m):
    """Triangles for a loop of n points and m rings inside it, the last of which is one point"""
    tris = []
    for k in range(m-1):
        for i in range(n):
            a, b = k*n + i, k*n + (i+1) % n
            one, two = (np.linalg.norm(P[x]-P[y]) for x, y in ((a, b+n), (b, a+n)))
            tris += [(a, b, b+n), (a, b+n, a+n)] if one < two*(1 + 1e-9*((i+k) % 2 or -1)) else [(a, b, a+n), (b, b+n, a+n)]
    return tris + [((m-1)*n + i, (m-1)*n + (i+1) % n, m*n) for i in range(n)]

def flat(loop, r, out=0):
    """
    Triangles for a loop that is about flat. What is in the middle of a straight piece of it does not change them. With
    `out`, they bulge out (1) or in (-1) everywhere, as where only outside edges meet, or only inside ones
    """
    from manifold3d import triangulate
    n = len(loop)
    bend = [np.linalg.norm(np.cross(loop[i]-loop[i-1], _unit(loop[(i+1) % n]-loop[i-1]))) > 1e-6*r for i in range(n)]
    ids = [i for i in range(n) if bend[i]]
    P = loop[ids]
    x = P - P.mean(0)
    axis = np.cross(x, np.roll(x, -1, 0)).sum(0)
    if len(ids) < 3: return loop, [(0, i, i+1) for i in range(1, n-1)]
    if np.linalg.norm(axis) < 1e-9*r*r: tris = [(0, i, i+1) for i in range(1, len(ids)-1)]
    else:
        axis = _unit(axis)
        u = _unit(np.cross(axis, np.eye(3)[abs(axis).argmin()]))
        q = np.c_[x @ u, x @ np.cross(axis, u)]
        tris = triangulate([q], 1e-9*r, False).tolist()
        # one that is not flat has the same slope all round its middle, whichever way it is numbered
        far = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1) + np.linalg.norm(np.roll(P, 1, 0) - P, axis=1)
        mid = (far[:, None]*x).sum(0)/far.sum()
        c = q - [mid @ u, mid @ np.cross(axis, u)]
        d = np.roll(c, -1, 0)
        if abs(x @ axis).max() > 1e-6*r and out: tris = bulged(P, q, tris, out, r)
        elif abs(x @ axis).max() > 1e-6*r and (c[:, 0]*d[:, 1] - c[:, 1]*d[:, 0] > 1e-6*r*r).all():
            loop, bend = np.vstack((loop, P.mean(0) + mid)), bend + [True]
            k = len(ids)
            ids.append(n)
            tris = [(i, (i+1) % k, k) for i in range(k)]
    done, todo = [], [tuple(ids[i] for i in t) for t in tris]
    while todo:
        t = todo.pop()
        for a, b, c in (t, t[1:] + t[:1], t[2:] + t[:2]):
            if max(a, b) >= n: continue
            i = (a+1) % n
            between = []
            while i != b and not bend[i] and len(between) < n:
                between.append(i)
                i = (i+1) % n
            if i == b and between:
                line = [a, *between, b]
                todo += [(x, y, c) for x, y in zip(line, line[1:])]
                break
        else: done.append(t)
    return loop, done

def bulged(P, q, tris, out, r):
    """Turns the lines between two triangles that fold the wrong way, until there is none. q: the points in the plane"""
    tris = [tuple(t) for t in tris]
    area = lambda a, b, c: (q[b][0]-q[a][0])*(q[c][1]-q[a][1]) - (q[b][1]-q[a][1])*(q[c][0]-q[a][0])
    for _ in range(len(P)**2):
        across = {(t[i], t[(i+1) % 3]): (t, t[(i+2) % 3]) for t in tris for i in range(3)}
        for (a, b), (t, c) in across.items():
            if (b, a) not in across: continue
            other, d = across[b, a]
            high = np.cross(P[b]-P[a], P[c]-P[a]) @ (P[d]-P[a])     # where d is, over the triangle
            if high*out > 1e-9*r**3 and area(a, d, c) > 1e-9*r*r and area(d, b, c) > 1e-9*r*r:
                tris = [x for x in tris if x not in (t, other)] + [(a, d, c), (d, b, c)]
                break
        else: break
    return tris

def sphere(loop, c, r):
    d = (loop - c)/r
    mid = _unit(d.sum(0))
    m = max(1, round(len(loop)/4))
    out = [loop]
    for t in np.arange(1, m)/m:
        x = d*(1-t) + mid*t
        out.append(c + r*x/np.linalg.norm(x, axis=1)[:, None])
    P = np.vstack(out + [c + r*mid])
    return P, rings(P, len(loop), m)

def patch(loop, normals, r):
    """
    A smooth face for any loop, which meets its border at the given normals. It is the sheet that bends least over a round
    disk, with the loop as its rim. For each wave round the rim that has a closed form: (a + b x^2) x^k at x from the middle
    """
    n = len(loop)
    normals = normals/np.linalg.norm(normals, axis=1)[:, None]
    far = np.linalg.norm(np.roll(loop, -1, 0) - loop, axis=1)
    at = np.r_[0, np.cumsum(far)]/far.sum()
    m = 512
    even = np.arange(m)/m
    spread = lambda x: np.array([np.interp(even, at, np.r_[y, y[0]]) for y in x.T]).T
    f, up = spread(loop), spread(normals)
    up = up/np.linalg.norm(up, axis=1)[:, None]
    k = np.arange(m//2 + 1)
    waves = np.fft.rfft(f, axis=0)
    # How it comes to the rim: as a sheet without any bending stiffness would, but along the face there
    out = np.fft.irfft(waves*k[:, None], m, axis=0)
    out = out - (out*up).sum(1)[:, None]*up
    b = (np.fft.rfft(out, axis=0) - k[:, None]*waves)/2
    a = waves - b
    rows = max(2, round(n/4))
    turn = np.exp(2j*np.pi*at[:-1, None]*k)*np.where((k == 0) | (k == m//2), 1, 2)/m
    points = [loop]
    for x in 1 - np.arange(1, rows)/rows: points.append((turn @ ((a + b*x*x)*(x**k)[:, None])).real)
    P = np.vstack(points + [a[0].real[None]/m])
    return P, rings(P, n, rows)

def cap(walk, run, f, at, end, bare, s):
    """Where the face that ends the edge is not as wide as the pipe, as beside a slot, the rest of its end is closed in line. That looks back along the pipe"""
    from .fillets import _loops
    from manifold3d import CrossSection, FillRule, triangulate
    net, r, normal = walk.net, walk.r, walk.net.normal[f]
    x = _unit(np.cross(normal, np.eye(3)[abs(normal).argmin()]))
    axes = np.array([x, np.cross(normal, x)]).T
    border = [h for loop, _ in _loops(net, f) for h in loop]
    a, b = net.P[net.start[border]], net.P[net.end[border]]
    corners = np.vstack((at, end))
    known = np.vstack((corners, a))
    scale = 1/r     # clipping rounds to a fixed number of digits
    shape = lambda loops: CrossSection([(l - at) @ axes*scale for l in loops], FillRule.NonZero)
    turn = (lambda l: l if (np.cross(l - l[0], np.roll(l, -1, 0) - l[0]).sum(0) @ normal) > 0 else l[::-1])
    face = shape([net.P[net.start[l]] for l, _ in _loops(net, f)])
    left = shape([turn(corners)]) - face
    def beside(p, q, a, b):
        d = b - a
        long = max(d @ d, 1e-300)
        return all(np.linalg.norm(a + np.clip((z-a) @ d/long, 0, 1)*d - z) < 1e-5*r for z in (p, q))
    loops = []
    for l in left.to_polygons():
        l = at + np.asarray(l)/scale @ axes.T
        for i, p in enumerate(l):
            far = np.linalg.norm(known - p, axis=1)
            if far.min() < 2e-5*r: l[i] = known[far.argmin()]
        loops.append(l)
        for p, q in zip(l, np.roll(l, -1, 0)):
            if any(beside(p, q, u, v) for u, v, x in zip(end, end[1:], bare) if x): continue
            on = s.fa if beside(p, q, at, end[0]) else s.fb if beside(p, q, at, end[-1]) else None
            if on is None:
                h = next((h for h, u, v in zip(border, a, b) if beside(p, q, u, v)), None)
                if h is None: raise FilletError(f'the end of the edge at {_at(at)} can not be closed')
                on = frozenset([int(net.facet[net.twin[h]//3])])
            walk.rim([(p, None), (q, on)], run, True)
    ids = [walk.point(p) for p in np.vstack(loops)]
    for t in triangulate([(l - at) @ axes for l in loops], 1e-9*r, False): walk.tri(*(ids[i] for i in t[::-1]))

def open_end(walk, v, entry, pipes):
    """The pipe goes on until it runs out through the faces beyond its edge, or is closed off in line with them"""
    h, tris, n, which, beyond = entry
    net, r = walk.net, walk.r
    sign, stations = pipes[n].sign, pipes[n].to(which)
    s, at = stations[-1], net.P[v]
    beyond, region = beyond or ((), ())
    facets = list(dict.fromkeys(int(net.facet[t]) for t in beyond))
    d = -net.way(h)
    if not facets: raise FilletError(f'the edge fades out near {_at(at)}')
    f = max(facets, key=lambda f: abs(net.normal[f] @ d))
    normal = net.normal[f]
    if abs(normal @ d) < 1e-3: raise FilletError(f'no face ends the edge at {_at(at)}')
    outside = normal @ d > 0
    if sign < 0 and outside: side = Side(net, region)
    def runs_out(s):
        """The line in which the pipe comes to the faces"""
        arc = lambda w: walk.arc(s, np.array([w]))[0][0] if not walk.flat else s.a + (s.b-s.a)*w
        q, angles, _ = walk.arc(s)
        if sign < 0 and outside: end, places, faces = lay(arc, angles.tolist(), s.t, side, at, normal, r)
        else: end, places, faces = q + (((at - q) @ normal)/(s.t @ normal))[:, None]*s.t, angles, [frozenset([f])]*len(q)
        return end, places, faces, np.array([(p - arc(w)) @ s.t for p, w in zip(end, places)])
    # back to where the whole pipe is short of them, and from there straight on
    while True:
        s = stations[-1].turn or stations[-1]
        end, places, faces, by = runs_out(s)
        if by.min() >= -1e-9*r or len(stations) == 1: break
        stations = stations[:-1]
    last = Station(s.c, end[0], end[-1], s.fa, s.fb, s.t)
    last.row = end, np.array(places)
    pipes[n].put(which, stations + [last] if by.max() > 1e-5*r or stations[-1].turn else stations[:-1] + [last])
    if outside == (sign < 0):
        # the face that ends the edge goes on beside the pipe
        line = [(p, q, x & y) for p, q, x, y in zip(end, end[1:], faces, faces[1:])]
        for p, q, on in line:
            if on != {-1}: walk.rim([(p, None), (q, on - {-1})], n, True)
        if any(on == {-1} for *_, on in line): cap(walk, n, f, at, end, [on == {-1} for *_, on in line], s)
        return
    # a flat in line with it, from the pipe to where the edge was
    walk.rim([(end[0], s.fa), (at, s.fa), (end[-1], s.fb)], n, True)
    x = _unit(np.cross(normal, np.eye(3)[abs(normal).argmin()]))
    flat = np.vstack((end, at)) @ np.array([x, np.cross(normal, x)]).T
    ids = [walk.point(p) for p in end] + [v]
    from manifold3d import triangulate
    if (flat[:, 0]*np.roll(flat[:, 1], -1) - flat[:, 1]*np.roll(flat[:, 0], -1)).sum() < 0: flat, ids = flat[::-1], ids[::-1]
    flip = 1 if outside else -1
    for t in triangulate([flat], 1e-9*r, False): walk.tri(*(ids[i] for i in t))
