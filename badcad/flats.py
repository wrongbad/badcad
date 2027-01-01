"""
The halfpipes of a chamfer, which are flat

Each rim is where a side of the edge is at the given distance from it. A plane across the edge goes along it, and turns
round where the edge turns. What is nearer to another part of the edge does not count
"""
import bisect

import numpy as np

from .names import FilletError
from .fillets import Pinch, Station, _at, _unit


# for single vectors these are a lot faster than arrays
def _dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def _cross(a, b): return a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]
def _less(a, b): return a[0]-b[0], a[1]-b[1], a[2]-b[2]
def _plus(a, w, x): return a[0]+x*w[0], a[1]+x*w[1], a[2]+x*w[2]
def _along(a, x): return a[0]*x, a[1]*x, a[2]*x
def _far(a, b): return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)**.5


class Trace:
    """Goes over the triangles of a part"""
    def __init__(self, net, r):
        self.net, self.r, self.known = net, r, {}

    def go(self, k, q, w, m, came=None, to=None, p=None, lines=()):
        """
        Over the triangles from q on triangle k along w, in the plane across m, up to a place or to where it is at
        its distance from some lines through p. Gives the bends on the way and that place, with their facets
        """
        net, r, found, goal, first = self.net, self.r, [], None if to is None else to.tolist(), q
        for _ in range(2000):
            n, v, inner = self.triangle(k)
            end, over = np.inf, None
            for e in range(3):
                if 3*k+e == came or came is None and abs(_dot(_less(first, v[e]), inner[e])) < 1e-9*r and _dot(w, inner[e]) > -1e-9: continue
                rate = _dot(w, inner[e])
                if rate > -1e-12: continue
                z = max(-_dot(_less(q, v[e]), inner[e])/rate, 0)
                if z < end: end, over = z, 3*k+e
            if goal is None:
                x = _less(q, p)
                z = np.inf
                for l, d in lines:
                    g, h = _dot(x, l), _dot(w, l)
                    a, b = 1 - h*h, _dot(x, w) - g*h
                    if a > 1e-9: z = min(z, (max(b*b - a*(_dot(x, x) - g*g - d*d), 0)**.5 - b)/a)
            else:
                z = _dot(_less(goal, q), w)
                if z < -1e-7*r or _far(goal, _plus(q, w, z)) > 1e-6*r: z = np.inf
                z = max(z, 0)
            if over is None and z == np.inf: return None
            if over is None or z <= end + 1e-9*r:
                q = np.array(_plus(q, w, z))
                found.append((q, self.near(k, q)))
                return found
            q = _plus(q, w, end)
            if net.chosen[over] or goal is not None and _far(q, first) > 2*_far(goal, first): return None     # the other way round the part
            came = int(net.twin[over])
            g = came//3
            if net.facet[g] != net.facet[k]: found.append((np.array(q), frozenset((int(net.facet[g]), int(net.facet[k])))))
            n, _, inner = self.triangle(g)
            w = _cross(n, m)
            far = _dot(w, w)**.5
            if far < 1e-9: return None
            w = _along(w, (1 if _dot(w, inner[came % 3]) > 0 else -1)/far)
            k = g
        return None

    def triangle(self, k):
        """Its normal, its corners, and from each side which way the inside is"""
        if k not in self.known:
            v, n = self.net.P[self.net.T[k]].tolist(), self.net.n[k].tolist()
            inner = []
            for a, b in zip(v, v[1:] + v[:1]):
                x = _cross(n, _less(b, a))
                inner.append(_along(x, 1/max(_dot(x, x)**.5, 1e-300)))
            self.known[k] = n, v, inner
        return self.known[k]

    def near(self, k, q):
        """The facets at a place on a triangle"""
        net, tol, q = self.net, 3e-7*self.r, q.tolist()
        _, v, inner = self.triangle(k)
        on = {int(net.facet[k])}
        for e in range(3):
            if _far(q, v[e]) < tol:
                h = 3*k+e
                while True:     # round the corner
                    on.add(int(net.facet[h//3]))
                    if net.chosen[h]: break
                    h = int(net.twin[h])
                    h = 3*(h//3) + (h+1) % 3
                    if h == 3*k+e: break
            elif abs(_dot(inner[e], _less(q, v[e]))) < tol: on.add(int(net.facet[net.twin[3*k+e]//3]))
        return frozenset(on)

    def shortest(self, rows, a, b, m):
        """From a place on some triangles to another, either way round in the plane across m"""
        best = None
        for k in rows:
            n, corners, inner = self.triangle(k)
            w = _cross(n, m)
            far = _dot(w, w)**.5
            if far < 1e-9: continue
            for sign in (1, -1):
                v = _along(w, sign/far)
                if any(abs(_dot(_less(a, c), z)) < 3e-7*self.r and _dot(v, z) < -1e-9 for c, z in zip(corners, inner)): continue
                found = self.go(k, a.tolist(), v, m, to=b)
                if not found: continue
                points = [a] + [x[0] for x in found]
                long = sum(np.linalg.norm(p-q) for p, q in zip(points, points[1:]))
                if best is None or long < best[0]: best = long, found
        return best and best[1]


class Flats(Trace):
    def __init__(self, walk, sides, path, closed, sizes):
        super().__init__(walk.net, walk.r)
        self.turn, self.limit = walk.turn, walk.limit
        net = self.net
        self.walk, self.borders, self.places = walk, {}, {}
        self.sides, self.path, self.closed, self.sizes = sides, path, closed, sizes
        P = net.P[[net.start[h] for h in path] + [net.end[path[-1]]]]
        self.p, self.q = P[:-1], P[1:]
        self.long = np.linalg.norm(self.q - self.p, axis=1)
        self.t = (self.q - self.p)/self.long[:, None]
        # the legs of the way: along each edge, and round each corner between two
        self.legs, n = [], len(path)
        for i in range(n):
            self.legs.append((i, i))
            j = (i+1) % n
            if i < n-1 or closed: self.legs.append((i, j))
        h = np.array(path)
        self.facets = net.facet[h//3], net.facet[net.twin[h]//3]
        self.cache, self.full, self.leaps, self.found, self.into, self.over, self.met = {}, {}, {}, {}, {}, {}, {}
        self.around, self.frames, self.largest = {}, {}, max(float(np.max(s)) for s in sizes)

    def leg(self, u):
        return int(u) if self.closed else min(int(u), len(self.legs)-1)

    def frame(self, u):
        """The plane across the edge at some place, and the edge before and after it"""
        if u not in self.frames: self.frames[u] = self.framed(u)
        return self.frames[u]

    def framed(self, u):
        k = self.leg(u)
        x = u - k
        i, j = self.legs[k % len(self.legs)]
        if i == j:
            # right at a corner the way out may go along a line of the mesh
            y = min(max(x, 1e-9), 1-1e-9)
            return self.p[i]*(1-y) + self.q[i]*y, self.t[i], i, i, x
        w = np.arccos(np.clip(self.t[i] @ self.t[j], -1, 1))
        t = self.t[i] if w < 1e-9 else _unit(np.sin((1-x)*w)*self.t[i] + np.sin(x*w)*self.t[j])
        return self.q[i], t, i, j, x

    def meet(self, side, k):
        """
        How far round a corner, as an angle, the lines beside its two edges meet. None where the flat turns round it as a
        cone, because they would only meet far out
        """
        if (side, k) not in self.met:
            i, j = self.legs[k % len(self.legs)]
            w, angle = np.arccos(np.clip(self.t[i] @ self.t[j], -1, 1)), None
            if i != j and w > 1e-9 and (w < 2.01*self.turn or self.limit*np.cos(w/2) > 1 - 1e-9):
                z = np.arctan2(self.sizes[side][j]/self.sizes[side][i] - np.cos(w), np.sin(w))
                if 0 < z < w: angle = z
            self.met[side, k] = angle, w
        return self.met[side, k]

    def lines(self, side, u):
        """What the rim is at its distance from at some place, as (way, distance): one line, two that meet, or a point"""
        _, _, i, j, x = self.frame(u)
        one, two = self.sizes[side][i], self.sizes[side][j]
        if i == j: return [(self.t[i].tolist(), one)]
        if self.meet(side, self.leg(u))[0] is None: return [((0., 0., 0.), one*(1-x) + two*x)]
        return [(self.t[i].tolist(), one), (self.t[j].tolist(), two)]

    def at(self, side, u, last=None):
        """Where the flat meets a side: at its distance, or at a bend before that which is in the way. And the facets there"""
        if (side, u) in self.found: return self.found[side, u]
        way = self.out(side, u)
        z = way and way[-1]
        if way:
            self.full[side, u] = way[-1][0]
            if self.plain:
                p = self.frame(u)[0]
                q, on = self.between(self.plain[1-side], u)
                m = np.array(_cross((q-p).tolist(), (z[0]-p).tolist()))
                if (m @ m)**.5 > 1e-9*self.r**2:
                    other = self.out(1-side, u, _unit(m), q-p, q) or []
                    other = [x for x in other[:-1] if _far(x[0], q) > 1e-9*self.r] + [(q, on)]
                    tight = self.tight(p, u, *((other, way) if side else (way, other)))
                    if tight: z = tight[side]
                    if any(z is x for x in way[:-1]):
                        # the facets that the flat comes over before that bend
                        n = next(n for n, x in enumerate(way) if x is z)
                        over = {f for x in way[:n] for f in x[1]}
                        self.over[side, u] = list(over) or [int(f) for f in self.facets[side][list(self.frame(u)[2:4])]]
        self.found[side, u] = z
        return z

    def out(self, side, u, m=None, way=None, to=None):
        """
        From the edge over the triangles of a side, in the plane across the edge or another one, up to where it is at its
        distance. Gives the bends on the way and the place where it ends, with their facets
        """
        p, t, i, j, x = self.frame(u)
        net, r = self.net, self.r
        if m is None: m = t
        if way is None: way = self.inward(side, i)*(1-x) + self.inward(side, j)*x
        h = self.path[i] if side == 0 else int(net.twin[self.path[i]])
        m, p = m.tolist(), p.tolist()
        best = None
        if i == j: fan = [h//3]
        else:       # the triangles round the corner
            fan, k = [], h
            while True:
                fan.append(k//3)
                k = 3*(k//3) + ((k+1) if side == 0 else (k+2)) % 3
                if net.chosen[k] or len(fan) > 1000: break
                k = int(net.twin[k])
        way, out = way.tolist(), _unit(self.t[i] - self.t[j]).tolist()
        for k in fan:
            n, corners, inner = self.triangle(k)
            w = _cross(n, m)
            far = _dot(w, w)**.5
            if far < 1e-9: continue
            w = _along(w, (1 if _dot(w, way) > 0 else -1)/far)
            if i == j: best = 0, k, w
            else:
                # inside of both sides of the triangle at that corner
                e = min(range(3), key=lambda e: _far(corners[e], p))
                inside = min(_dot(inner[e], w), _dot(inner[e-1], w))
                # where the plane meets several, the one that is farthest out from the corner
                good = 2 + _dot(w, out) if inside > -1e-9 else inside
                if best is None or good > best[0] + 1e-9: best = good, k, w
        if best is None or best[0] < -1e-6: return None
        _, k, w = best
        return self.go(k, p, w, m, h if i == j else None, to, p, self.lines(side, u))

    def open(self, u):
        """The way from the edge to its flat"""
        _, _, i, j, x = self.frame(u)
        n, h = self.net.n, self.path
        one, two = (n[h[k]//3] + n[self.net.twin[h[k]]//3] for k in (i, j))
        return (one*(1-x) + two*x)*(-1 if self.net.convex[h[i]] else 1)

    def tight(self, p, u, one, two):
        """
        A string from one rim to the other, pulled tight over the bends of the sides between them. The flat is the piece of
        it that goes over the edge. On the others it would lie on the side anyway
        """
        r, a, b = self.r, one[-1][0], two[-1][0]
        way = one[::-1] + [(p, None)] + two
        x = _unit(b-a)
        # the flat is on that side of the edge where its two sides open
        up = self.open(u)
        up = up - up @ x*x
        if np.linalg.norm(up) < 1e-9: return None
        q = (np.array([z[0] for z in way]) - a) @ np.array([x, _unit(up)]).T
        kept = []
        for i in range(len(q)):
            while len(kept) > 1:
                d, e = q[kept[-1]] - q[kept[-2]], q[i] - q[kept[-1]]
                if d[0]*e[1] - d[1]*e[0] < -1e-12*r*r: break
                kept.pop()
            kept.append(i)
        mid = len(one)
        if mid in kept:     # the sides bend back from the edge, and there is nothing between them
            _, _, i, j, _ = self.frame(u)
            return tuple((p, frozenset(self.facets[side][[i, j]].tolist())) for side in (0, 1))
        return way[max(k for k in kept if k < mid)], way[min(k for k in kept if k > mid)]

    def inward(self, side, i):
        if (side, i) not in self.into:
            h = self.path[i]
            if side: h = int(self.net.twin[h])
            self.into[side, i] = np.cross(self.net.n[h//3], self.net.way(h))
        return self.into[side, i]

    def covered(self, side, q, u):
        return self.room(side, q, u) < -1e-7

    def others(self, k, far):
        """The parts of the edge that come that near to a leg, with what `room` needs of them"""
        k = k % len(self.legs)
        known = self.around.get(k)
        if known is None or known[0] < far:
            far, mid = 1.5*far, (self.p + self.q)/2
            near = np.zeros(len(mid), bool)
            for i in self.legs[k]: near |= np.linalg.norm(mid - mid[i], axis=1) - (self.long + self.long[i])/2 < far
            rows = np.flatnonzero(near)
            pairs = [np.minimum(d, np.roll(d, -1)) for d in self.sizes]
            z = [[x[rows].tolist() for x in (self.p, self.t, self.long, self.q)] + [self.sizes[s][rows].tolist(), pairs[s][rows].tolist(), self.facets[s][rows].tolist()] for s in (0, 1)]
            known = self.around[k] = far, [list(zip(rows.tolist(), *x)) for x in z]
        return known[1]

    def room(self, side, q, u):
        """
        How much farther a place on the rim is from all other parts of the edge, in terms of their own distances. Below 0 it
        belongs to another part. What is more than 1 counts as 1
        """
        p, _, i, j, x = self.frame(u)
        raw, d, tol, place = self.full.get((side, u), q), self.sizes[side], 1e-7*self.r, q
        q, p = q.tolist(), p.tolist()
        w = _less(q, p)
        reach = 0
        for l, h in self.lines(side, u): reach = max(reach, _far(w, _along(l, _dot(w, l)))/h)
        # a bend is between two facets, and only what is beside those that the flat comes over is in the way
        bent = _far(raw, q) > tol
        over = bent and {int(f) for f in self.over.get((side, u), self.facets[side][[i, j]])}
        room, hit, passed, along = 1., [], [], {}
        last, uneven = -1 if self.closed else len(d)-1, i != j and d[i] != d[j]
        for k, a, t, long, b, size, pair, f in self.others(self.leg(u), _far(q, p) + reach*self.largest)[side]:
            v = _less(q, a)
            y = _dot(v, t)
            far = _far(v, _along(t, y))
            if bent and f not in over:
                if -tol < y < long + tol and far < size - tol:
                    passed.append(k)
                    along[k] = y
                continue
            if tol < y < long - tol and not (k == i == j or uneven and k in (i, j)): hit.append((far/size - reach, k, y))
            if k != last and (k != i or i == j): room = min(room, _far(q, b)/pair - reach)
        if passed and self.passed(side, place, passed, along): return -np.inf
        for z, k, y in sorted(hit):
            if z >= room: break
            # what is only near through the air does not count
            if z < -1e-7 and not self.out(side, self.place(k, y), to=place): continue
            return z
        return room

    def place(self, k, along):
        """Where we are at some way along an edge"""
        u = 2*k + float(along/self.long[k])
        return u + len(self.legs) if u < self.low else u

    def passed(self, side, q, edges, along):
        """Whether the flat of one of these edges goes on over a place at a bend"""
        for k in edges:
            u = self.place(k, min(max(along[k], 0), (1-1e-12)*self.long[k]))
            if not self.out(side, u, to=q): continue
            z = self.at(side, u)
            if z is None: return True       # it goes on up to another part of the edge
            p = self.p[k] + along[k]*self.t[k]
            if np.linalg.norm(z[0]-p) > np.linalg.norm(q-p) + 1e-5*self.r: return True
        return False

    def rim(self, side, lo, hi):
        """
        The rim from one place to another as [(place, point, facets)]. Where the side ends, or the rim leaps, there is a gap
        with None for the point
        """
        r, size = self.r, max(self.sizes[side])
        out = []
        def fill(u, v, a, b, deep=0):
            """What is between two places that are on the rim"""
            bend = self.leg((u+v)/2) % 2
            m, d = (u+v)/2, np.linalg.norm(b[0]-a[0])
            same = a[1] & b[1]
            if d < 1e-7*r and (same or deep): return
            if v-u < 1e-10:
                if d > 1e-5*r: out.append((m, None, None))
                return
            z = self.at(side, m, (a[0]+b[0])/2)
            if z is None:
                x, y = self.last(side, u, m, a), self.last(side, v, m, b)
                fill(u, x[0], a, x[1:], deep+1)
                out.extend([x, (m, None, None), y])
                fill(y[0], v, y[1:], b, deep+1)
                return
            bow = _far(_cross((z[0]-a[0]).tolist(), (b[0]-a[0]).tolist()), (0, 0, 0))/d if d > 1e-12 else np.linalg.norm(z[0]-a[0])
            if same & z[1] and bow < size*(self.turn**2/8*1.01 if bend else 1e-3):
                x = self.crossed(side, a[0], b[0], same & z[1])
                if x is None: return
                m = u + (v-u)*x
                z = self.at(side, m, a[0]*(1-x) + b[0]*x)
                if z is None or len(z[1]) < 2 or min(np.linalg.norm(z[0]-a[0]), np.linalg.norm(z[0]-b[0])) < 1e-5*r: return
            fill(u, m, a, z, deep+1)
            out.append((m, *z))
            fill(m, v, z, b, deep+1)
        places = [lo, *range(int(np.floor(lo))+1, int(np.ceil(hi))), hi]
        for k in range(len(self.legs)):
            i, j = self.legs[k]
            if i == j: continue
            z, w = self.meet(side, k)
            if z is not None: places += [u for u in (k + z/w, k + z/w + len(self.legs)) if lo < u < hi]
        places.sort()
        for u, v in zip(places, places[1:]):
            i = self.legs[self.leg((u+v)/2) % len(self.legs)]
            bend = i[0] != i[1]
            guess = lambda x: None if bend or not out or out[-1][1] is None else out[-1][1] + self.frame(x)[0] - self.frame(u)[0]
            if bend:
                a, b = self.at(side, u), self.at(side, v)
            else:
                near = lambda x: self.frame(x)[0] + self.sizes[side][i[0]]*self.inward(side, i[0])
                a, b = self.at(side, u, near(u)), self.at(side, v, near(v))
            if a is None and b is None or bend and (a is None or b is None):
                m = (u+v)/2
                z = None if bend else self.at(side, m, near(m))
                if z is None:
                    out.append((m, None, None))
                    continue
                x, y = self.last(side, m, u, z), self.last(side, m, v, z)
                out += [(u, None, None), x]
                fill(x[0], y[0], x[1:], y[1:])
                out += [y, (v, None, None)]
                continue
            if a is None:
                x = self.last(side, v, u, b)
                out += [(u, None, None), x]
                fill(x[0], v, x[1:], b)
                out.append((v, *b))
            elif b is None:
                x = self.last(side, u, v, a)
                out.append((u, *a))
                fill(u, x[0], a, x[1:])
                out += [x, (v, None, None)]
            else:
                out.append((u, *a))
                fill(u, v, a, b)
                out.append((v, *b))
        return out

    def crossed(self, side, a, b, on):
        """How far from a to b the first bend is, for a line that leaves the facets it is on and comes back"""
        x, y = self.bends(min(on))
        d, n = b-a, self.net.normal[min(on)]
        m = np.array(_cross(n.tolist(), _unit(d).tolist()))
        u, v = (x-a) @ m, (y-a) @ m
        tol = 1e-7*self.r
        hit = np.flatnonzero(((u > tol) & (v < -tol) | (u < -tol) & (v > tol)) & (abs((x-a) @ n) < tol) & (abs((y-a) @ n) < tol))
        if not len(hit): return None
        q = x[hit] + (y[hit]-x[hit])*(u[hit]/(u[hit]-v[hit]))[:, None]
        far = (q-a) @ d/(d @ d)
        far = far[(far > 1e-6) & (far < 1-1e-6)]
        return far.min() if len(far) else None

    def last(self, side, u, v, a):
        """The last place on the rim from u, which is on it, to v, which is not"""
        good = (u, *a)
        for _ in range(45):
            m = (u+v)/2
            z = self.at(side, m, good[1])
            if z is None: v = m
            else: u, good = m, (m, *z)
        return good

    def trimmed(self, side, rim):
        """Without what is covered, and without gaps"""
        bad = [q is None or self.covered(side, q, u) for u, q, _ in rim]
        found = []
        for i in range(1, len(rim)):
            (u, a, _), (v, b, _) = rim[i-1], rim[i]
            if bad[i-1] and bad[i] and a is not None and b is not None and self.leg((u+v)/2) % 2 == 0 and v-u > 1e-6:
                # there may be a piece between that counts
                for x in (4, 2, 6, 1, 7, 3, 5):
                    z = self.at(side, u + (v-u)*x/8, a + (b-a)*x/8)
                    if z is not None and not self.covered(side, z[0], u + (v-u)*x/8):
                        found.append((i, (u + (v-u)*x/8, *z)))
                        break
        for i, x in found[::-1]:
            rim = rim[:i] + [x] + rim[i:]
            bad.insert(i, False)
        out, i = [], 0
        while i < len(rim):
            if not bad[i]:
                out.append(rim[i])
                i += 1
                continue
            j = i
            while j < len(rim) and bad[j]: j += 1
            ends = []
            for x, y in (i-1, i), (j, j-1):
                if not 0 <= x < len(rim): continue
                (u, a, f), (v, b, _) = rim[x], rim[y]
                one, two = self.room(side, a, u), None if b is None else self.room(side, b, v)
                likely = self.likely(side, u, v)
                for n in range(60):
                    if abs(u-v) < (1e-13 if n > 9 else 1e-10): break
                    m = (u+v)/2
                    # mostly it changes evenly, and then this is a lot faster
                    if n % 3 and two is not None and np.isfinite(one-two) and one > two: m = u + (v-u)*min(max(one/(one-two), 1e-3), .999)
                    while likely and not min(u, v) < likely[-1] < max(u, v): likely.pop()
                    sure = bool(likely)
                    if sure: m = likely.pop()
                    z = self.at(side, m, a)
                    room = None if z is None else self.room(side, z[0], m)
                    if z is not None and np.linalg.norm(z[0]-a) < 3*self.r*max(abs(v-u), 1e-5)*max(1, self.long.max()/self.r) and room >= -1e-7:
                        u, a, f, one = m, *z, room
                        if room < (1e-11 if sure else -1e-11): break     # just over the place where they are equal
                    else: v, two = m, room
                ends.append((u, a, f))
            if len(ends) == 2 and np.linalg.norm(ends[0][1] - ends[1][1]) < 1e-5*self.r:
                both = ends[0][2] | ends[1][2]
                ends = [(ends[0][0], ends[0][1], both), (ends[1][0], ends[0][1], both)]
            elif len(ends) == 2: self.leaps[id(ends[0][1])] = True
            out += ends
            i = j
        return out

    def likely(self, side, u, v):
        """Just before and behind where the rim ends from u to v, if that is where the lines beside two edges meet"""
        k, way, near = self.leg(u), 1 if v > u else -1, 4e-11
        if k % 2 == 1: return [u + way*near]
        i = self.legs[k % len(self.legs)][0]
        z, w = self.meet(side, k + way)
        q = z and self.at(side, k + way + z/w)
        if not q: return []
        m = k + (q[0] - self.p[i]) @ self.t[i]/self.long[i]
        return [m + way*near, m - way*near]

    def stations(self, lo, hi):
        """Both rims side by side"""
        # where the sides are at their distance, and then where the strings between those two are
        self.plain, self.low = None, lo
        rims = [self.trimmed(s, self.rim(s, lo, hi)) for s in (0, 1)]
        if all(rims):
            self.plain, self.found = rims, {}
            for u in range(int(np.ceil(lo)), int(np.floor(hi))):
                # the edge may fade out at a corner and come back behind it
                if self.leg(u) % 2 == 0: continue
                p, _, i, *_ = self.frame(u + .5)
                z = self.at(0, u + .5), self.at(1, u + .5)
                if all(x and np.linalg.norm(x[0]-p) < 1e-2*self.r for x in z): raise Pinch(int(self.net.end[self.path[i]]))
            rims = [self.trimmed(s, self.rim(s, lo, hi)) for s in (0, 1)]
        rims = [self.plainer(self.shared(s, self.plainer(x), lo, hi)) for s, x in enumerate(rims)]
        if not all(rims): raise FilletError(f'nothing is left of the chamfer near {_at(self.p[0])}')
        end = min(r[-1][0] for r in rims)
        places = sorted({u for r in rims for u, *_ in r if u <= end})
        out = []
        on = [[z[0] for z in r] for r in rims]
        def across(u):
            """The flat at some place. Several, where a rim has a corner"""
            p, t, *_ = self.frame(u)
            here = [[z[1:] for z in r[bisect.bisect_left(x, u):bisect.bisect_right(x, u)]] or [self.between(r, u)] for r, x in zip(rims, on)]
            found = []
            for i in range(max(map(len, here))):
                (a, fa), (b, fb) = (h[min(i, len(h)-1)] for h in here)
                found.append(Station((a+b)/2, a, b, fa, fb, t)); found[-1].u = u
                z = found[-1]
                # where the rims have corners, these two are not from one plane across the edge
                z.bent = self.clear(z, p, u)
            return found
        def refine(u, x, v, y):
            """The bends that the flat goes to have corners and ends of their own"""
            if v-u < 1e-9: return
            z = across((u+v)/2)[0]
            if not (x.bent or y.bent or z.bent): return
            off = 0
            for s in 'ab':
                p, q, w = getattr(x, s), getattr(y, s), getattr(z, s)
                d = np.linalg.norm(q-p)
                off = max(off, np.linalg.norm(np.cross(w-p, _unit(q-p))) if d > 1e-9*self.r else np.linalg.norm(w-p))
                if d > 1e-4*self.r and not .02 < (w-p) @ (q-p)/d**2 < .98: off = np.inf      # it leaps
                if not getattr(x, 'f'+s) & getattr(y, 'f'+s) & getattr(z, 'f'+s): off = np.inf
            if off < 1e-5*self.r: return
            refine(u, x, (u+v)/2, z)
            out.append(z)
            refine((u+v)/2, z, v, y)
        for u in places:
            here = across(u)
            if out: refine(last, out[-1], u, here[0])
            out += here
            last = u
        for s, z in zip(out, out[1:]):
            if z.u == s.u + 1 and s.u == int(s.u) and self.mitred(int(s.u)): self.ridge(s, z)
        slim = [out[0]]
        for s in self.followed(self.turned(self.turned(out)[::-1])[::-1])[1:]:
            x = slim[-1]
            far = max(np.linalg.norm(s.a - x.a), np.linalg.norm(s.b - x.b))
            if far > 1e-7*self.r and (far > 3e-4*self.r or s.fa != x.fa or s.fb != x.fb): slim.append(s)
        return slim

    def mitred(self, k):
        """Whether the flats on both sides of a corner go on to each other, at a turn that is more than one of a round face"""
        k = k % len(self.legs)
        return k % 2 == 1 and all(self.meet(side, k)[0] is not None for side in (0, 1)) and self.meet(0, k)[1] > 2.01*self.turn

    def whole(self, side, n, q):
        """Whether a place has the full distance from an edge"""
        w = q - self.p[n]
        return abs(np.linalg.norm(w - w @ self.t[n]*self.t[n]) - self.sizes[side][n]) < 1e-6*self.r

    def onward(self, side, k, to, rim):
        """Beside a crease at the next corner, across the edge there is no room for it. The rim goes straight on to that crease"""
        (n, _), (m, _) = (self.legs[x % len(self.legs)] for x in (k, to))
        out, x = list(rim), self.facets[side][m]
        while out and not self.whole(side, n, out[-1][1]): out.pop()
        if not out or len(out) < len(rim) and x not in rim[len(out)][2]: return rim
        (_, q, f), u = out[-1], rim[-1][0]
        if x in f: return out[:-1] + [(u, q, f)]
        side, a = self.net.normal[x], self.net.P[self.net.T[self.net.facet == x][0, 0]]
        if abs(side @ self.t[n]) < 1e-6: return rim
        z = (a-q) @ side/(self.t[n] @ side)*self.t[n]
        if len(out) == len(rim) and np.linalg.norm(z) > 1e-2*self.r: return rim
        return out + [(u, q+z, f | {int(x)})]

    def ridge(self, s, z):
        """
        Two flats meet in a line. On one side it comes to where their rims meet, and on the other to the rim of one of them,
        so that the other one goes on to there over the next face
        """
        i, j = self.legs[self.leg(s.u - .5) % len(self.legs)][0], self.legs[self.leg(z.u + .5) % len(self.legs)][0]
        for m, w in 'ab', 'ba':
            M, c, d = getattr(s, m), getattr(s, w), getattr(z, w)
            if np.linalg.norm(M - getattr(z, m)) > 1e-5*self.r or np.linalg.norm(c-d) < 1e-5*self.r: continue
            line = np.cross(np.cross(c-M, self.t[i]), np.cross(d-M, self.t[j]))
            for one, two, t, at in (s, z, self.t[j], d), (z, s, -self.t[i], c):
                for f in getattr(two, 'f'+w):
                    n = self.net.normal[f]
                    if abs(n @ t) > 1e-6 or abs(n @ line) < 1e-9*np.linalg.norm(line): continue
                    x = M + (at-M) @ n/(line @ n)*line
                    if (x-at) @ t < 0 or not f in getattr(one, 'f'+w): continue
                    row = np.array([M, x, getattr(one, w)])
                    one.row = row if m == 'a' else row[::-1], np.array([0, .5, 1])
                    setattr(two, w, x); setattr(two, 'f'+w, frozenset([f]))
                    return

    def turned(self, stations):
        """
        Round a corner the two rims may move on one after the other, in either order. The flat is tight, so it takes the
        order where it stays farther out from the corner
        """
        out = stations[:1]
        for y, z in zip(stations[1:], stations[2:] + [None]):
            x = out[-1]
            if z is not None and (self.leg((x.u+y.u)/2) % 2 or self.leg((y.u+z.u)/2) % 2):
                up = self.open(y.u)
                for one, two in 'ab', 'ba':
                    # first this one moves on, and then the other
                    bend = getattr(x, 'f'+two)
                    if len(bend) < 2 or bend <= getattr(y, 'f'+two): continue       # only a bend that it lets go of can be in the way
                    p, q, v, w = getattr(y, one), getattr(y, two), getattr(z, one), getattr(x, two)
                    m = np.cross(p-q, v-w)
                    if id(w) not in self.leaps and id(q) not in self.leaps or np.linalg.norm(m) < 1e-6*self.r**2: continue
                    m = _unit(m)
                    m = m*np.sign(m @ up)
                    if (w-q) @ m < 1e-3*self.r: continue
                    for s in y, z:
                        new = Station(s.c, s.a, s.b, s.fa, s.fb, s.t)
                        setattr(new, two, w); setattr(new, 'f'+two, getattr(x, 'f'+two)); new.u, new.bent = s.u, True
                        out.append(new)
                    break
                else: out.append(y)
                continue
            out.append(y)
        return out

    def followed(self, stations):
        """Where the flat lets go of a bend it falls to another. On the way there its end goes over the facets between them"""
        out = stations[:1]
        for s in stations[1:]:
            for side, name in enumerate('ab'):
                x, on = out[-1], 'f'+name
                if getattr(x, on) & getattr(s, on): continue
                for z in self.along(side, s.u, getattr(x, name), getattr(s, name)):
                    other = Station(x.c, x.a, x.b, x.fa, x.fb, x.t)
                    setattr(other, name, z[0]); setattr(other, on, z[1]); other.u, other.bent = s.u, True
                    out.append(other)
            out.append(s)
        return out

    def along(self, side, u, a, b):
        """The bends between two places of a side, in the plane through them and the edge"""
        p, side = self.frame(u)[0], self.sides[side]
        touching = [side.rows[side.nearest(x)[0] < 3e-7*self.r].tolist() for x in (a, b)]
        up = sum(self.net.n[k] for k in touching[0] + touching[1])
        # or straight across, as round a corner at the edge itself that plane goes the other way
        for m in np.cross(a-p, b-p), np.cross(up, b-a):
            if np.linalg.norm(m) < 1e-9*self.r**2: m = self.frame(u)[1]
            found = self.shortest(touching[0], a, b, _unit(m).tolist())
            if found: return found[:-1]
        return []

    def clear(self, s, p, u):
        """The same for any two places on the rims. Whether that changes them"""
        m = np.cross(s.a-p, s.b-p)
        if np.linalg.norm(m) < 1e-9*self.r**2: return False
        m, ways = _unit(m), []
        for side, name in enumerate('ab'):
            q, on = getattr(s, name), getattr(s, 'f'+name)
            way = self.out(side, u, m, q-p, q) or []
            ways.append([x for x in way[:-1] if np.linalg.norm(x[0]-q) > 1e-9*self.r] + [(q, on)])
        tight = self.tight(p, u, *ways)
        if tight: (s.a, s.fa), (s.b, s.fb) = tight
        return bool(tight) and (tight[0] is not ways[0][-1] or tight[1] is not ways[1][-1])

    def bends(self, f):
        """The edges of the mesh from a facet to others"""
        if f not in self.borders:
            net, h = self.net, np.array(self.walk.creases(f))
            h = h[~net.chosen[h]]
            self.borders[f] = net.P[net.start[h]], net.P[net.end[h]]
        return self.borders[f]

    def plainer(self, rim):
        """Without the points that are on a line between others"""
        out, passed = rim[:1], []
        for x, y in zip(rim[1:], rim[2:]):
            (u, a, f), (v, b, g) = out[-1], y
            passed.append(x)
            on, line = f & g, True
            d = b-a
            for w, q, h in passed:
                on = on & h
                if not on: break
                # the next strip may begin at either end of the line, but not between them
                z = (w-u)/(v-u) if u < w < v else min(max((q-a) @ d/max(d @ d, 1e-300), 0), 1)
                line = line and np.linalg.norm(a + z*d - q) < 5e-4*self.r
                # where the other side turns this one stands still, and only goes on from there
                if w > u and np.linalg.norm(q-a) < 1e-9*self.r: line = False
            if on and line and not {id(a), id(x[1])} & self.leaps.keys(): continue
            out.append(x)
            passed = []
        return out + rim[-1:] if len(rim) > 1 else out

    def shared(self, side, rim, lo, hi):
        """
        Each edge has its strip from corner to corner, whatever its rims lose there. So the strips of two edges end in the
        same line
        """
        out, places = [], [z[0] for z in rim]
        for k in range(len(self.legs)+1):
            x, y = max(lo, k), min(hi, k+1)
            part = [z for z in rim[bisect.bisect_left(places, x):bisect.bisect_right(places, y)] if x <= z[0] <= y and (z[0] < y or y == hi or k % 2 == 0) and (z[0] > x or x == lo or k % 2 == 0)]
            if not part: continue
            z = self.meet(side, k)[0] if k % 2 else None
            if k % 2 and self.mitred(k):        # the flats go on to each other, see `ridge`
                x = next(((q, f) for u, q, f in part if all(self.whole(side, n, q) for n in self.legs[k % len(self.legs)])), None)
                if x: out += [(k, *x), (k+1, *x)]
                continue
            if k % 2 == 0:
                if self.mitred(k+1): part = self.onward(side, k, k+2, part)
                if self.mitred(k-1): part = self.onward(side, k, k-2, part[::-1])[::-1]
            if z is not None:       # the two strips go on to where they meet
                w = k + z/self.meet(side, k)[1]
                out += [(k if u < w else k+1, q, f) for u, q, f in part]
                n = next((n for n, x in enumerate(part) if abs(x[0]-w) < 1e-12), None)
                if n is not None: out.insert(len(out)-len(part)+n, (k, *part[n][1:]))
                continue
            if k % 2 == 0:
                u, v = part[0][0], part[-1][0]
                if v > u: part = [(x + (y-x)*(w-u)/(v-u), q, f) for w, q, f in part]
            out += part
        return out

    def between(self, rim, u):
        """A rim at some place. Where it has two points there, the first. In a gap, the nearer end of it"""
        if id(rim) not in self.places: self.places[id(rim)] = rim, [x[0] for x in rim]
        i = bisect.bisect_right(self.places[id(rim)][1], u)
        if i in (0, len(rim)): return rim[min(i, len(rim)-1)][1:]
        (v, a, f), (w, b, g) = rim[i-1], rim[i]
        x = (u-v)/(w-v)
        if id(a) in self.leaps: return (b, g) if x > .5 else (a, f)
        return a*(1-x) + b*x, f & g


def whole(walk, path, closed, sides, sizes):
    """The stations along a run, from end to end. All round a loop they begin in the middle of its longest edge"""
    net = walk.net
    if closed:
        i = max(range(len(path)), key=lambda i: np.linalg.norm(net.P[net.end[path[i]]] - net.P[net.start[path[i]]]))
        path = path[i:] + path[:i]
        f = Flats(walk, sides, path, closed, [np.roll(s, -i) for s in sizes])
        return f.stations(.5, len(f.legs) + .5)[:-1]
    f = Flats(walk, sides, path, closed, sizes)
    out = f.stations(0, len(f.legs))
    for i, v in (0, int(net.start[path[0]])), (-1, int(net.end[path[-1]])):
        if v not in walk.graph.pinched: continue
        last, p = out[i], net.P[v]
        s = Station(p, p, p, last.fa, last.fb, last.t)
        s.row = np.array([p, p]), np.array([0, 1e-9])
        out = out + [s] if i else [s] + out
    return out


def slim(stations, r):
    """A place where only one rim bends needs no point on the other"""
    for x, s, y in zip(stations, stations[1:], stations[2:]):
        if hasattr(s, 'row'): continue
        off = []
        for p, q, z in (x.a, s.a, y.a), (x.b, s.b, y.b):
            if p is q or q is z: off.append(np.inf); continue
            d = z-p
            off.append(np.linalg.norm(p + np.clip((q-p) @ d/max(d @ d, 1e-300), 0, 1)*d - q))
        side = int(off[1] < off[0])
        name = 'ab'[side]
        on = getattr(x, 'f'+name)
        if off[side] < 5e-4*r and on & getattr(s, 'f'+name) & getattr(y, 'f'+name):
            one, two = (s, y) if side else (x, s)
            n = np.cross(two.b - one.a, two.a - one.b)
            if abs((one.b - one.a) @ n) > 5e-4*r*np.linalg.norm(n) or getattr(one, 'bent', False) or getattr(two, 'bent', False): continue
            z = y if side else x    # with the way that `Walk.strip` cuts it, the line that was there is on the triangles
            setattr(s, name, getattr(z, name)); setattr(s, 'f'+name, getattr(z, 'f'+name))
