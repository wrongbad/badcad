import numpy as np

class Arc:
    """A curve in an outline, from p to q round a center. The engine decides what becomes of 
    it: points(fn) for flats, or a true arc. `turn` is in radians, positive to the left. 
    With n, it always has that many points as flats"""
    def __init__(self, p, q, center, turn, n=0):
        self.p, self.q, self.center = (np.array(v, float) for v in (p, q, center))
        self.turn, self.n, self.r = turn, n, float(np.hypot(*(self.p - self.center)))

    def at(self, t):
        """The point after a share t of the turn"""
        (x, y), a = self.p - self.center, t * self.turn
        return self.center + (x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a))

    def points(self, fn):
        """Sample both endpoints and the arc between them, using `fn` segments per full circle unless `n` is set."""
        n = self.n or max(2, int(np.ceil(abs(self.turn) / (2 * np.pi) * fn)) + 1)
        return [tuple(self.p), *(tuple(self.at(t)) for t in np.linspace(0, 1, n)[1:-1]), tuple(self.q)]

    def reversed(self):
        """Return the arc traversed from `q` to `p`."""
        return Arc(self.q, self.p, self.center, -self.turn, self.n)

    def starting(self, p):
        """The same curve, with its first point moved a little, to join on"""
        out = Arc(self.p, self.q, self.center, self.turn, self.n)
        out.p = np.array(p, float)
        return out

    def __repr__(self):
        return f'Arc({tuple(self.p.tolist())} to {tuple(self.q.tolist())}, r {self.r:.6g})'

def arc(p, q, r=None, ccw=True, fn=0, through=None, n=0):
    """Connect `p` to `q` with a circular arc. Give `r` for the shorter arc
    (counterclockwise unless `ccw=False`) or `through` for a point that
    chooses the arc. For meshes, `fn` sets segments per full circle; `n`
    overrides it with a point count for this arc including both endpoints."""
    p, q = np.array(p, float), np.array(q, float)
    d, mid = q - p, (p + q) / 2
    left = np.array((-d[1], d[0])) / np.hypot(*d)
    if through is not None:
        v = np.array(through, float) - p
        rise = v @ left     # how far the third point is to the left of the chord
        k = (v @ v - v @ d) / (2 * rise)
        c = mid + left * k
        r, ccw = float(np.hypot(*(p - c))), rise < 0
        turn = (np.arctan2(*(q - c)[::-1]) - np.arctan2(*(p - c)[::-1])) % (2 * np.pi)
        turn = turn if ccw else turn - 2 * np.pi
    else:
        if 2 * r < np.hypot(*d) * (1 - 1e-9): raise ValueError(f'no arc of radius {r} reaches from {tuple(p)} to {tuple(q)}')
        c = mid + left * np.sqrt(max(0, r * r - d @ d / 4)) * (1 if ccw else -1)
        turn = 2 * np.arcsin(min(1, np.hypot(*d) / (2 * r))) * (1 if ccw else -1)
    return Arc(p, q, c, turn, n or fn and max(2, int(np.ceil(abs(turn) / (2 * np.pi) * fn)) + 1))


class Curve:
    """A smooth curve in an outline, or in space as a path for sweep(). bezier() and spline() 
    make them. It is a NURBS: `ctrl` are its control points, (n, 2) or (n, 3).
    For engines that need flats: with n, points() gives that many points. With tol, it stays 
    that close to the curve"""
    def __init__(self, ctrl, knots, degree=3, weights=None, n=0, tol=0):
        self.ctrl, self.knots, self.degree = np.array(ctrl, float), np.array(knots, float), int(degree)
        self.weights = None if weights is None or np.ptp(weights) == 0 else np.array(weights, float)
        self.n, self.tol = n, tol
        if len(self.knots) != len(self.ctrl) + self.degree + 1:
            raise ValueError(f'a curve of degree {degree} with {len(self.ctrl)} control points needs {len(self.ctrl) + degree + 1} knots, not {len(knots)}')
        self.span = self.knots[self.degree], self.knots[len(self.ctrl)]
        self.p, self.q = self.at(0), self.at(1)

    def at(self, t):
        """The point after a share t of the curve's own parameter (de Boor, in homogeneous coordinates)"""
        p, knots, w = self.degree, self.knots, np.ones(len(self.ctrl)) if self.weights is None else self.weights
        t = self.span[0] + t * (self.span[1] - self.span[0])
        k = int(np.clip(np.searchsorted(knots, t, side='right') - 1, p, len(self.ctrl) - 1))
        d = np.column_stack([self.ctrl[k-p:k+1] * w[k-p:k+1, None], w[k-p:k+1]])
        for r in range(1, p + 1):
            for j in range(p, r - 1, -1):
                i = j + k - p
                den = knots[i+p-r+1] - knots[i]
                a = 0.0 if den == 0 else (t - knots[i]) / den
                d[j] = (1 - a) * d[j-1] + a * d[j]
        return d[p, :-1] / d[p, -1]

    def _spans(self):
        """The shares where one polynomial ends and the next begins"""
        k = np.unique(self.knots[self.degree:len(self.ctrl) + 1])
        return (k - k[0]) / (k[-1] - k[0])

    def points(self, segments):
        """segments: a function that gives the flats in a full circle of some radius"""
        if self.n: ts = np.linspace(0, 1, self.n)
        elif self.tol: ts = self._within(self.tol)
        else:
            ts = [0.0]
            for a, b in zip(self._spans(), self._spans()[1:]):
                d = np.diff([self.at(t) for t in np.linspace(a, b, 17)], axis=0)
                size = np.linalg.norm(d, axis=1)
                d = d[size > 0] / size[size > 0, None]
                turn = np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1)).sum()
                n = int(np.ceil(turn / (2 * np.pi) * segments(size.sum() / turn))) if turn > 1e-6 else 1
                ts += np.linspace(a, b, n + 1)[1:].tolist()
        return [tuple(self.p), *(tuple(self.at(t)) for t in ts[1:-1]), tuple(self.q)]

    def _within(self, tol):
        """Shares that are close enough together for chords to stay within tol"""
        def off(a, b, q):
            d, v = b - a, q - a
            n = d @ d
            return np.linalg.norm(v - d * (v @ d / n if n else 0))
        def split(ta, tb, a, b, depth):
            tm = (ta + tb) / 2
            m = self.at(tm)
            if depth >= 16 or max(off(a, b, m), off(a, b, self.at((ta + tm) / 2)), off(a, b, self.at((tm + tb) / 2))) <= tol: return [tb]
            return split(ta, tm, a, m, depth + 1) + split(tm, tb, m, b, depth + 1)
        ts = self._spans()
        return [0.0, *(t for a, b in zip(ts, ts[1:]) for t in split(a, b, self.at(a), self.at(b), 0))]

    def reversed(self):
        """Return a curve with the same geometry and opposite direction."""
        return Curve(self.ctrl[::-1], self.knots[0] + self.knots[-1] - self.knots[::-1], self.degree, 
            None if self.weights is None else self.weights[::-1], self.n, self.tol)

    def starting(self, p):
        """The same curve, with its first point moved a little, to join on"""
        out = Curve(self.ctrl, self.knots, self.degree, self.weights, self.n, self.tol)
        if np.allclose(out.ctrl[0], out.p, atol=1e-9):  # if not, a short line joins them
            out.ctrl[0] = p
            out.p = np.array(p, float)
        return out

    def __repr__(self):
        return f'Curve({tuple(self.p.tolist())} to {tuple(self.q.tolist())}, degree {self.degree}, {len(self.ctrl)} control points)'

def bezier(points, n=0):
    """The Bezier curve with these control points, from the first to the last, for a polygon 
    or as a path for sweep(). n: how many points it has, for engines that need flats"""
    d = len(points) - 1
    if d < 1: raise ValueError('a bezier needs two or more points')
    return Curve(points, [0] * (d + 1) + [1] * (d + 1), d, n=n)

def spline(points, closed=False, start=None, end=None, n=0):
    """The smooth curve through all these points, for a polygon or as a path for sweep(). With 
    closed, it runs on to the first point again. start and end are directions to leave and to 
    arrive in. Without them, the ends are straight. n: how many points it has, for engines that need flats"""
    p = np.array(points, float)
    if closed and not np.allclose(p[0], p[-1]): p = np.vstack([p, p[:1]])
    h = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if len(p) < 2 or not h.all(): raise ValueError('a spline needs two or more points, all different from the next')
    # A cubic between each two points. Their slopes m follow from an even bend across each point
    N, chord = len(p), np.diff(p, axis=0) / h[:, None]
    A, b = np.zeros((N, N)), np.zeros_like(p)
    for i in range(1, N - 1):
        A[i, i-1:i+2] = h[i], 2 * (h[i-1] + h[i]), h[i-1]
        b[i] = 3 * (h[i] * chord[i-1] + h[i-1] * chord[i])
    unit = lambda v: np.array(v, float) / np.linalg.norm(v)
    if closed:
        A[0, 0], A[0, -1] = 1, -1
        A[-1, 0], A[-1, 1], A[-1, -2], A[-1, -1] = 2 * h[-1], h[-1], h[0], 2 * h[0]
        b[-1] = 3 * (h[-1] * chord[0] + h[0] * chord[-1])
    else:
        A[0, 0] = A[-1, -1] = 1
        if start is not None: b[0] = unit(start)
        else: A[0, :2], b[0] = (2, 1), 3 * chord[0]
        if end is not None: b[-1] = unit(end)
        else: A[-1, -2:], b[-1] = (1, 2), 3 * chord[-1]
    m = np.linalg.solve(A, b)
    ctrl = [p[0]]
    for i in range(N - 1): ctrl += [p[i] + m[i] * h[i] / 3, p[i+1] - m[i+1] * h[i] / 3]
    u = np.concatenate([[0], np.cumsum(h)])
    return Curve(ctrl + [p[-1]], [u[0]] * 4 + np.repeat(u[1:-1], 2).tolist() + [u[-1]] * 4, 3, n=n)

class Helix:
    """A path for sweep() that climbs round the z axis. It starts at (r, 0, 0)"""
    def __init__(self, r, pitch, turns, lefty=False):
        if not (r > 0 and pitch > 0 and turns > 0): raise ValueError('a helix needs a size, a pitch and turns over 0')
        self.r, self.pitch, self.turns, self.lefty = float(r), float(pitch), float(turns), lefty
        self.p, self.q = self.at(0), self.at(1)

    def at(self, t):
        """Evaluate the path at fraction `t` of its turns, from 0 to 1."""
        a = 2 * np.pi * self.turns * t
        return np.array((self.r * np.cos(a), self.r * np.sin(a) * (-1 if self.lefty else 1), self.pitch * self.turns * t))

    def points(self, segments):
        """Sample the helix using `segments(radius)` steps per turn."""
        return [tuple(self.at(t)) for t in np.linspace(0, 1, int(np.ceil(self.turns * segments(self.r))) + 1)]

def helix(d=1, pitch=1, turns=1, r=None, lefty=False):
    """A path around z starting at (r, 0, 0). Each turn rises by `pitch`.
    Give a diameter or radius. `lefty=True` reverses the winding.

    ```py
    spring = sweep(circle(d=1), helix(d=10, pitch=3, turns=4))
    ```"""
    return Helix(d/2 if r is None else r, pitch, turns, lefty)


class PolyPath:
    """Mutable 2D contour builder. `move`, `line` and `bez` return the builder.
    Finish each contour with `close()`, then use `polygons(path.polys)`."""
    def __init__(self, fn=32):
        self.polys = []
        self.poly = []
        self.pos = (0,0)
        self.fn = fn

    def move(self, p):
        """Set the current point. Close any previous contour before starting another."""
        self.pos = p
        return self
    
    def line(self, p):
        """Append a line from the current point to `p`."""
        if len(self.poly) == 0:
            self.poly += [self.pos]
        self.poly += [p]
        self.pos = p
        return self

    def bez(self, pts, fn=0):
        """Append a Bézier from the current point through the control points to `pts[-1]`. `fn` overrides subdivision count."""
        if len(self.poly) == 0:
            self.poly += [self.pos]
        self.poly += [bezier([self.pos, *pts], (fn or self.fn) + 1)]
        self.pos = pts[-1]
        return self

    def close(self):
        """Save the current nonempty contour in `polys` and clear it."""
        if len(self.poly):
            self.polys += [self.poly]
            self.poly = []


def radpoly(pts, fn=24):
    # pts = list of tuples: (x, y, radius)
    # tries to radis each corner keeping tangent
    # with original non-radius edges
    # gives points, and an Arc for each round corner
    """Convert `(x, y, radius)` corners into an outline for `polygon()`, with tangent arcs at rounded corners."""
    pts = np.array(pts, dtype=np.float32)
    xy = pts[:, :2]
    r = pts[:, 2]

    dl = xy - np.roll(xy, 1, axis=0)
    dl /= np.linalg.norm(dl, axis=1, keepdims=True)
    dr = -np.roll(dl, -1, axis=0)
    dr90 = np.roll(dr, 1, axis=-1)
    dr90[:, 1] *= -1
    cos = dl * dr
    cos = np.sum(cos, axis=1)
    bis = dl + dr
    bis /= np.linalg.norm(bis, axis=1, keepdims=True)
    a = np.arccos(cos)
    h = np.sin((np.pi-a) / 2) * r
    tanlen = (r / np.tan(a / 2))[:, None]
    bislen = (r / np.sin(a / 2))[:, None]

    xyr = (xy - tanlen * dr)
    xyl = (xy - tanlen * dl)
    xyc = (xy - bislen * bis)

    xy = np.stack((xyl,xyr), axis=1).reshape(-1, 2)

    newpts = []
    for i in range(len(pts)):
        newpts += [xyl[i].tolist()]
        if r[i] == 0:
            continue
        ca = np.pi-a[i]
        n = int(np.ceil(ca * fn / np.pi / 2 + 1))
        left = dl[i][1] * dr[i][0] > dl[i][0] * dr[i][1]
        newpts[-1] = Arc(xyl[i], xyr[i], xyc[i], ca if left else -ca, n)

    xy = newpts
    return xy

