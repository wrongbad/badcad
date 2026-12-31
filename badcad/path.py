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
        n = self.n or max(2, int(np.ceil(abs(self.turn) / (2 * np.pi) * fn)) + 1)
        return [tuple(self.p), *(tuple(self.at(t)) for t in np.linspace(0, 1, n)[1:-1]), tuple(self.q)]

    def __repr__(self):
        return f'Arc({tuple(self.p.tolist())} to {tuple(self.q.tolist())}, r {self.r:.6g})'

def arc(p, q, r=None, ccw=True, fn=0, through=None, n=0):
    """An Arc for a polygon, from p to q: the shorter one with radius r, or the one through 
    a third point. For engines that need flats, fn is how many a full circle has, and n 
    how many points this arc has"""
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


class PolyPath:
    def __init__(self, fn=32):
        self.polys = []
        self.poly = []
        self.pos = (0,0)
        self.fn = fn

    def move(self, p):
        self.pos = p
        return self
    
    def line(self, p):
        if len(self.poly) == 0:
            self.poly += [self.pos]
        self.poly += [p]
        self.pos = p
        return self

    def bez(self, pts, fn=0):
        if len(self.poly) == 0:
            self.poly += [self.pos]
        fn = fn or self.fn
        vs = [p[0]+p[1]*1j for p in [self.pos, *pts]]
        for i in range(1, fn):
            n = len(vs) - 1
            t = i / fn
            u = 1 - t
            c = u ** n
            v = 0
            for j in range(len(vs)):
                v += c * vs[j]
                c *= t * (n-j) / (u * (1+j))
            self.poly += [(v.real, v.imag)]
        self.poly += [pts[-1]]
        self.pos = pts[-1]
        return self

    def close(self):
        if len(self.poly):
            self.polys += [self.poly]
            self.poly = []


def radpoly(pts, fn=24):
    # pts = list of tuples: (x, y, radius)
    # tries to radis each corner keeping tangent
    # with original non-radius edges
    # gives points, and an Arc for each round corner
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

