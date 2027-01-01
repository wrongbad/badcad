import numpy as np

from badcad import names


def volume(solid):
    return solid.manifold.volume()


def nearest(tris, x):
    """The nearest point of each triangle, and how far that is"""
    a, d = tris, np.roll(tris, -1, axis=1) - tris
    t = np.clip(((x-a)*d).sum(-1)/np.maximum((d*d).sum(-1), 1e-300), 0, 1)
    rim = a + t[..., None]*d
    away = np.linalg.norm(rim - x, axis=2)
    i = np.arange(len(tris)), away.argmin(1)
    n = np.cross(d[:, 0], d[:, 1])
    n = n/np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    q = x - ((x - a[:, 0])*n).sum(1)[:, None]*n
    inside = ((np.cross(d, q[:, None] - a)*n[:, None]).sum(2) >= 0).all(1)
    q = np.where(inside[:, None], q, rim[i])
    return np.linalg.norm(q - x, axis=1), q

def ball_fits(part, new, r):
    """How much of the new surface does not have a ball of radius r on it that only just touches the part"""
    corners = lambda s: s.verts[s.tris]
    old, now = (names.Surfaces(x.manifold, x.names) for x in (part, new))
    old, tris, n = corners(old), corners(now), now.normals
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    away = lambda x: nearest(old, x)[0].min()
    sign = 1 if volume(new) > volume(part) else -1
    fresh = [i for i in np.flatnonzero(area > 1e-4*r*r) if away(tris[i].mean(0)) > 1e-3*r]
    bad = [i for i in fresh if abs(away(tris[i].mean(0) + sign*r*n[i]) - r) > .05*r]
    return area[bad].sum()/area[fresh].sum()
