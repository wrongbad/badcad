import numpy as np

from badcad import fillets, names


def volume(solid):
    return solid.manifold.volume()


def ball_fits(part, new, r):
    """How much of the new surface does not have a ball of radius r on it that only just touches the part"""
    corners = lambda s: s.verts[s.tris]
    old, now = (names.Surfaces(x.manifold, x.names) for x in (part, new))
    old, tris, n = corners(old), corners(now), now.normals
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    away = lambda x: fillets._nearest(old, x)[0].min()
    sign = 1 if volume(new) > volume(part) else -1
    fresh = [i for i in np.flatnonzero(area > 1e-4*r*r) if away(tris[i].mean(0)) > 1e-3*r]
    bad = [i for i in fresh if abs(away(tris[i].mean(0) + sign*r*n[i]) - r) > .05*r]
    return area[bad].sum()/area[fresh].sum()
