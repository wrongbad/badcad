"""Direct sweeps on fully selected orthogonal meshes with saddle vertices."""
import numpy as np
from manifold3d import Error

from . import names
from .fillets import _solid, _shape, ROUND, FilletError


def octant(loop, normals, center, r, k, verts, tris):
    """Spherical triangle with equally spaced angles on its three borders."""
    grid = {}
    axes = normals[::k]
    for i in range(k+1):
        for j in range(k+1-i):
            if j == 0: v = loop[i]
            elif i+j == k: v = loop[k+j]
            elif i == 0: v = loop[3*k-j]
            else:
                n = np.sin(np.array([k-i-j, i, j])*(np.pi/(2*k))) @ axes
                v = len(verts)
                verts.append(center + r*n/np.linalg.norm(n))
            grid[i,j] = v
            if i and j:
                tris.append((grid[i-1,j], grid[i,j-1], v))
            if i and i+j <= k:
                tris.append((grid[i-1,j], v, grid[i-1,j+1]))


def stitch(part, net, job):
    from .patch import saddle
    k, r = job.k, job.r
    verts, tris, ends = [], [], {}
    faces = np.full_like(net.T, -1)
    angles = np.arange(k)*np.pi/(2*k)
    for v in net.at:
        walls = net.walls_at(v)
        if len(walls) not in (3, 6): return None
        sectors = net.sectors(v)
        directions = np.array([net.way(h) for h, _, _ in sectors])
        normals = np.array([net.n[h//3] for h, _, _ in sectors])
        signs = np.array([1 if net.convex[h] else -1 for h, _, _ in sectors])
        if len(walls) == 3:
            if not np.all(signs == signs[0]): return None
        elif np.any(signs == np.roll(signs, 1)): return None
        # A radius of setback along each incident edge leaves exactly one
        # contact per sector, shared by both adjacent quarter circles.
        p = net.P[v]
        loop = np.arange(len(verts), len(verts)+k*len(walls))
        ns = []
        for i, (h, rows, _) in enumerate(sectors):
            a, b = normals[i-1], normals[i]
            if np.max(abs(net.n[rows]-b)) > ROUND or abs(a@b) > ROUND: return None
            center = directions[i] - signs[i]*(a+b)
            if np.linalg.norm(center + signs[i]*b - directions[i] - directions[(i+1)%len(walls)]) > ROUND:
                return None
            arc = np.cos(angles[:,None])*a + np.sin(angles[:,None])*b
            ns.extend(arc)
            verts.extend(p+r*(center+signs[i]*arc))
            ids = loop[(i*k+np.arange(k+1)) % len(loop)]
            ends[h] = ids
            for t in rows: faces[t, net.T[t] == v] = ids[-1]
        if len(walls) == 3:
            octant(loop, np.array(ns), p+r*center, r*signs[0], k, verts, tris)
        else:
            points, patch = saddle((np.array(verts[-len(loop):])-p)/r, np.array(ns))
            verts.extend(p+r*points[len(loop):])
            tris.extend(patch+loop[0])

    for h, row in ends.items():
        other = net.twin[h]
        if other < h: continue
        if np.linalg.norm(net.P[net.end[h]]-net.P[net.start[h]]) <= (2+ROUND)*r:
            raise FilletError('overlapping fillet setbacks at a saddle junction')
        far = ends[other][::-1]
        for a,b,c,d in zip(row,row[1:],far,far[1:]):
            tris.extend([(b,a,c), (b,c,d)])
    if (faces < 0).any(): return None
    V = np.array(verts)
    a,b,c = V[faces].transpose(1,0,2)
    if np.any(np.sum(np.cross(b-a,c-a)*net.n, axis=1) <= 0): return None
    m, table = names.stitched(net.s, part.names, V, np.vstack((faces,tris)), np.arange(len(faces)), job.kind)
    if m.status() != Error.NoError or _shape(m) != _shape(part.manifold):
        raise FilletError('invalid mesh after joining saddle fillets')
    return _solid(m, table)
