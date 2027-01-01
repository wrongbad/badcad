"""Direct sweeps on orthogonal meshes."""
import numpy as np
from manifold3d import Error, triangulate

from . import names
from .fillets import _groups, _solid, _shape, ROUND, FilletError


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


def partial(net, sectors, directions, angles, r, verts, ends):
    """Contacts on the three faces of a convex corner with zero to two sweeps."""
    p = net.P[net.start[sectors[0][0]]]
    selected = [net.chosen[h] for h, _, _ in sectors]
    if not any(selected):
        verts.append(p)
        return [[len(verts)-1]]*3
    i = next(j for j in range(3) if selected[j] and not selected[j-1])
    a, b, c = np.roll(directions, -i, axis=0)
    t = np.r_[angles, np.pi/2]
    # The second cylinder is a reflection of the first across the
    # bisector. Their common profile has equal offsets along both edges.
    if sum(selected) == 2: b = b+a
    ids = np.arange(len(verts), len(verts)+len(t))
    verts.extend(p+r*((1-np.cos(t[:,None]))*b + (1-np.sin(t[:,None]))*c))
    ends[sectors[i][0]] = ids
    if sum(selected) == 2:
        ends[sectors[(i+1)%3][0]] = ids[::-1]
        cap = [ids[0]]
    else:
        cap = ids
    contacts = [[ids[-1]], cap, [ids[0]]]
    return contacts[-i:] + contacts[:-i]


def planar_faces(net, contacts, V, r):
    """Follow the shrunken border of each plane through its corner profiles."""
    after = {net.twin[j]: h for h, (_, j) in contacts.items()}
    loops = {}
    seen = set()
    for start in contacts:
        if start in seen: continue
        h, loop = start, []
        f = net.facet[h//3]
        while h not in seen:
            if net.facet[h//3] != f: return None
            seen.add(h)
            loop.extend(contacts[h][0])
            h = after[h]
        if h != start: return None
        # A collapsed rectangle can leave a segment or a single contact.
        loop = [v for i, v in enumerate(loop) if v != loop[i-1]]
        if len(loop) >= 3: loops.setdefault(f, []).append(loop)
    faces, parent = [], []
    for f, borders in loops.items():
        n = net.normal[f]
        x = np.cross(n, np.eye(3)[abs(n).argmin()])
        x /= np.linalg.norm(x)
        axes = np.array([x, np.cross(n,x)]).T
        t = triangulate([V[b] @ axes for b in borders], ROUND*r, False)
        tri = np.concatenate(borders)[t]
        faces.extend(tri)
        parent.extend([np.flatnonzero(net.facet == f)[0]]*len(t))
    return np.array(faces, int).reshape(-1, 3), np.array(parent, int)


def stitch(part, net, job):
    from .patch import saddle
    k, r = job.k, job.r
    if not np.array_equal(net.wall, net.crease): return None
    # Both ends of even an unselected edge may retreat by one radius.
    edges = np.flatnonzero(net.wall)
    lengths = np.linalg.norm(net.P[net.end[edges]] - net.P[net.start[edges]], axis=1)
    if np.any(lengths < (2-ROUND)*r): return None
    short = edges[lengths <= (2+ROUND)*r]
    if len(short) and not np.array_equal(net.wall, net.chosen): return None
    # Split the rounding error between both ends so the two patches
    # use the same center throughout, including their interior vertices.
    anchors = net.P.copy()
    for h in short:
        offset = net.P[net.end[h]] - net.P[net.start[h]]
        anchors[net.start[h]] += offset * (.5 - r/np.linalg.norm(offset))
    verts, tris, ends = [], [], {}
    contacts = {}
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
        if not all(net.chosen[h] for h in walls):
            if len(walls) != 3 or signs[0] != 1: return None
            if np.max(abs(directions @ directions.T - np.eye(3))) > ROUND: return None
            profiles = partial(net, sectors, directions, angles, r, verts, ends)
            for (h, _, j), profile in zip(sectors, profiles):
                contacts[h] = profile, j
            continue
        p = anchors[v]
        loop = np.arange(len(verts), len(verts)+k*len(walls))
        ns = []
        for i, (h, rows, _) in enumerate(sectors):
            a, b = normals[i-1], normals[i]
            if np.max(abs(net.n[rows]-b)) > ROUND or abs(a@b) > ROUND: return None
            center = directions[i] - signs[i]*(a+b)
            if np.linalg.norm(signs[i]*a + directions[(i+1)%len(walls)]) > ROUND:
                return None
            arc = np.cos(angles[:,None])*a + np.sin(angles[:,None])*b
            ns.extend(arc)
            verts.extend(p+r*(center+signs[i]*arc))
            ids = loop[(i*k+np.arange(k+1)) % len(loop)]
            ends[h] = ids
            contacts[h] = [ids[-1]], sectors[i][2]
        if len(walls) == 3:
            octant(loop, np.array(ns), p+r*center, r*signs[0], k, verts, tris)
        else:
            points, patch = saddle((np.array(verts[-len(loop):])-p)/r, np.array(ns))
            verts.extend(p+r*points[len(loop):])
            tris.extend(patch+loop[0])

    V = np.array(verts)
    if len(short):
        # The center path is a point. Identify the two profiles sample
        # by sample, including transitive contacts at collapsed faces.
        left = np.concatenate([ends[h] for h in short])
        right = np.concatenate([ends[net.twin[h]][::-1] for h in short])
        if np.any(np.linalg.norm(V[left]-V[right], axis=1) > 2*ROUND*r): return None
        group = _groups(len(V), left, right)
        _, index = np.unique(group, return_inverse=True)
        index = index.ravel()
        sums = np.zeros((index.max()+1, 3))
        np.add.at(sums, index, V)
        V = sums / np.bincount(index)[:, None]
        tris = index[np.array(tris)].tolist()
        ends = {h: index[row] for h, row in ends.items()}
        contacts = {h: (index[row], j) for h, (row, j) in contacts.items()}

    for h, row in ends.items():
        other = net.twin[h]
        if other < h: continue
        far = ends[other][::-1]
        if np.array_equal(row, far): continue
        for a,b,c,d in zip(row,row[1:],far,far[1:]):
            tris.extend([(b,a,c), (b,c,d)])
    result = planar_faces(net, contacts, V, r)
    if result is None: return None
    faces, parent = result
    a,b,c = V[faces].transpose(1,0,2)
    if np.any(np.sum(np.cross(b-a,c-a)*net.n[parent], axis=1) <= 0): return None
    m, table = names.stitched(net.s, part.names, V, np.vstack((faces,tris)), parent, job.kind)
    if m.status() != Error.NoError or _shape(m) != _shape(part.manifold):
        raise FilletError('invalid mesh after joining fillet profiles')
    return _solid(m, table)
