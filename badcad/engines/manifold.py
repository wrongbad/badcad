"""Bodies are manifold3d's own Manifold and CrossSection. Curves turn into flats here."""
import manifold3d
import numpy as np
from manifold3d import Manifold, CrossSection, FillRule, get_circular_segments
from ..loft import ring, stitch
from ..path import Arc, Curve

NAME = 'manifold'

# Curves to flats

def flats(outline, segments=get_circular_segments):
    """The points of an outline, where each Arc and Curve becomes a row of points"""
    out = []
    for item in outline:
        row = item.points(segments(item.r)) if isinstance(item, Arc) else item.points(segments) if isinstance(item, Curve) else [item]
        # A curve begins where the last thing ended
        out += row[1:] if out and len(row) > 1 and np.allclose(out[-1], row[0], rtol=0, atol=1e-12) else row
    return out[:-1] if len(out) > 1 and np.allclose(out[0], out[-1], rtol=0, atol=1e-12) else out

def path_points(path): return path.points(get_circular_segments)

def _round(r, fn, outer):
    """The flats, the size and the turn of a round thing. With outer, its flats touch the circle from outside"""
    fn = fn or get_circular_segments(r)
    return (fn, 1/np.cos(np.pi/fn), 180/fn) if outer else (fn, 1, 0)


# Flat shapes

def empty_shape(): return CrossSection()

def circle(r, fn=0, outer=False):
    fn, s, a = _round(r, fn, outer)
    return CrossSection.circle(r*s, fn).rotate(a)

def ellipse(x, y, fn=0):
    return circle(max(x, y) / 2, fn).scale((x / max(x, y), y / max(x, y)))

def square(x, y, center=False): return CrossSection.square((x, y), center=center)

def polygons(outlines, rule): return CrossSection([flats(o) for o in outlines], fillrule=rule)

def boolean_shapes(shapes, op): return CrossSection.batch_boolean(shapes, op)

def hull_shapes(shapes): return CrossSection.batch_hull(shapes)

def hull_points_2d(points): return CrossSection.hull_points(points)


# Solids

def empty(): return Manifold()

def cube(x, y, z, center=False): return Manifold.cube((x, y, z), center=center)

def conic(h, r1, r2, center=False, fn=0, outer=False):
    fn, s, a = _round(max(r1, r2), fn, outer)
    m = Manifold.cylinder(h, r1*s, r2*s, circular_segments=fn, center=center)
    return m.rotate((0, 0, a)).as_original() if outer else m

def sphere(r, fn=0): return Manifold.sphere(r, fn)

def boolean(bodies, op): return Manifold.batch_boolean(bodies, op)

def _point_inside(shell):
    """A point well inside a closed shell, away from its surface. The shell may
    be an empty space, which has its normals turned inward"""
    mesh = shell.to_mesh64()
    corners = np.array(mesh.vert_properties)[:, :3][np.array(mesh.tri_verts, np.int64)]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    sizes = np.linalg.norm(normals, axis=1)
    i = np.argmax(sizes)
    # Go through the largest triangle, but not at its center: in a symmetric
    # shape, rays from there would run through edges
    p = np.array((.4871, .3019, .2110)) @ corners[i]
    if sizes[i] == 0:
        return p
    reach = normals[i] / sizes[i] * (np.linalg.norm(np.ptp(corners, axis=(0, 1))) + 1.0)
    hits = [np.array(h.position) for h in shell.ray_cast(tuple(p - reach), tuple(p + reach))]
    a, b = max(zip(hits[::2], hits[1::2]), key=lambda ab: np.linalg.norm(ab[1] - ab[0]), default=(p, p))
    return (a + b) / 2

def _join_shells(shells, tolerance):
    """One manifold with all these shells of another, just as they were there.
    Manifold.compose() can't do it: that is a union, which fills empty spaces"""
    meshes = [m.to_mesh64() for m in shells]
    verts = np.cumsum([0] + [len(m.vert_properties) for m in meshes])
    ends = np.cumsum([0] + [3 * len(m.tri_verts) for m in meshes])
    def join(field, shift=None):
        parts = [np.array(getattr(m, field)) for m in meshes]
        if shift is not None:
            parts = [a + n.astype(a.dtype) for a, n in zip(parts, shift)]
        return np.concatenate(parts)
    return Manifold(manifold3d.Mesh64(
        # calculate_curvature() can leave NaN, which a mesh may not have
        np.nan_to_num(join('vert_properties')), join('tri_verts', verts),
        merge_from_vert=join('merge_from_vert', verts),
        merge_to_vert=join('merge_to_vert', verts),
        # each mesh ends its run_index with the end of its last run
        run_index=np.append(np.concatenate([np.array(m.run_index)[:-1] + n.astype(np.uint64) 
            for m, n in zip(meshes, ends)]), ends[-1].astype(np.uint64)),
        run_original_id=join('run_original_id'),
        run_transform=join('run_transform'),
        run_flags=join('run_flags'),
        face_id=join('face_id'),
        tolerance=tolerance,
    ))

def prune(body, min_volume, largest_only):
    from ..badcad import Solid
    # Each shell is the outside of a body, or, with a negative volume, the
    # wall of an empty space inside one
    shells = sorted(((m.volume(), m) for m in body.decompose()), key=lambda s: s[0], reverse=True)
    bodies = [[s] for s in shells if s[0] >= 0]
    for space in shells[len(bodies):]:
        if -space[0] < min(min_volume, 1e-3):
            continue
        point = _point_inside(space[1])
        # The smallest body around it. One that floats in it is smaller yet
        for around in reversed(bodies):
            volume, outside = around[0]
            if volume > -space[0] and Solid(outside).contains(point):
                around.append(space)
                break
    def size(shells): return sum(volume for volume, _ in shells)
    bodies = sorted((b for b in bodies if size(b) >= min_volume), key=size, reverse=True)
    if largest_only:
        bodies = bodies[:1]
    kept = [m for b in bodies for _, m in b]
    if not kept:
        return Manifold()
    if len(kept) == len(bodies):
        return Manifold.compose(kept)
    if len(kept) == len(shells):
        return body
    return _join_shells(kept, body.get_tolerance())

def hull(bodies): return Manifold.batch_hull(bodies)

def hull_points(points): return Manifold.hull_points(points)

def meshed(body): return body

def surfaces(body, table):
    from ..names import Surfaces
    return Surfaces(body, table)

def fillet(*args):
    from ..fillets import fillet
    return fillet(*args)

def extrude_edges(shape, height, c, style, top, bottom, fn=0):
    fn = fn or get_circular_segments(c)
    if style == 'round':
        tool = Manifold.sphere(c, fn)
    else:
        ring = [[c * np.cos(a), c * np.sin(a), 0] for a in np.linspace(0, 2 * np.pi, fn, endpoint=False)]
        tool = Manifold.hull_points(np.array(ring + [[0, 0, c], [0, 0, -c]]))
    z0 = c if bottom else -c
    z1 = height - c if top else height + c
    core = shape.offset(-c, manifold3d.JoinType.Round, 2, 0).extrude(z1 - z0).translate((0, 0, z0))
    out = core.minkowski_sum(tool)
    return out.trim_by_plane((0, 0, 1), 0).trim_by_plane((0, 0, -1), -height).as_original()

def loft(shapes, heights, match='arc'):
    rings = [ring(shapes[0].to_polygons())]
    for sh in shapes[1:]:
        b = ring(sh.to_polygons())
        k = int(np.argmin(np.linalg.norm(b - rings[-1][0], axis=1)))
        rings.append(np.roll(b, -k, axis=0))
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in rings])])
    verts = np.vstack([np.column_stack([r, np.full(len(r), float(z))])
                       for r, z in zip(rings, heights)])
    tris = []
    for k in range(len(rings) - 1):
        tris += stitch(rings[k], rings[k + 1], offsets[k], offsets[k + 1], match)
    bottom = manifold3d.triangulate([rings[0]])[:, ::-1] + offsets[0]
    top = manifold3d.triangulate([rings[-1]]) + offsets[-2]
    tris = np.vstack([np.array(tris), bottom, top]).astype(np.uint64)
    m = Manifold(manifold3d.Mesh64(vert_properties=verts, tri_verts=tris))
    if m.status() != manifold3d.Error.NoError:
        raise ValueError(f'loft failed: {m.status().name}')
    return m

def sweep(shape, p, t, r, ang, closed=False):
    """p: the path's points. t: its direction at each. r: where the shape's x goes there, before it turns by ang"""
    polys = [np.asarray(q, dtype=float) for q in shape.to_polygons()]
    flat = np.vstack(polys)
    m = len(flat)
    n = len(p)
    verts = np.empty((n * m, 3))
    for i in range(n):
        b = np.cross(t[i], r[i])
        c, sn = np.cos(ang[i]), np.sin(ang[i])
        u, v = c * r[i] + sn * b, -sn * r[i] + c * b
        verts[i * m:(i + 1) * m] = p[i] + flat[:, :1] * u + flat[:, 1:] * v
    starts = np.concatenate([[0], np.cumsum([len(q) for q in polys])])
    tris = []
    rings = n if closed else n - 1
    for i in range(rings):
        a, b = i * m, ((i + 1) % n) * m
        for c0, c1 in zip(starts[:-1], starts[1:]):
            for k in range(c0, c1):
                k1 = k + 1 if k + 1 < c1 else c0
                tris += [(a + k, a + k1, b + k), (a + k1, b + k1, b + k)]
    tris = np.array(tris, dtype=np.uint64)
    if not closed:
        cap = manifold3d.triangulate(polys).astype(np.uint64)
        tris = np.vstack([tris, cap[:, ::-1], cap + (n - 1) * m])
    out = Manifold(manifold3d.Mesh64(vert_properties=verts, tri_verts=tris))
    if out.status() != manifold3d.Error.NoError:
        raise ValueError(f'sweep failed: {out.status().name}')
    return out
