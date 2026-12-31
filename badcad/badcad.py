import manifold3d
from manifold3d import Manifold, CrossSection, Mesh
import numpy as np
import io
import zipfile
from xml.sax.saxutils import quoteattr
from .display import display
from .normals import triangle_normals
from .loft import polygon_nearest_alignment, ring as _loft_ring, stitch as _loft_stitch
from .path import PolyPath
from .text import text2svg
from .svg import svg2polygons
from .dxf import dxf2polygons
from . import names as _names
from .names import NameConflict, NameNotFound
from . import fillets as _fillets
from .fillets import FilletError

stl_dtype = np.dtype([('norm',np.float32,3),('vert',np.float32,9),('pad',np.int8,2)])

# ray directions for Solid.contains(): the axes and the cube diagonals
_CONTAINS_RAYS = [np.array(d, dtype=float) / np.linalg.norm(d) for d in
                  [(1, 0, 0), (0, 1, 0), (0, 0, 1),
                   (1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)]]

def _range(names, box):
    n = len(names)
    return ', '.join(f'{a} {lo:.6g}..{hi:.6g}' for a, lo, hi in zip(names, box[:n], box[n:]))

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

def _preview(thing, draw, **kwargs):
    try:
        return draw()._repr_mimebundle_(**kwargs)
    except ModuleNotFoundError as e:
        if e.name not in ('pythreejs', 'IPython'): raise
        return {'text/plain': f'{thing!r}\nfor 3d previews: pip install {e.name.lower()}'}

# wrapper for Manifold
# adds jupyter preview & tweaks API
class Solid:
    def __init__(self, manifold = Manifold(), names = None):
        # Manifold doesn't raise on bad input: it returns a manifold in an error
        # state, and every boolean with it silently comes back empty
        # (cube(20,20,20) + cylinder(h=-1) has volume 0). Fail here instead.
        if manifold.status() != manifold3d.Error.NoError:
            raise ValueError(f'invalid solid: {manifold.status().name}')
        self.manifold = manifold
        # which of manifold's original ids is which named surface
        self.names = names or _names.NameTable()

    def _with(self, manifold):
        return Solid(manifold, self.names)

    def _moved(self, manifold, matrix):
        return Solid(manifold, self.names.moved(matrix))

    def _join(self, other, manifold):
        return Solid(manifold, _names.join(manifold, self.names, other.names))

    def named(self, name):
        """
        Puts a name before those of all faces, so 'cube.top' becomes 
        'left.cube.top'. The result counts as a new solid. A name must stay 
        unique: joining two solids, or two places, with one name is an error
        """
        return Solid(*_names.rename(self.manifold, self.names, _names.check_name(name)))

    @property
    def faces(self):
        """all faces, to pick from by name: x.faces.top, or x.faces.boss.side"""
        return _names.Named(self)

    def edges(self, query):
        """
        paths (.points, .closed) of the edges that a query finds in this solid.
        It can name solids that this one was made of, as in 
        part.edges(plate.faces.top & boss.faces.side)
        """
        return query._paths(self)

    def fillet(self, query, r, sharp=40, uneven=None, fn=0):
        """
        Rounds the edges that a query finds, with radius r. Inside edges are 
        filled and outside edges cut. The new faces are named fillet.side

        sharp:  bends of more than this many degrees are edges, where a face 
                or a run of edges ends. The rest are round faces made of flats
        uneven: within one face, folds that are no deeper than this are not 
                edges, but a face that is a little uneven. r/10 by default
        fn:     flats in a full circle, as for a cylinder

        Raises FilletError if there is no such fillet
        """
        return _fillets.fillet(self, query, r, sharp, uneven, fn)

    def chamfer(self, query, r, sharp=40, uneven=None, fn=0):
        """
        As fillet, but with a flat in place of the arc. The flat goes between 
        the two places where a ball of radius r touches the faces. So how far 
        it cuts back depends on the angle of the edge: r at 90 degrees, 1.73 r 
        at 60 and 0.58 r at 120. That is r / tan(angle/2)

        Where three edges meet there is a small triangle. The new faces are 
        named chamfer.side
        """
        return _fillets.fillet(self, query, r, sharp, uneven, fn, 'chamfer')

    # TODO add visual properties (e.g. color, texture)

    def __repr__(self):
        if self.is_empty(): return 'Solid(empty)'
        return f'Solid({_range("xyz", self.bounding_box())}, volume {self.volume():.6g})'

    def _repr_mimebundle_(self, **kwargs):
        if self.is_empty():
            return None
        raw_mesh = self.to_mesh()
        verts = raw_mesh.vert_properties.astype(np.float32)
        tris = raw_mesh.tri_verts.astype(np.uint32)
        return _preview(self, lambda: display((verts, tris)), **kwargs)

    def __add__(self, other):
        return self._join(other, self.manifold + other.manifold)

    def __sub__(self, other):
        return self._join(other, self.manifold - other.manifold)

    def __and__(self, other):
        # manifold3d XOR is actually AND
        return self._join(other, self.manifold ^ other.manifold)

    def as_original(self):
        return Solid(*_names.whole(self.manifold.as_original(), 'solid'))

    def bounding_box(self):
        return self.manifold.bounding_box()

    def calculate_curvature(self, gaussian_idx: int, mean_idx: int):
        return self._with(self.manifold.calculate_curvature(gaussian_idx, mean_idx))

    def align(self, 
            xmin=None, x=None, xmax=None, 
            ymin=None, y=None, ymax=None,
            zmin=None, z=None, zmax=None):
        x0, y0, z0, x1, y1, z1 = self.bounding_box()
        dx, dy, dz = 0, 0, 0
        if xmin is not None: dx = xmin-x0
        if x is not None: dx = x-(x0+x1)/2
        if xmax is not None: dx = xmax-x1
        if ymin is not None: dy = ymin-y0
        if y is not None: dy = y-(y0+y1)/2
        if ymax is not None: dy = ymax-y1
        if zmin is not None: dz = zmin-z0
        if z is not None: dz = z-(z0+z1)/2
        if zmax is not None: dz = zmax-z1
        return self.move(dx, dy, dz)

    def decompose(self):
        return [self._with(m) for m in self.manifold.decompose()]

    def prune(self, min_volume=1e-3, largest_only=False):
        """Drop separate bodies smaller than `min_volume` (mm^3): the thin
        skins and slivers that booleans can leave where faces almost meet.
        With largest_only=True, keep only the biggest body.

        A body keeps the closed empty spaces inside it, and they don't count
        in its volume. Only those below 0.001 mm^3 are slivers too, and are
        filled. A body that floats in an empty space of another is separate."""
        # Each shell is the outside of a body, or, with a negative volume, the
        # wall of an empty space inside one
        shells = sorted(((m.volume(), m) for m in self.manifold.decompose()), key=lambda s: s[0], reverse=True)
        bodies = [[s] for s in shells if s[0] >= 0]
        for space in shells[len(bodies):]:
            if -space[0] < min(min_volume, 1e-3):
                continue
            point = _point_inside(space[1])
            # The smallest body around it. One that floats in it is smaller yet
            for body in reversed(bodies):
                volume, outside = body[0]
                if volume > -space[0] and Solid(outside).contains(point):
                    body.append(space)
                    break
        def size(body): return sum(volume for volume, _ in body)
        bodies = sorted((b for b in bodies if size(b) >= min_volume), key=size, reverse=True)
        if largest_only:
            bodies = bodies[:1]
        kept = [m for body in bodies for _, m in body]
        if not kept:
            return Solid()
        if len(kept) == len(bodies):
            return self._with(Manifold.compose(kept))
        if len(kept) == len(shells):
            return self._with(self.manifold)
        return self._with(_join_shells(kept, self.manifold.get_tolerance()))

    def contains(self, point):
        """True if `point` is inside the solid.

        Casts rays from the point to beyond the bounding box, along the
        three axes and the four cube diagonals, and counts the surface hits
        of each ray: an odd count is inside. A ray that runs through an edge
        or a vertex can count wrong, so the majority of the seven rays wins."""
        p = np.array(point, dtype=float)
        x0, y0, z0, x1, y1, z1 = self.bounding_box()
        if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and z0 <= p[2] <= z1):
            return False
        span = np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]) + 1.0
        inside = 0
        for d in _CONTAINS_RAYS:
            hits = self.manifold.ray_cast(tuple(p), tuple(p + d * span))
            inside += len(hits) % 2
        return inside > len(_CONTAINS_RAYS) // 2

    def min_gap(self, other, search_length=None):
        """Smallest distance between this solid and `other` (0 if they
        touch or overlap). The default search length covers both
        bounding boxes, so the result is the real gap."""
        if search_length is None:
            a = np.array(self.bounding_box()).reshape(2, 3)
            b = np.array(other.bounding_box()).reshape(2, 3)
            lo, hi = np.minimum(a[0], b[0]), np.maximum(a[1], b[1])
            search_length = float(np.linalg.norm(hi - lo)) + 1.0
        return self.manifold.min_gap(other.manifold, search_length)

    def genus(self):
        return self.manifold.genus()

    def surface_area(self):
        return self.manifold.surface_area()

    def volume(self):
        return self.manifold.volume()

    # old names
    get_surface_area = surface_area
    get_volume = volume

    def hull(self, *others):
        return hull(self, *others)

    def is_empty(self):
        return self.manifold.is_empty()

    def mirror(self, x=0, y=0, z=0):
        return self._moved(self.manifold.mirror((x, y, z)), _names.mirroring(x, y, z))

    def num_edge(self):
        return self.manifold.num_edge()

    def num_prop(self):
        return self.manifold.num_prop()

    def num_prop_vert(self):
        return self.manifold.num_prop_vert()
    
    def num_tri(self):
        return self.manifold.num_tri()

    def num_vert(self):
        return self.manifold.num_vert()

    def original_id(self):
        return self.manifold.original_id()

    def precision(self):
        return self.manifold.get_tolerance()

    def refine(self, n=2):
        return self._with(self.manifold.refine(n))

    def rotate(self, x=0, y=0, z=0, origin=None):
        """Rotate by x, then y, then z degrees about the world axes. With
        `origin`, rotate about that point and not about (0, 0, 0)."""
        if origin is None:
            return self._moved(self.manifold.rotate((x, y, z)), _names.rotation(x, y, z))
        ox, oy, oz = origin
        return self.move(-ox, -oy, -oz).rotate(x, y, z).move(ox, oy, oz)

    def simplify(self, tolerance=0):
        """Remove vertices that move no surface more than `tolerance` (mm):
        the extra edges that booleans and refine() leave on flat faces.
        With 0, use the tolerance of the solid (see precision())."""
        return Solid(*_names.simplify(self.manifold, self.names, tolerance))

    def project(self):
        """The outline of the solid seen from +z (its shadow on the xy
        plane), as a Shape."""
        return Shape(self.manifold.project())

    def smooth(self, n=4, min_sharp_angle=52.5, min_smoothness=0):
        """Round the faceted surface: split each edge into n parts and move
        the new vertices onto a smooth (G1) surface through the old ones.
        Edges with a dihedral angle above `min_sharp_angle` (degrees) stay
        sharp. `min_smoothness` (0 to 1) rounds the sharp edges a little."""
        return Solid(*_names.warp(self.manifold, self.names, 
            lambda m: m.smooth_out(min_sharp_angle, min_smoothness).refine(n)))
    
    def scale(self, x=1, y=1, z=1):
        return self._moved(self.manifold.scale((x, y, z)), _names.scaling(x, y, z))

    def set_properties(self, *args, **kwargs):
        raise ValueError("not implemented")

    def section(self, normal=(0, 0, 1), origin=(0, 0, 0), x_axis=None):
        """Cut with the plane through `origin` with `normal`; return a Shape.

        2D frame: `origin` maps to (0, 0), the 2D x axis is `x_axis` (default:
        the world x axis projected into the plane, or world y if normal is
        close to x), and the 2D y axis is normal x x_axis (right handed).
        With the default arguments this is the same as cross_section(s, 0)."""
        n = np.array(normal, dtype=float)
        n /= np.linalg.norm(n)
        if x_axis is None:
            x_axis = (1, 0, 0) if abs(n[0]) < 0.9 else (0, 1, 0)
        u = np.array(x_axis, dtype=float)
        u = u - (u @ n) * n
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        o = np.array(origin, dtype=float)
        rot = np.stack([u, v, n])
        m = np.column_stack([rot, -rot @ o])
        return Shape(self.manifold.transform(m).slice(0))

    def split(self, cutter):
        inter, diff = self.manifold.split(cutter.manifold)
        return self._join(cutter, inter), self._join(cutter, diff)

    def split_by_plane(self, x=0, y=0, z=0, offset=0):
        top, bottom = self.manifold.split_by_plane((x, y, z), offset)
        return self._with(top), self._with(bottom)

    def status(self):
        return self.manifold.status()

    def to_mesh(self, normal_idx=-1):
        return self.manifold.to_mesh(normal_idx)
    
    def transform(self, matrix):
        return self._moved(self.manifold.transform(matrix), np.transpose(matrix)[:, :3])

    def move(self, x=0, y=0, z=0):
        return self._moved(self.manifold.translate((x,y,z)), _names.translation(x, y, z))

    def orient(self, direction, origin=(0, 0, 0), x_axis=None):
        """Turn and move so that local +z points along `direction` and the
        local origin lands on `origin`.

        Build a part along +z (a cylinder, a hole, threads), then orient it:
            cylinder(h=10, d=3).orient((1, 1, 0), origin=(5, 0, 2))
        `x_axis` sets the roll about the axis: local +x points as close to
        it as it can (default: world z, or world x if direction is near z)."""
        z = np.array(direction, dtype=float)
        z /= np.linalg.norm(z)
        if x_axis is None:
            x_axis = (1, 0, 0) if abs(z[2]) > 0.9 else (0, 0, 1)
        x = np.array(x_axis, dtype=float)
        x = x - (x @ z) * z
        if np.linalg.norm(x) < 1e-9:
            raise ValueError('x_axis is parallel to direction')
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.column_stack([x, y, z, np.array(origin, dtype=float)])
        return self.transform(m)
    
    def trim_by_plane(self, x=0, y=0, z=0, offset=0):
        return self._with(self.manifold.trim_by_plane((x, y, z), offset))

    def warp(self, xyz_map_fn):
        return Solid(*_names.warp(self.manifold, self.names, lambda m: m.warp(xyz_map_fn)))

    def warp_batch(self, xyz_map_fn):
        return Solid(*_names.warp(self.manifold, self.names, lambda m: m.warp_batch(xyz_map_fn)))

    def refine_to_length(self, edge_len):
        m = self.manifold.to_mesh()
        verts = m.vert_properties.tolist()
        tris = m.tri_verts.tolist()
        parent = list(range(len(tris)))
        mids = {}
        i = 0
        while i < len(tris):
            tri = tris[i]
            v = [verts[i] for i in tri]
            dv = v - np.roll(v, 1, 0)
            lens = np.linalg.norm(dv, axis=-1)
            mi = np.argmax(lens)
            if lens[mi] > edge_len:
                key = (min(tri[mi],tri[mi-1]), max(tri[mi],tri[mi-1]))
                if key not in mids:
                    mididx = len(verts)
                    midv = [(v[mi][j] + v[mi-1][j])/2 for j in [0,1,2]]
                    verts += [midv]
                    mids[key] = mididx
                else:
                    mididx = mids[key]
                tri2 = [*tri]
                tri2[mi-1] = mididx
                tris += [tri2]
                parent += [parent[i]]
                tri[mi] = mididx
            else:
                i += 1

        verts = np.array(verts, np.float32)
        tris = np.array(tris, np.int32)
        return Solid(*_names.replace_mesh(self.manifold, self.names, verts, tris, np.array(parent)))

    def minkowski_sum(self, other):
        return Solid(*_names.whole(self.manifold.minkowski_sum(other.manifold).as_original(), 'minkowski'))

    def minkowski_difference(self, other):
        return Solid(*_names.whole(self.manifold.minkowski_difference(other.manifold).as_original(), 'minkowski'))

    def png(self, filename, elev=25, azim=-60, size=800, color='#6aa0c8', light=(0.4, -0.6, 0.8), max_edge=None):
        """Render to a PNG file without Jupyter or a GL context (needs
        matplotlib). elev / azim set the camera like matplotlib's view_init.
        Returns self, like stl().

        matplotlib sorts each triangle by its centre, so long thin triangles
        can show through the faces in front of them. png() first splits
        every edge longer than `max_edge` (mm). The default is 1/40 of the
        largest bounding box size. A smaller value is more accurate but
        slower. max_edge=0 does not split."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.colors as mcolors
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        except ImportError as e:
            raise ImportError('Solid.png() needs matplotlib: pip install matplotlib') from e
        m = self.manifold
        if max_edge is None:
            x0, y0, z0, x1, y1, z1 = self.bounding_box()
            max_edge = max(x1 - x0, y1 - y0, z1 - z0) / 40
        if max_edge > 0:
            m = m.refine_to_length(max_edge)
        mesh = m.to_mesh()
        verts = np.asarray(mesh.vert_properties)[:, :3]
        tris = verts[np.asarray(mesh.tri_verts)]
        n = triangle_normals(verts, np.asarray(mesh.tri_verts))
        l = np.array(light, dtype=float)
        l /= np.linalg.norm(l)
        shade = 0.3 + 0.7 * np.clip(n @ l, 0, 1)
        rgb = np.array(mcolors.to_rgb(color))
        fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
        ax = fig.add_subplot(projection='3d')
        # one collection for every triangle, so the depth sort is global
        # edges in the face colour close the antialiasing seams between triangles
        fc = rgb[None] * shade[:, None]
        ax.add_collection3d(Poly3DCollection(tris, facecolors=fc, edgecolors=fc, linewidths=0.3))
        lo, hi = verts.min(0), verts.max(0)
        mid, half = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)
        ax.set_zlim(mid[2] - half, mid[2] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        fig.savefig(filename, bbox_inches='tight')
        plt.close(fig)
        return self

    def stl(self, filename=None):
        mesh = self.to_mesh()
        tris = mesh.tri_verts
        verts = mesh.vert_properties

        header = np.zeros(21, dtype=np.uint32)
        header[20] = tris.shape[0]
        body = np.zeros(tris.shape[0], stl_dtype)
        body['norm'] = triangle_normals(verts, tris)
        body['vert'] = verts[tris].reshape(-1, 9)
        binary = header.tobytes() + body.tobytes()
        if filename:
            with open(filename, 'wb') as f:
                f.write(binary)
            return self
        else:
            return binary


    def threemf(self, filename=None, name='part', color=None):
        """Write a 3MF file with this solid as one object. See save_3mf().
        Without a filename, return the file as bytes."""
        out = save_3mf(filename, [(name, self, color)])
        return self if filename else out


class Shape:
    def __init__(self, cross_section = CrossSection()):
        self.cross_section = cross_section

    def __repr__(self):
        if self.is_empty(): return 'Shape(empty)'
        return f'Shape({_range("xy", self.bounds())}, area {self.area():.6g})'

    def _repr_mimebundle_(self, **kwargs):
        # called by jupyter to figure out how to display this object
        # we create a scene on the fly with ability to customize 
        # controls and lights, etc.
        return self.extrude(1e-9)._repr_mimebundle_(**kwargs)


    def __add__(self, other):
        return Shape(self.cross_section + other.cross_section)
    
    def __sub__(self, other):
        return Shape(self.cross_section - other.cross_section)

    def __and__(self, other):
        # manifold3d XOR is actually AND
        return Shape(self.cross_section ^ other.cross_section)
    
    def area(self):
        return self.cross_section.area()

    def bounds(self):
        """returns xmin, ymin, xmax, ymax"""
        return self.cross_section.bounds()

    def align(self, 
            xmin=None, x=None, xmax=None, 
            ymin=None, y=None, ymax=None):
        x0, y0, x1, y1 = self.bounds()
        dx, dy = 0, 0
        if xmin is not None: dx = xmin-x0
        if x is not None: dx = x-(x0+x1)/2
        if xmax is not None: dx = xmax-x1
        if ymin is not None: dy = ymin-y0
        if y is not None: dy = y-(y0+y1)/2
        if ymax is not None: dy = ymax-y1
        return self.move(dx, dy)

    def decompose(self):
        return [Shape(p) for p in self.cross_section.decompose()]

    def extrude(self, height, fn=0, twist=0, scale_top=(1,1), center=False):
        s = Solid(*_names.tag(self.cross_section.extrude(
            height,
            n_divisions=fn,
            twist_degrees=twist,
            scale_top=scale_top,
        ), 'extrude', _names.ends))
        return s.move(z=-height/2) if center else s
    
    def extrude_to(self, other, height, center=False):
        polys1 = self.to_polygons()
        assert len(polys1) == 1, 'extrude_to only supports simple polygons'
        verts1 = np.pad(polys1[0], [[0,0],[0,1]], constant_values=0)
        N1 = verts1.shape[0]
        
        polys2 = other.to_polygons()
        assert len(polys2) == 1, 'extrude_to only supports simple polygons'
        verts2 = np.pad(polys2[0], [[0,0],[0,1]], constant_values=height)

        # flip the bottom over
        tris1 = manifold3d.triangulate(polys1)
        tmp = tris1[:, 1].copy()
        tris1[:, 1] = tris1[:, 2]
        tris1[:, 2] = tmp

        # offset top vertex indices
        tris2 = manifold3d.triangulate(polys2)
        tris2 += N1

        alignment = polygon_nearest_alignment(verts1, verts2)
        alignment = [(a, b+N1) for a, b in alignment]

        # build the skirt faces
        tris3 = []
        for s in range(len(alignment)):
            i, j = alignment[s]
            pi, pj = alignment[s-1]
            if i != pi:
                tris3 += [[pi, i, pj]]
            if j != pj:
                tris3 += [[i, j, pj]]
        tris3 = np.array(tris3)

        verts = np.concatenate((verts1, verts2))
        tris = np.concatenate((tris1, tris2, tris3))
        mesh = manifold3d.Mesh(verts, tris)
        s = Solid(*_names.tag(Manifold(mesh), 'extrude', _names.ends))
        return s.move(z=-height/2) if center else s
    
    def refine_to_length(self, l):
        def refine_poly(p, l):
            pts = []
            for i in range(0, len(p)):
                d = np.linalg.norm(p[i] - p[i-1])
                n = max(1, int(np.ceil(d / l)))
                for j in range(1,n):
                    lerp = p[i-1] * (n-j) / n
                    lerp += p[i] * j / n
                    pts += [lerp]
                pts += [p[i]]
            return np.stack(pts, axis=0)
        polys = [refine_poly(p, l) for p in self.to_polygons()]
        return Shape(CrossSection(polys))

    def hull(self, *others):
        return Shape(CrossSection.batch_hull([self.cross_section, *[o.cross_section for o in others]]))
    
    def is_empty(self):
        return self.cross_section.is_empty()

    def mirror(self, x=0, y=0):
        return Shape(self.cross_section.mirror((x, y)))

    def num_contour(self):
        return self.cross_section.num_contour()

    def num_vert(self):
        return self.cross_section.num_vert()

    def offset(self, delta, join_type='miter', miter_limit=2, circular_segments=0):
        if join_type == 'round':
            join_type = manifold3d.JoinType.Round
        elif join_type == 'miter':
            join_type = manifold3d.JoinType.Miter
        elif join_type == 'square':
            join_type = manifold3d.JoinType.Square
        else:
            raise ValueError(f'{join_type=}')
        return Shape(self.cross_section.offset(
            delta, join_type, miter_limit, circular_segments
        ))

    def revolve(self, z=360, fn=0):
        m = self.cross_section.revolve(
            circular_segments=fn,
            revolve_degrees=z,
        )
        if z >= 360:
            return Solid(*_names.whole(m, 'revolve'))
        ends = _names.revolve_ends(z)
        if abs(z - 180) < 1: # both ends in one plane
            m = _names.split_flat(m, ends)
        return Solid(*_names.tag(m, 'revolve', ends))

    def rotate(self, z, origin=None):
        """Rotate by z degrees. With `origin`, rotate about that point and
        not about (0, 0)."""
        if origin is None:
            return Shape(self.cross_section.rotate(z))
        ox, oy = origin
        return self.move(-ox, -oy).rotate(z).move(ox, oy)
    
    def scale(self, x=1, y=1):
        return Shape(self.cross_section.scale((x, y)))

    def simplify(self, eps):
        return Shape(self.cross_section.simplify(eps))

    def to_polygons(self):
        return self.cross_section.to_polygons()

    def transform(self, matrix):
        return Shape(self.cross_section.transform(matrix))

    def move(self, x=0, y=0):
        return Shape(self.cross_section.translate((x,y)))

    def warp(self, xy_map_func):
        return Shape(self.cross_section.warp(xy_map_func))

    def warp_batch(self, xy_map_func):
        return Shape(self.cross_section.warp_batch(xy_map_func))
    


def get_circular_segments(radius):
    return manifold3d.get_circular_segments(radius)

def set_circular_segments(nseg):
    manifold3d.set_circular_segments(nseg)

def set_min_circular_angle(degrees):
    manifold3d.set_min_circular_angle(degrees)

def set_min_circular_edge_length(length):
    manifold3d.set_min_circular_edge_length(length)

def _flat(items):
    # accept union(a, b, c) and union([a, b, c])
    if len(items) == 1 and isinstance(items[0], (list, tuple)):
        items = items[0]
    return [x for x in items if not x.is_empty()]

def _batch(items, op):
    items = _flat(items)
    if not items:
        return Solid()
    if isinstance(items[0], Shape):
        return Shape(CrossSection.batch_boolean([s.cross_section for s in items], op))
    m = Manifold.batch_boolean([s.manifold for s in items], op)
    return Solid(m, _names.join(m, *(s.names for s in items)))

def union(*items):
    """Join many Solids (or many Shapes) in one batch operation.

    For Shapes, this is much faster than a + b + c + ... in a loop. For
    Solids the gain is smaller, because manifold already collects a chain
    of + operations. Give the items as arguments or as one list. Empty items are ignored, and no items give
    an empty Solid."""
    return _batch(items, manifold3d.OpType.Add)

def difference(base, *cutters):
    """Remove many Solids (or many Shapes) from `base` in one batch
    operation. The cutters can be arguments or one list."""
    if base.is_empty():
        return base
    return _batch([base, *_flat(cutters)], manifold3d.OpType.Subtract)

def intersection(*items):
    """The volume (or area) common to all the items, in one batch
    operation. The items can be arguments or one list."""
    if len(items) == 1 and isinstance(items[0], (list, tuple)):
        items = items[0]
    if not items or any(x.is_empty() for x in items):
        return Shape() if items and isinstance(items[0], Shape) else Solid()
    return _batch(items, manifold3d.OpType.Intersect)

def hull(*solids):
    mans = [s.manifold for s in solids]
    return Solid(*_names.whole(Manifold.batch_hull(mans), 'hull'))

def hull_points(points):
    return Solid(*_names.whole(Manifold.hull_points(points), 'hull'))

def hull2d(*shapes):
    sects = [s.cross_section for s in shapes]
    return Shape(CrossSection.batch_hull(sects))

def hull2d_points(points):
    return Shape(CrossSection.hull_points(points))

def cube(x=1, y=1, z=1, center=False):
    return Solid(*_names.tag(
        Manifold.cube((x, y, z), center=center), 'cube', _names.cube_sides))

def cylinder(h=1, d=1, r=None, center=False, fn=0, outer=False):
    r = r or d/2
    fn = fn or get_circular_segments(r)
    s = 1/np.cos(np.pi/fn) if outer else 1
    a = 180/fn if outer else 0
    return Solid(*_names.tag(Manifold.cylinder(
        h, r*s, r*s, circular_segments=fn, center=center), 'cylinder', _names.ends)).rotate(z=a)

def conic(h=1, d1=1, d2=1, r1=None, r2=None, center=False, fn=0, outer=False):
    r1 = r1 or d1/2
    r2 = r2 or d2/2
    fn = fn or get_circular_segments(max(r1,r2))
    s = 1/np.cos(np.pi/fn) if outer else 1
    a = 180/fn if outer else 0
    return Solid(*_names.tag(Manifold.cylinder(
        h, r1*s, r2*s, circular_segments=fn, center=center), 'conic', _names.ends)).rotate(z=a)

def sphere(d=1, r=None, fn=0):
    r = r or d/2
    return Solid(*_names.whole(Manifold.sphere(r, fn), 'sphere'))

def circle(d=1, r=None, fn=0, outer=False):
    r = r or d/2
    fn = fn or get_circular_segments(r)
    s = 1/np.cos(np.pi/fn) if outer else 1
    a = 180/fn if outer else 0
    return Shape(CrossSection.circle(r*s, fn).rotate(a))

def square(x=1, y=1, center=False):
    return Shape(CrossSection.square((x, y), center=center))

def polygon(points, fill_rule='even_odd'):
    if fill_rule == 'even_odd':
        fill_rule = manifold3d.FillRule.EvenOdd
    elif fill_rule == 'negative':
        fill_rule = manifold3d.FillRule.Negative
    elif fill_rule == 'non_zero':
        fill_rule = manifold3d.FillRule.NonZero
    elif fill_rule == 'positive':
        fill_rule = manifold3d.FillRule.Positive
    else:
        raise ValueError(f'{fill_rule=}')
    return Shape(CrossSection([points], fillrule=fill_rule))

def cross_section(solid, z=0):
    return Shape(solid.manifold.slice(z))

def loft(shapes, heights, match='arc'):
    """One closed Solid through 2D Shapes, each at its z in `heights`
    (in increasing order).

    Each Shape must be one outline with no holes. The point counts can be
    different. The first points of the layers are matched by distance, and
    the sides are stitched by arc length (match='arc') or by the shorter
    diagonal at each step (match='shortest'). Layers of a similar form
    give the best result: offsets of one outline, or a square to a
    circle. The result is one mesh, with no faces between the layers."""
    if len(shapes) != len(heights) or len(shapes) < 2:
        raise ValueError('loft needs two or more shapes, and one height for each')
    if any(z1 <= z0 for z0, z1 in zip(heights, heights[1:])):
        raise ValueError('loft heights must increase')
    rings = [_loft_ring(shapes[0].to_polygons())]
    for sh in shapes[1:]:
        b = _loft_ring(sh.to_polygons())
        k = int(np.argmin(np.linalg.norm(b - rings[-1][0], axis=1)))
        rings.append(np.roll(b, -k, axis=0))
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in rings])])
    verts = np.vstack([np.column_stack([r, np.full(len(r), float(z))])
                       for r, z in zip(rings, heights)])
    tris = []
    for k in range(len(rings) - 1):
        tris += _loft_stitch(rings[k], rings[k + 1], offsets[k], offsets[k + 1], match)
    bottom = manifold3d.triangulate([rings[0]])[:, ::-1] + offsets[0]
    top = manifold3d.triangulate([rings[-1]]) + offsets[-2]
    tris = np.vstack([np.array(tris), bottom, top]).astype(np.uint64)
    m = Manifold(manifold3d.Mesh64(vert_properties=verts, tri_verts=tris))
    if m.status() != manifold3d.Error.NoError:
        raise ValueError(f'loft failed: {m.status().name}')
    return Solid(*_names.tag(m, 'loft', _names.ends))

def dxf(filename=None, data=None, fn=64, on_unknown=None, spline_tol=0.005):
    """Load a DXF file (LINE, ARC, CIRCLE, LWPOLYLINE, SPLINE) as a Shape.
    Loops inside other loops become holes (even-odd fill).
    Other entity types raise ValueError; see dxf2polygons for on_unknown."""
    if data is None:
        with open(filename, encoding='latin-1') as f:
            data = f.read()
    polys = dxf2polygons(data, fn=fn, on_unknown=on_unknown, spline_tol=spline_tol)
    return Shape(CrossSection(polys, fillrule=manifold3d.FillRule.EvenOdd))

def _frames(path, closed, x_axis):
    # rotation minimising frames along the path (double reflection method)
    p = np.asarray(path, dtype=float)
    d = np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    if closed:
        t = d + np.roll(d, 1, axis=0)
    else:
        t = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
    t /= np.linalg.norm(t, axis=1)[:, None]
    if x_axis is None:
        x_axis = (1, 0, 0) if abs(t[0][2]) > 0.9 else (0, 0, 1)
    r = np.array(x_axis, dtype=float)
    r = r - (r @ t[0]) * t[0]
    if np.linalg.norm(r) < 1e-9:
        raise ValueError('x_axis is parallel to the start of the path')
    r /= np.linalg.norm(r)
    pts = np.vstack([p, p[:1]]) if closed else p
    tt = np.vstack([t, t[:1]]) if closed else t
    rs = [r]
    for i in range(len(pts) - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = v1 @ v1
        rl = rs[-1] - (2 / c1) * (v1 @ rs[-1]) * v1
        tl = tt[i] - (2 / c1) * (v1 @ tt[i]) * v1
        v2 = tt[i + 1] - tl
        c2 = v2 @ v2
        rn = rl - (2 / c2) * (v2 @ rl) * v2 if c2 > 1e-18 else rl
        rs.append(rn / np.linalg.norm(rn))
    rs = np.array(rs)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
    if closed:
        # the frame does not come back to its start: spread the error
        b0 = np.cross(t[0], rs[0])
        err = np.arctan2(rs[-1] @ b0, rs[-1] @ rs[0])
        rs, s = rs[:-1], s[:-1]
    else:
        err = 0.0
    return p, t, rs, s, err


def sweep(shape, path, twist=0, closed=False, x_axis=None):
    """Move the 2D `shape` along a 3D polyline and return the Solid it
    fills.

    path is an (N, 3) array of points. At each point, the shape lies in
    the plane at right angles to the path, with its (0, 0) on the path.
    The frame turns as little as it can along the path (a rotation
    minimising frame), so a helix or a bent tube does not twist. Shape +x
    starts along `x_axis` (default: world z, or world x if the path
    starts along z), the same as Solid.orient(). `twist` adds a turn of
    that many degrees from the start to the end. With closed=True, the
    last point joins the first and the result has no end faces.

    The shape can have holes. Use many points on a curve, and keep the
    bend radius larger than the shape, or the sides cut through each
    other."""
    p, t, r, s, err = _frames(path, closed, x_axis)
    polys = [np.asarray(q, dtype=float) for q in shape.to_polygons()]
    flat = np.vstack(polys)
    m = len(flat)
    n = len(p)
    ang = np.radians(twist) * s - err * s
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
    if closed:
        return Solid(*_names.whole(out, 'sweep'))
    return Solid(*_names.tag(out, 'sweep', _names.sweep_ends(p, t)))

def text(t, size=10, font="Helvetica", fn=8):
    polys = svg2polygons(text2svg(t, size=size, font=font), fn=fn)
    return Shape(CrossSection(polys, fillrule=manifold3d.FillRule.EvenOdd)).mirror(y=1)

def threads(d=8, h=8, pitch=1, depth_ratio=0.6, trap_scale=1, starts=1, fn=0, pitch_fn=8, lefty=False):
    fn = fn or get_circular_segments(d/2)
    d2 = d - depth_ratio * 2 * pitch
    poly = circle(r=d/2, fn=fn)
    solid = poly.cross_section.extrude(h, n_divisions=int(h/pitch*pitch_fn))
    def warp(pts):
        x, y, z = pts[:,0], pts[:,1], pts[:,2]
        tz = -z / pitch / starts
        txy = np.arctan2(y, x) / (2*np.pi)
        c = (txy - tz) * starts % 1
        c = np.abs(c - 0.5) * 2
        if trap_scale > 1:
            c = np.clip(0.5 + (c-0.5) * trap_scale, 0, 1)
        s = 1 - (d-d2)/d * c
        x *= s; y *= s
        return pts
    m = Solid(*_names.tag(solid.warp_batch(warp), 'threads', _names.ends, solid.original_id()))
    return m if lefty else m.mirror(x=1)


def mesh(verts, tris, merge=True):
    """A Solid from a triangle mesh: verts is an (N, 3) array of points and
    tris an (M, 3) array of vertex indices.

    With merge=True, vertices at the same position are joined first, so a
    mesh with duplicate vertices (one set for each triangle, as in STL)
    still closes. If the triangles wind clockwise (seen from outside), the
    winding is turned over. Raises ValueError if the mesh is not a closed
    manifold."""
    v = np.ascontiguousarray(np.asarray(verts, dtype=np.float64)[:, :3])
    t = np.ascontiguousarray(np.asarray(tris, dtype=np.uint64))
    m = manifold3d.Mesh64(vert_properties=v, tri_verts=t)
    if merge:
        m.merge()
    solid = Manifold(m)
    if solid.status() != manifold3d.Error.NoError:
        raise ValueError(f'mesh is not a closed manifold: {solid.status().name}')
    if solid.volume() < 0:
        m = manifold3d.Mesh64(vert_properties=v, tri_verts=np.ascontiguousarray(t[:, ::-1]))
        if merge:
            m.merge()
        solid = Manifold(m)
    return Solid(*_names.whole(solid, 'mesh'))

def level_set(sdf, bounds, edge_length, level=0, tolerance=-1):
    """A Solid from a signed distance function (marching tetrahedra).

    sdf(x, y, z) returns a float: positive inside, negative outside. (Many
    SDF formulas use the opposite sign; give lambda x, y, z: -f(x, y, z).)
    bounds is (xmin, ymin, zmin, xmax, ymax, zmax), the same order as
    Solid.bounding_box(). edge_length sets the grid size, and with it the
    detail and the time. A positive `level` insets the surface, and a
    negative one outsets it.

    sdf is called once for each grid point, so keep it fast."""
    return Solid(*_names.whole(Manifold.level_set(sdf, list(bounds), edge_length, level, tolerance), 'level_set'))

def load_stl(filename=None, data=None):
    if data is None:
        with open(filename, 'rb') as f:
            data = f.read()
    data = np.frombuffer(data[84:], stl_dtype)
    if len(data) == 0:
        raise ValueError('STL contains no triangles'
            + (f': {filename}' if filename else ''))
    verts = data['vert'].reshape(-1,3)
    idx = np.arange(verts.shape[0], dtype=np.uint32).reshape(-1,3)
    m = Mesh(verts, idx)
    m.merge()
    return Solid(*_names.whole(Manifold(m), 'stl'))

set_circular_segments(64) # set default


_3MF_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    '</Types>')
_3MF_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    '</Relationships>')

def _hex_color(color):
    if color is None:
        return None
    if isinstance(color, str):
        c = color.lstrip('#')
        if len(c) not in (6, 8):
            raise ValueError(f'color must be #RRGGBB or #RRGGBBAA, not {color!r}')
        return '#' + c.upper()
    rgba = [int(round(255 * min(max(float(v), 0), 1))) for v in color]
    return '#' + ''.join(f'{v:02X}' for v in rgba)

def save_3mf(filename, parts):
    """Write solids to a 3MF file (3MF core spec), each one its own object,
    so that a slicer can place, colour or assign them one by one.

    parts is a list of Solids, or of (name, Solid) or (name, Solid, color).
    color is '#RRGGBB', '#RRGGBBAA', or an (r, g, b[, a]) tuple of 0-1
    floats. The vertices are written in 64-bit precision, so the mesh
    stays closed. Empty solids are skipped. Without a filename, return
    the file as bytes."""
    objects, colors = [], []
    for k, part in enumerate(parts, start=1):
        if isinstance(part, Solid):
            part = (f'part {k}', part, None)
        name, solid, color = (tuple(part) + (None,))[:3]
        if solid.is_empty():
            continue
        objects.append((name, solid, _hex_color(color)))
        if objects[-1][2] is not None:
            colors.append(objects[-1][2])
    xml = io.StringIO()
    xml.write('<?xml version="1.0" encoding="UTF-8"?>\n'
              '<model unit="millimeter" xml:lang="en-US" '
              'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
              '<resources>')
    if colors:
        xml.write('<basematerials id="1">')
        for c in colors:
            xml.write(f'<base name={quoteattr(c)} displaycolor="{c}"/>')
        xml.write('</basematerials>')
    oid, cidx, ids = 1, 0, []
    for name, solid, color in objects:
        oid += 1
        ids.append(oid)
        mat = ''
        if color is not None:
            mat = f' pid="1" pindex="{cidx}"'
            cidx += 1
        mesh = solid.manifold.to_mesh64()
        xml.write(f'<object id="{oid}" name={quoteattr(str(name))} type="model"{mat}><mesh><vertices>')
        np.savetxt(xml, np.asarray(mesh.vert_properties)[:, :3],
                   fmt='<vertex x="%.9g" y="%.9g" z="%.9g"/>', newline='')
        xml.write('</vertices><triangles>')
        np.savetxt(xml, np.asarray(mesh.tri_verts),
                   fmt='<triangle v1="%d" v2="%d" v3="%d"/>', newline='')
        xml.write('</triangles></mesh></object>')
    xml.write('</resources><build>')
    for i in ids:
        xml.write(f'<item objectid="{i}"/>')
    xml.write('</build></model>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', _3MF_TYPES)
        z.writestr('_rels/.rels', _3MF_RELS)
        z.writestr('3D/3dmodel.model', xml.getvalue())
    if filename is None:
        return buf.getvalue()
    with open(filename, 'wb') as f:
        f.write(buf.getvalue())
