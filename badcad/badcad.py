import manifold3d
from manifold3d import Manifold, CrossSection, Mesh
from . import engines as _engines
from .engines import EngineError, engine
import numpy as np
import io
import zipfile
from xml.sax.saxutils import quoteattr
from .display import display
from .normals import triangle_normals
from .loft import polygon_nearest_alignment
from .path import PolyPath, Arc, Curve, arc, bezier, helix, spline
from .text import text2svg, text2outlines
from .svg import svg2polygons, svg2outlines
from .dxf import dxf2polygons, dxf2outlines
from . import names as _names
from .names import NameConflict, NameNotFound
from .names import FilletError

stl_dtype = np.dtype([('norm',np.float32,3),('vert',np.float32,9),('pad',np.int8,2)])

# ray directions for Solid.contains(): the axes and the cube diagonals
_CONTAINS_RAYS = [np.array(d, dtype=float) / np.linalg.norm(d) for d in
                  [(1, 0, 0), (0, 1, 0), (0, 0, 1),
                   (1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)]]

def _range(names, box):
    n = len(names)
    return ', '.join(f'{a} {lo:.6g}..{hi:.6g}' for a, lo, hi in zip(names, box[:n], box[n:]))

def _preview(thing, draw, **kwargs):
    try:
        return draw()._repr_mimebundle_(**kwargs)
    except ModuleNotFoundError as e:
        if e.name not in ('pythreejs', 'IPython'): raise
        return {'text/plain': f'{thing!r}\nfor 3d previews: pip install {e.name.lower()}'}

# wrapper for Manifold
# adds jupyter preview & tweaks API
class Solid:
    """A 3D body. `Solid()` is empty. To wrap a backend body, pass it as
    `manifold`; `names` is the internal face table.

    Combine solids from the same engine with `a + b` (union), `a - b`
    (difference) or `a & b` (intersection). These and transformations
    return new solids. For mesh-only operations on an exact body, call
    `meshed()` first."""
    def __init__(self, manifold = None, names = None):
        if manifold is None: manifold = _engines.current().empty()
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

    def _join(self, other, op):
        _engines.same(self.manifold, other.manifold)
        manifold = op(self.manifold, other.manifold)
        return Solid(manifold, _names.join(manifold, self.names, other.names))

    @property
    def engine(self):
        """The engine that owns this body, independent of the current `engine()` setting."""
        return _engines.of(self.manifold).NAME

    def meshed(self):
        """Return a manifold version of this body, preserving face names. Curved surfaces become triangles."""
        return Solid(_engines.of(self.manifold).meshed(self.manifold), self.names)

    def step(self, filename):
        """Write this OpenCascade solid to a STEP file and return the solid."""
        save_step(filename, [self])
        return self

    def named(self, name):
        """Prefix all face names with `name`, a public Python identifier.
        For example, `cube().named('lid')` has a face `lid.cube.top`.
        Joining two different parts or placements with the same explicit name
        raises `NameConflict`."""
        return Solid(*_names.rename(self.manifold, self.names, _names.check_name(name)))

    @property
    def faces(self):
        """Select faces by words in their name, in order. `part.faces.boss.top`
        and `part.faces['boss.top']` both match `boss.cylinder.top`.
        Call `part.faces(query)` to find faces inherited from another solid.
        See `names.Faces` for query operators.

        ```py
        plate = cube(20, 20, 4)
        hole = cylinder(h=4, d=6).move(10, 10)
        part = plate - hole
        wall = part.faces(hole.faces.side)
        rim = plate.faces.top & hole.faces.side
        paths = part.edges(rim)
        ```"""
        return _names.Named(self)

    def edges(self, query):
        """Evaluate a face or edge query on this solid. Return a list of `names.EdgePath` objects."""
        return query._paths(self)

    def fillet(self, query, r=None, sharp=40, uneven=None, fn=0):
        """Round selected edges, cutting outside corners and filling inside ones.
        The new faces are named `fillet.side`. Raises `FilletError` if the
        fillet cannot be made.

        - `query`: edges, or faces for their surrounding edges.
        - `r`: radius for edges without an explicit size (`query @ radius`).
        - `sharp`: angle in degrees above which a bend ends a run of edges.
        - `uneven`: ignore folds this shallow within a face (default `r/10`).
        - `fn`: mesh segments per full circle, or 0 for automatic resolution.

        ```py
        block = cube(30, 20, 8)
        rounded = block.fillet(block.faces.top, r=2)
        ```"""
        return _engines.of(self.manifold).fillet(self, query, r, sharp, uneven, fn)

    def chamfer(self, query, r=None, sharp=40, uneven=None, fn=0, join_type='round', miter_limit=None):
        """Bevel selected edges. Like `fillet()`, but cuts a flat face named
        `chamfer.side` at distance `r` along both adjacent faces. Assign a
        size to each face for an asymmetric bevel.

        - `join_type`: how the bevel turns an inside corner, as at the rim of
          a pocket. `round` goes round it as a cone, at the same distance as
          along the edges. `miter` runs the flats on until they meet.
        - `miter_limit`: with `miter`, corners where the flats would meet further
          out than this many times the size are round. With 2, those are the
          ones under 60 degrees. By default there is no limit.

        ```py
        block = cube(30, 20, 8)
        bevel = block.chamfer(block.faces.top @ 5 & block.faces.front @ 2)
        pocket = block - cube(10, 10, 20).move(5, 5, 4)
        mouth = pocket.chamfer(pocket.faces.sharp().near(10, 5, 8), 1, join_type='miter')
        ```"""
        if join_type not in ('round', 'miter'): raise ValueError(f"join_type is 'round' or 'miter', not {join_type!r}")
        if miter_limit is None: miter_limit = np.inf
        if not miter_limit >= 1: raise ValueError(f'miter_limit is 1 or more, not {miter_limit}')
        most = miter_limit if join_type == 'miter' else 1
        return _engines.of(self.manifold).fillet(self, query, r, sharp, uneven, fn, 'chamfer', most)

    # TODO add visual properties (e.g. color, texture)

    def __repr__(self):
        if self.is_empty(): return 'Solid(empty)'
        parts = f'{self.num_tri()} triangles' if self.engine == 'manifold' else f'{self.manifold.faces.Extent()} faces'
        return f'Solid({_range("xyz", self.bounding_box())}, volume {self.volume():.6g}, {parts})'

    def _repr_mimebundle_(self, **kwargs):
        if self.is_empty():
            return None
        raw_mesh = self.meshed().to_mesh()
        verts = raw_mesh.vert_properties.astype(np.float32)
        tris = raw_mesh.tri_verts.astype(np.uint32)
        return _preview(self, lambda: display((verts, tris)), **kwargs)

    def __add__(self, other):
        return self._join(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._join(other, lambda a, b: a - b)

    def __and__(self, other):
        # manifold3d XOR is actually AND
        return self._join(other, lambda a, b: a ^ b)

    def as_original(self):
        """Give this body a fresh mesh identity and replace its face history with `solid.side`."""
        return Solid(*_names.whole(self.manifold.as_original(), 'solid'))

    def bounding_box(self):
        """Return `(xmin, ymin, zmin, xmax, ymax, zmax)` in world coordinates."""
        return self.manifold.bounding_box()

    def calculate_curvature(self, gaussian_idx: int, mean_idx: int):
        """Store Gaussian and mean curvature in the specified mesh property channels. Use -1 to skip either."""
        return self._with(self.manifold.calculate_curvature(gaussian_idx, mean_idx))

    def align(self, 
            xmin=None, x=None, xmax=None, 
            ymin=None, y=None, ymax=None,
            zmin=None, z=None, zmax=None):
        """Translate by specifying a minimum, center or maximum coordinate per axis.
        Unspecified axes stay put. For example, `part.align(x=0, y=0, zmin=0)`
        centers the bounding box over the origin and rests it on the xy plane."""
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
        """Return disconnected components as separate solids. For filtering small fragments use `prune()`."""
        return [self._with(m) for m in self.manifold.decompose()]

    def prune(self, min_volume=1e-3, largest_only=False):
        """Drop separate bodies smaller than `min_volume` (mm^3): the thin
        skins and slivers that booleans can leave where faces almost meet.
        With largest_only=True, keep only the biggest body.

        A body keeps the closed empty spaces inside it, and they don't count
        in its volume. Only those below 0.001 mm^3 are slivers too, and are
        filled. A body that floats in an empty space of another is separate."""
        return self._with(_engines.of(self.manifold).prune(self.manifold, min_volume, largest_only))

    def contains(self, point):
        """True if `point` is inside the solid.

        Casts rays from the point to beyond the bounding box, along the
        three axes and the four cube diagonals, and counts the surface hits
        of each ray: an odd count is inside. A ray that runs through an edge
        or a vertex can count wrong, so the majority of the seven rays wins."""
        if hasattr(type(self.manifold), 'contains'): return self.manifold.contains(point)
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
        """Count handles (through holes) of a connected closed mesh. Decompose disconnected meshes first."""
        return self.manifold.genus()

    def surface_area(self):
        """Return total surface area, including the walls of enclosed cavities."""
        return self.manifold.surface_area()

    def volume(self):
        """Return the volume occupied by material, excluding cavities."""
        return self.manifold.volume()

    # old names
    get_surface_area = surface_area
    get_volume = volume

    def slice(self, z=0):
        """The cut of the solid at height z, as a Shape. The same as
        cross_section(solid, z)."""
        return cross_section(self, z)

    def mesh_arrays(self):
        """The triangle mesh of the solid as two numpy arrays, for mesh() or
        other libraries: the vertex positions (N, 3) in 64-bit precision, and
        the vertex indices of each triangle (M, 3)."""
        m = self.meshed().manifold.to_mesh64()
        return np.array(m.vert_properties)[:, :3], np.array(m.tri_verts)

    def hull(self, *others):
        """Return the convex hull of this solid and any additional solids."""
        return hull(self, *others)

    def is_empty(self):
        """Whether this solid contains no geometry."""
        return self.manifold.is_empty()

    def mirror(self, x=0, y=0, z=0):
        """Reflect across the plane through the origin with nonzero normal `(x, y, z)`. Use `x=1` to flip x."""
        return self._moved(self.manifold.mirror((x, y, z)), _names.mirroring(x, y, z))

    def num_edge(self):
        """Count mesh edges, including diagonals between coplanar triangles."""
        return self.manifold.num_edge()

    def num_prop(self):
        """Count scalar property channels per vertex, excluding position."""
        return self.manifold.num_prop()

    def num_prop_vert(self):
        """Count property vertices. A position can have multiple values across a seam."""
        return self.manifold.num_prop_vert()
    
    def num_tri(self):
        """Count mesh triangles."""
        return self.manifold.num_tri()

    def num_vert(self):
        """Count geometric mesh vertices."""
        return self.manifold.num_vert()

    def original_id(self):
        """Return the manifold original ID, or -1 for a product of operations."""
        return self.manifold.original_id()

    def precision(self):
        """Return the mesh tolerance used to merge nearly coincident geometry."""
        return self.manifold.get_tolerance()

    def refine(self, n=2):
        """Split each triangle into `n²` triangles. Refine before a nonlinear `warp()` to capture bends."""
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
        With 0, use the tolerance of the solid (see precision()).

        The opencascade engine has no such vertices. There, this joins the
        pieces of a face that was cut apart, and ignores `tolerance`. Faces
        of different solids stay apart, so that queries still find them.
        step() joins those too."""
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
        """Multiply coordinates by the respective factors about the origin. For uniform scaling pass all three."""
        return self._moved(self.manifold.scale((x, y, z)), _names.scaling(x, y, z))

    def set_properties(self, *args, **kwargs):
        """Not implemented. Always raises `ValueError`."""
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
        """Return `(self & cutter, self - cutter)` in one operation."""
        _engines.same(self.manifold, cutter.manifold)
        inter, diff = self.manifold.split(cutter.manifold)
        return self._join(cutter, lambda *_: inter), self._join(cutter, lambda *_: diff)

    def split_by_plane(self, x=0, y=0, z=0, offset=0):
        """Cut with a plane normal to `(x, y, z)`, displaced by `offset` along
        the unit normal. Return the positive side first, then the negative.

        ```py
        cap, base = cube(10, 10, 8).split_by_plane(z=1, offset=6)
        ```"""
        top, bottom = self.manifold.split_by_plane((x, y, z), offset)
        return self._with(top), self._with(bottom)

    def status(self):
        """Return the backend status code. A valid manifold reports `manifold3d.Error.NoError`."""
        return self.manifold.status()

    def to_mesh(self, normal_idx=-1):
        """Return the backend mesh with vertex properties. `normal_idx` locates normal channels; -1 disables them."""
        return self.manifold.to_mesh(normal_idx)
    
    def transform(self, matrix):
        """Apply a 3×4 affine matrix: three linear columns followed by a translation column."""
        return self._moved(self.manifold.transform(matrix), np.transpose(matrix)[:, :3])

    def move(self, x=0, y=0, z=0):
        """Translate by `(x, y, z)` in world coordinates."""
        return self._moved(self.manifold.translate((x,y,z)), _names.translation(x, y, z))

    def orient(self, direction, origin=(0, 0, 0), x_axis=None):
        """Turn and move so that local +z points along `direction` and the
        local origin lands on `origin`.

        Build a part along +z (a cylinder, a hole, threads), then orient it:

        ```py
        pin = cylinder(h=10, d=3).orient((1, 1, 0), origin=(5, 0, 2))
        ```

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
        """Keep the positive side of the plane described by `split_by_plane()`."""
        return self._with(self.manifold.trim_by_plane((x, y, z), offset))

    def warp(self, xyz_map_fn):
        """Map each mesh vertex through `xyz_map_fn(point)`. Return three coordinates; avoid self-intersections."""
        return Solid(*_names.warp(self.manifold, self.names, lambda m: m.warp(xyz_map_fn)))

    def warp_batch(self, xyz_map_fn):
        """Like `warp()`, but the callback receives an (N, 3) array and returns an array of the same shape."""
        return Solid(*_names.warp(self.manifold, self.names, lambda m: m.warp_batch(xyz_map_fn)))

    def refine_to_length(self, edge_len):
        """Bisect long triangle edges until none exceeds the positive length `edge_len`."""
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
        """Sweep `other` by every translation in this solid. A ball centered at zero expands and rounds it."""
        return Solid(*_names.whole(self.manifold.minkowski_sum(other.manifold).as_original(), 'minkowski'))

    def minkowski_difference(self, other):
        """Return positions where `other` fits entirely inside this solid. A centered ball erodes it."""
        return Solid(*_names.whole(self.manifold.minkowski_difference(other.manifold).as_original(), 'minkowski'))

    def png(self, filename, elev=25, azim=-60, size=800, color='#6aa0c8', light=(0.4, -0.6, 0.8), max_edge=None):
        """Render to a PNG file without Jupyter or a GL context.
        elev / azim set the camera like matplotlib's view_init.
        Returns self, like stl().

        matplotlib sorts each triangle by its centre, so long thin triangles
        can show through the faces in front of them. png() first splits
        every edge longer than `max_edge` (mm). The default is 1/40 of the
        largest bounding box size. A smaller value is more accurate but
        slower. max_edge=0 does not split."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        m = self.meshed().manifold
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
        """Write a binary STL file and return this solid. Without a filename, return the STL bytes."""
        mesh = self.meshed().to_mesh()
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
    """A region in the xy plane, possibly disconnected or with holes.
    `Shape()` is empty. Pass a backend cross section to wrap it directly.
    Use `+`, `-` and `&` for union, difference and intersection.
    Use `extrude()` or `revolve()` to turn a profile into a `Solid`."""
    def __init__(self, cross_section = None):
        self.cross_section = _engines.current().empty_shape() if cross_section is None else cross_section

    def __repr__(self):
        if self.is_empty(): return 'Shape(empty)'
        return f'Shape({_range("xy", self.bounds())}, area {self.area():.6g})'

    def _repr_mimebundle_(self, **kwargs):
        # called by jupyter to figure out how to display this object
        # we create a scene on the fly with ability to customize 
        # controls and lights, etc.
        return self.extrude(1e-9)._repr_mimebundle_(**kwargs)


    def __add__(self, other):
        _engines.same(self.cross_section, other.cross_section)
        return Shape(self.cross_section + other.cross_section)
    
    def __sub__(self, other):
        _engines.same(self.cross_section, other.cross_section)
        return Shape(self.cross_section - other.cross_section)

    def __and__(self, other):
        # manifold3d XOR is actually AND
        _engines.same(self.cross_section, other.cross_section)
        return Shape(self.cross_section ^ other.cross_section)
    
    def area(self):
        """Return the filled area, excluding holes."""
        return self.cross_section.area()

    def bounds(self):
        """Return `(xmin, ymin, xmax, ymax)`."""
        return self.cross_section.bounds()

    def align(self, 
            xmin=None, x=None, xmax=None, 
            ymin=None, y=None, ymax=None):
        """Translate a bounding-box minimum, midpoint or maximum to a target coordinate on each specified axis."""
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
        """Return a list of connected shapes, each with its own holes."""
        return [Shape(p) for p in self.cross_section.decompose()]

    def extrude(self, height, fn=0, twist=0, scale_top=(1,1), center=False):
        """Make a `Solid` by pulling the shape along +z. `center=True` puts
        half the height below z=0. `twist` rotates the top in degrees and
        `scale_top` scales it in x and y about the origin. Increase `fn` for
        more intermediate layers as the profile twists.

        ```py
        post = square(8, 8, center=True).extrude(30, twist=90, fn=24)
        ```"""
        s = Solid(*_names.tag(self.cross_section.extrude(
            height,
            n_divisions=fn,
            twist_degrees=twist,
            scale_top=scale_top,
        ), 'extrude', _names.ends))
        return s.move(z=-height/2) if center else s
    
    def extrude_to(self, other, height, center=False):
        """Join this profile at z=0 to `other` at `height`. Each must be one polygon without holes. For more layers see `loft()`."""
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
        """Subdivide polygon edges into segments no longer than `l`. Use a positive length."""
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
        return polygons(polys, 'positive')

    def hull(self, *others):
        """Return the convex hull of this shape and any additional shapes."""
        return hull2d(self, *others)
    
    def is_empty(self):
        """Whether this shape has no contours."""
        return self.cross_section.is_empty()

    def mirror(self, x=0, y=0):
        """Reflect across the line through the origin with normal `(x, y)`. Use `y=1` to flip y."""
        return Shape(self.cross_section.mirror((x, y)))

    def num_contour(self):
        """Count closed contours, including holes."""
        return self.cross_section.num_contour()

    def num_vert(self):
        """Count vertices across all contours."""
        return self.cross_section.num_vert()

    def offset(self, delta, join_type='miter', miter_limit=2, circular_segments=0):
        """Expand by `delta` or shrink with a negative value. Holes change in
        the opposite direction. Choose `miter`, `square` or `round` joins.
        `miter_limit` caps corner extension relative to the offset distance;
        `circular_segments` sets segments per circle for round joins.

        ```py
        outline = square(20, 10).offset(2, 'round')
        wall = (outline - outline.offset(-1)).extrude(6)
        ```"""
        kinds = {'round': manifold3d.JoinType.Round, 'miter': manifold3d.JoinType.Miter, 'square': manifold3d.JoinType.Square}
        if join_type not in kinds: raise ValueError(f'{join_type=}')
        join_type = kinds[join_type]
        return Shape(self.cross_section.offset(
            delta, join_type, miter_limit, circular_segments
        ))

    def revolve(self, z=360, fn=0):
        """Spin the profile about its y axis through `z` degrees. In the result,
        x is radius and y becomes height along z. Use the positive-x half-plane.
        `fn` sets the mesh segment count.

        ```py
        torus = circle(r=2).move(x=8).revolve()
        ```"""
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
        """Scale about the origin by independent x and y factors."""
        return Shape(self.cross_section.scale((x, y)))

    def simplify(self, eps):
        """Remove redundant contour vertices within the distance tolerance `eps`."""
        return Shape(self.cross_section.simplify(eps))

    def to_polygons(self):
        """Return one array of (x, y) points per contour, including holes. Curves become segments."""
        return self.cross_section.to_polygons()

    def transform(self, matrix):
        """Apply a 2×3 affine matrix. The last column is the translation."""
        return Shape(self.cross_section.transform(matrix))

    def move(self, x=0, y=0):
        """Translate by `(x, y)`."""
        return Shape(self.cross_section.translate((x,y)))

    def warp(self, xy_map_func):
        """Map each vertex through `xy_map_func(point)`, which returns a new (x, y) pair."""
        return Shape(self.cross_section.warp(xy_map_func))

    def warp_batch(self, xy_map_func):
        """Batch version of `warp()` for (N, 2) arrays. manifold3d 3.5 can ignore the return value; prefer `warp()`."""
        return Shape(self.cross_section.warp_batch(xy_map_func))
    


def get_circular_segments(radius):
    """Return the current automatic segment count for a circle of this radius."""
    return manifold3d.get_circular_segments(radius)

def set_circular_segments(nseg):
    """Override automatic circle resolution globally. Pass 0 to restore angle and edge length limits."""
    manifold3d.set_circular_segments(nseg)

def set_min_circular_angle(degrees):
    """Set the minimum angle per segment, in degrees. Smaller angles allow finer circles."""
    manifold3d.set_min_circular_angle(degrees)

def set_min_circular_edge_length(length):
    """Set the minimum segment length for automatic resolution. Smaller values allow finer small circles."""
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
        for s in items[1:]: _engines.same(items[0].cross_section, s.cross_section)
        return Shape(_engines.of(items[0].cross_section).boolean_shapes([s.cross_section for s in items], op))
    for s in items[1:]: _engines.same(items[0].manifold, s.manifold)
    m = _engines.of(items[0].manifold).boolean([s.manifold for s in items], op)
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
    """The smallest convex `Solid` enclosing all the supplied solids. Pass them as separate arguments."""
    e = _engines.of(solids[0].manifold)
    return Solid(*_names.whole(e.hull([s.manifold for s in solids]), 'hull'))

def hull_points(points):
    """Build a convex `Solid` enclosing the supplied (x, y, z) points."""
    return Solid(*_names.whole(_engines.current().hull_points(points), 'hull'))

def hull2d(*shapes):
    """The smallest convex `Shape` enclosing all the supplied shapes.
    OpenCascade supports lines and circular arcs here, not general curves.

    ```py
    end = circle(d=6)
    slot = hull2d(end, end.move(x=20))
    ```"""
    e = _engines.of(shapes[0].cross_section)
    return Shape(e.hull_shapes([s.cross_section for s in shapes]))

def hull2d_points(points):
    """Build a convex `Shape` enclosing the supplied (x, y) points."""
    return Shape(_engines.current().hull_points_2d(points))

def cube(x=1, y=1, z=1, center=False):
    """A box with side lengths `x`, `y`, `z`. Its minimum corner is at the
    origin unless `center=True`, which puts the center there instead.

    Face names: `left` / `right` along x, `front` / `back` along y and
    `bottom` / `top` along z, in order of increasing coordinate."""
    return Solid(*_names.tag(_engines.current().cube(x, y, z, center), 'cube', _names.cube_sides))

def cylinder(h=1, d=1, r=None, center=False, fn=0, outer=False):
    """A cylinder along +z, from 0 to `h`, or from `-h/2` to `h/2` if centered.
    Give the diameter `d` or a positive radius `r`, which takes precedence.

    On a mesh, `fn` sets the side count (0 for automatic). By default the
    corners lie on the circle. Use `outer=True` to put the flats on the
    circle instead, so a round shaft fits through a polygonal hole.

    ```py
    washer = cylinder(h=2, d=20) - cylinder(h=2, d=8, outer=True)
    ```"""
    r = d/2 if r is None else r
    return Solid(*_names.tag(_engines.current().conic(h, r, r, center, fn, outer), 'cylinder', _names.ends))

def conic(h=1, d1=1, d2=1, r1=None, r2=None, center=False, fn=0, outer=False):
    """A cone or frustum along +z. Set the bottom size with `d1` or `r1`
    and the top with `d2` or `r2`. Use `d2=0` or `r2=0` for a point. Centering and
    mesh resolution work as in `cylinder()`.

    ```py
    countersink = conic(h=3, d1=4, d2=10)
    ```"""
    return Solid(*_names.tag(_engines.current().conic(h, d1/2 if r1 is None else r1, d2/2 if r2 is None else r2, center, fn, outer), 'conic', _names.ends))

def sphere(d=1, r=None, fn=0):
    """A ball centered at the origin. Give diameter `d` or radius `r`. On a mesh, `fn` sets equatorial resolution."""
    return Solid(*_names.whole(_engines.current().sphere(d/2 if r is None else r, fn), 'sphere'))

def circle(d=1, r=None, fn=0, outer=False):
    """A disk at the origin. Diameter, radius, segment count and `outer` work as in `cylinder()`."""
    return Shape(_engines.current().circle(d/2 if r is None else r, fn, outer))

def ellipse(x=2, y=1, fn=0):
    """An ellipse centered at the origin with full width `x` and height `y`."""
    return Shape(_engines.current().ellipse(x, y, fn))

def square(x=1, y=1, center=False):
    """A rectangle from (0, 0) to (x, y), or centered on (0, 0) with `center=True`."""
    return Shape(_engines.current().square(x, y, center))

def polygon(points, fill_rule='even_odd'):
    """Close a contour of (x, y) points to make a `Shape`. Mix in `arc()`,
    `bezier()` or `spline()` segments. A straight line joins each pair of
    consecutive endpoints that differ. See `polygons()` for fill rules.

    ```py
    tab = polygon([(0, 0), (20, 0), arc((20, 5), (15, 10), r=5), (0, 10)])
    ```"""
    return polygons([points], fill_rule)

def polygons(outlines, fill_rule='even_odd'):
    """Make one `Shape` from several contours in the format of `polygon()`.

    - `even_odd`: fill where the winding count is odd. Nested loops make holes.
    - `non_zero`: fill wherever the signed winding count isn't zero.
    - `positive` or `negative`: fill only where the count has that sign.
      Counterclockwise loops count as positive."""
    rules = {'even_odd': manifold3d.FillRule.EvenOdd, 'negative': manifold3d.FillRule.Negative, 
        'non_zero': manifold3d.FillRule.NonZero, 'positive': manifold3d.FillRule.Positive}
    if fill_rule not in rules: raise ValueError(f'{fill_rule=}')
    return Shape(_engines.current().polygons(outlines, rules[fill_rule]))

def cross_section(solid, z=0):
    """Return the `Shape` cut by the horizontal plane at `z`. For tilted planes use `Solid.section()`."""
    return Shape(solid.manifold.slice(z))

def loft(shapes, heights, match='arc'):
    """One closed Solid through 2D Shapes, each at its z in `heights`
    (in increasing order).

    Each Shape must be one outline with no holes. The point counts can be
    different. The first points of the layers are matched by distance, and
    the sides are stitched by arc length (match='arc') or by the shorter
    diagonal at each step (match='shortest'). Layers of a similar form
    give the best result: offsets of one outline, or a square to a
    circle. The result is one mesh, with no faces between the layers.
    The opencascade engine matches the corners itself, and ignores `match`."""
    if len(shapes) != len(heights) or len(shapes) < 2:
        raise ValueError('loft needs two or more shapes, and one height for each')
    if any(z1 <= z0 for z0, z1 in zip(heights, heights[1:])):
        raise ValueError('loft heights must increase')
    e = _engines.of(shapes[0].cross_section)
    return Solid(*_names.tag(e.loft([s.cross_section for s in shapes], heights, match), 'loft', _names.ends))

def dxf(filename=None, data=None, fn=64, on_unknown=None, spline_tol=0.005):
    """Load a DXF file (LINE, ARC, CIRCLE, LWPOLYLINE, SPLINE) as a Shape.
    Loops inside other loops become holes (even-odd fill).
    Other entity types raise ValueError; see dxf2polygons for on_unknown."""
    if data is None:
        with open(filename, encoding='latin-1') as f:
            data = f.read()
    polys = dxf2outlines(data, fn=fn, on_unknown=on_unknown, spline_tol=spline_tol)
    return polygons(polys)

def _frames(path, closed, x_axis, ends=None):
    # rotation minimising frames along the path (double reflection method)
    p = np.asarray(path, dtype=float)
    d = np.diff(np.vstack([p, p[:1]]) if closed else p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    if closed:
        t = d + np.roll(d, 1, axis=0)
    else:
        t = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
    if ends:    # the directions of a curve there, which its first and last flats only come near
        t[0], t[-1] = ends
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

    path is an (N, 3) array of points, or a curve in space: a helix(), or a 
    spline() or bezier() of 3D points. At each point, the shape lies in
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
    e = _engines.of(shape.cross_section)
    if not hasattr(path, 'at'):
        p, t, r, s, err = _frames(path, closed, x_axis)
    else:
        if closed: raise ValueError('closed is for a path of points')
        # The start of the curve says where the shape's x goes
        points = np.array(_engines.flat_path(path))
        p, t, r, s, err = _frames(points, closed, x_axis, (path.at(1e-6) - path.at(0), path.at(1) - path.at(1 - 1e-6)))
        if e.NAME != 'manifold':
            if twist: raise EngineError(f'the {e.NAME} engine has no sweep() with a twist along a curve')
            return Solid(*_names.tag(e.sweep_curve(shape.cross_section, path, r[0]), 'sweep', None))
    m = e.sweep(shape.cross_section, p, t, r, np.radians(twist) * s - err * s, closed)
    if closed:
        return Solid(*_names.whole(m, 'sweep'))
    return Solid(*_names.tag(m, 'sweep', _names.sweep_ends(p, t)))

def text(t, size=10, font="Helvetica", fn=8):
    """Return glyph outlines as a `Shape`, with y pointing up. `size` is the
    font size, not the measured letter height. `fn` controls subdivisions
    per Bézier segment.

    `font` is a family that is installed, and can end in a weight and style:
    `'DejaVu Sans Bold'`. `'sans-serif'`, `'serif'` and `'monospace'` are the
    same DejaVu fonts everywhere, because matplotlib brings them along."""
    return polygons(text2outlines(t, size=size, font=font, fn=fn))

def threads(d=8, h=8, pitch=1, depth_ratio=0.6, trap_scale=1, starts=1, fn=0, pitch_fn=8, lefty=False):
    """A threaded mesh of outside diameter `d` and height `h`, along +z.
    The radial depth is `depth_ratio * pitch`. One turn advances by
    `starts * pitch`. Set `lefty=True` for a left-hand thread.

    `trap_scale=1` gives a triangular profile; larger values flatten the
    crests and roots. `fn` controls resolution around the axis and `pitch_fn`
    controls subdivisions per pitch along it. Returns a manifold solid."""
    fn = fn or get_circular_segments(d/2)
    d2 = d - depth_ratio * 2 * pitch
    poly = CrossSection.circle(d/2, fn)
    solid = poly.extrude(h, n_divisions=int(h/pitch*pitch_fn))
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


def mesh(verts, tris, merge=True, check=True, dtype=np.float64):
    """A Solid from a triangle mesh: verts is an (N, 3) array of points and
    tris an (M, 3) array of vertex indices.

    With merge=True, vertices at the same position are joined first, so a
    mesh with duplicate vertices (one set for each triangle, as in STL)
    still closes. A mesh that is not a closed manifold raises ValueError.
    With check=True, a mesh that winds clockwise (seen from outside) is
    turned over. check=False keeps the winding as it is, and does not
    calculate the volume. dtype=np.float32 stores the points in single
    precision, as STL files do."""
    if np.dtype(dtype) == np.float32:
        make, ttype = manifold3d.Mesh, np.uint32
    elif np.dtype(dtype) == np.float64:
        make, ttype = manifold3d.Mesh64, np.uint64
    else:
        raise ValueError(f'{dtype=}: use np.float32 or np.float64')
    v = np.array(np.asarray(verts, dtype=dtype)[:, :3], order="C")
    t = np.array(tris, dtype=ttype, order="C")
    m = make(vert_properties=v, tri_verts=t)
    if merge:
        m.merge()
    solid = Manifold(m)
    if solid.status() != manifold3d.Error.NoError:
        raise ValueError(f'mesh is not a closed manifold: {solid.status().name}')
    if check and solid.volume() < 0:
        m = make(vert_properties=v, tri_verts=np.ascontiguousarray(t[:, ::-1]))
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
    """Read a binary STL file or its bytes (`data`) into a manifold `Solid`. ASCII STL is not supported."""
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
        mesh = solid.meshed().manifold.to_mesh64()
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

def load_step(filename):
    """All that is in a STEP file, as one Solid. Its faces are named step.face1, step.face2 and 
    so on. See load_step_parts() for its parts one by one"""
    out, n = [], 1
    for _, shapes, _ in _read_step(filename):
        out.append(_step_solid(shapes, n))
        n += len(out[-1][1])
    return out[0][0] if len(out) == 1 else union(*(s for s, _ in out))

def load_step_parts(filename):
    """The parts in a STEP file, each where it stands, as a list of (name, Solid, color). It can go 
    right back into save_step() or save_3mf()"""
    return [(name, _step_solid(shapes)[0], color) for name, shapes, color in _read_step(filename)]

def _read_step(filename):
    try: from .engines import opencascade
    except ModuleNotFoundError as e: raise ImportError('STEP files need opencascade: pip install badcad[opencascade]') from e
    return opencascade.read_step(filename)

def _step_solid(shapes, first=1):
    from .engines import opencascade
    body = opencascade.numbered(shapes, first)
    solid = Solid(*_names.tag(body, 'step', None))
    return solid if _engines.engine() == 'opencascade' else solid.meshed(), body.labels

def save_step(filename, parts):
    """Write solids of the opencascade engine to a STEP file, with exact surfaces, 
    for other CAD programs. parts is a list as for save_3mf()"""
    rows = []
    for k, part in enumerate(parts, start=1):
        if isinstance(part, Solid): part = (f'part {k}', part, None)
        name, solid, color = (tuple(part) + (None,))[:3]
        if solid.engine != 'opencascade':
            raise EngineError(f'{name} is made of triangles, and a STEP file needs exact surfaces. Build it after badcad.engine("opencascade")')
        if not solid.is_empty(): rows.append((name, solid.manifold, _hex_color(color)))
    from .engines import opencascade
    opencascade.save_step(filename, rows)
