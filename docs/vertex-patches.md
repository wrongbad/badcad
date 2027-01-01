# Fillet sweeps and vertex patches

Design for the manifold engine. Keep the public edge query, radius, sharp
threshold, tessellation and face names. Chamfers stay on their existing path.

## Split the work at a profile

Walk selected half-edges in cyclic order around each vertex using the mesh
adjacency in _Net. Merge smooth continuations into runs. Each run owns a
sweep between two stations. For a planar pair the ball center follows the
intersection of the signed offset planes. For changing supports use the
contact tracing in rolling.py. The sign selects the side of the solid.

A station contains ordered mesh indices from one wall contact to the other,
sample positions, outward surface normals and tangents pointing into the
missing patch. Reversing a run reverses the profile order and tangent
convention. Reuse the same indices on both sides of every seam. Cut the
contact curves into the old faces and retain their names. New triangles
belong to the fillet. A closed run has no end patch.

Plan both ends before emitting triangles. A setback consumes length on a
run. If two setbacks overlap, retry with compatible shorter trims or report
the conflicting corner. Never silently drop a selected edge.

## Local choices

* One end terminates on its supporting face. Keep unselected creases sharp.
* Two aligned ends share a station. For a bend, intersect overlapping
  sweeps and trim both to one miter curve. A miter may have a crease.
  Across a gap join corresponding samples with tangent-constrained curves.
  Check for partial overlap before assuming the whole profile separates.
* Prefer a common tangent sphere for compatible same-side corners. Keep the
  working two-pass construction for ordinary mixed trihedra such as a boss
  or pocket. Round the single edge first, then follow its new surface.
* For a general junction, alternate trimmed profiles and any intervening
  face curves to form an oriented boundary. Validate that it is a simple
  disk boundary. Handle multiple loops and collisions separately.

## First general patch

The orthogonal cross has six alternating selected edges. A constant radius
along each arm need not extend through the junction. For equal radii, trim
each arm one radius from the vertex. Adjacent quarter circles then meet at
their wall contacts. Project along the local body diagonal, triangulate
the loop and refine the interior. Fix the boundary and minimize a discrete
bending energy (sum of squared Laplacians) with derivative constraints from
the sweep normals. Solve in local radius units. Use symmetry as a check.
A smooth saddle is a target, not a prescribed cubic. Check tangency at
shared contacts before imposing incompatible constraints. A piecewise
linear mesh only approximates tangent continuity.

## Rollout and acceptance

Start with profile and patch tests in isolation. Stitch a supported case
into the mesh before extending dispatch to other junctions. Preserve the
existing closed rolling path. Abort invalid candidates before modifying the
input. Reject a known incomplete join explicitly if no valid strategy works.

Require paired opposite half-edges, consistent winding, finite nondegenerate
triangles, no local self-intersections, and preserved topology and names.
Measure normal jumps across joins under refinement. Check all six original
rays for residual sharp segments on the cross, including rotated copies.
Volume invariance alone misses the current three surviving inside edges.
Exercise straight, separating and mitered pairs, small available lengths,
reversed orientation, the boss, pocket, star and skipped joint seeds.

## First implementation

The direct path in junctions.py covers fully selected right-angle meshes
with alternating six-way corners and same-sign trihedra. It constructs a
quarter circle per outgoing half-edge, shares each contact with the next
arc, and bridges opposite profiles in reverse order. The old planar
triangles shrink to the new contact vertices. Trihedra use spherical
octants. Other configurations continue through the existing engine.

For the saddle, patch.py minimizes bending along each projected radius
with a cubic Hermite height instead of solving a global Laplacian system.
Each spoke starts with zero slope at the center and ends in the supplied
tangent plane. This requires a single-valued radial projection. It does
not solve arbitrary loops or guarantee curvature continuity. Two-edge
gap handling remains future work.

For two selected edges of a convex orthogonal trihedron, the cylinders
are reflections across the bisector. Sample one profile, set its two
in-plane offsets equal and give its indices to both sweeps in opposite
order. A single sweep ends on the third face. Follow the contact chains
to triangulate the retained planar faces, including these end profiles.
Separating bends still use the existing rolling construction.

## Zero-length sweeps

On fully selected orthogonal meshes, if the edge length differs from
twice the radius by at most ROUND times the radius, split the residual
equally between the endpoints. The center path reduces to one point.
The profile remains an arc shared by the two patches. Merge matching
samples transitively, omit the strip, and discard planar loops reduced
to a point or segment. Larger overlaps still defer to the general engine.
