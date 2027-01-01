"""Mesh patches connecting the ends of fillet sweeps."""

import numpy as np


def saddle(boundary, normals):
    """Fill the ordered six-arc boundary of an orthogonal cross junction.

    The boundary samples are the first vertices of the result. Each arc has
    the same number of samples and owns its first endpoint. Triangles follow
    the input boundary winding.
    """
    boundary = np.asarray(boundary, dtype=float)
    normals = np.asarray(normals, dtype=float)
    count = len(boundary)
    if boundary.shape != (count, 3) or normals.shape != boundary.shape or count < 6 or count % 6:
        raise ValueError("A saddle requires six equally sampled boundary arcs")
    if not np.isfinite(boundary).all() or not np.isfinite(normals).all():
        raise ValueError("Saddle positions and normals must be finite")

    # The oriented area of the cross boundary gives its local body diagonal.
    # Scale first so the projection checks work in local rather than world units.
    center = boundary.mean(axis=0)
    offsets = boundary - center
    scale = np.max(np.linalg.norm(offsets, axis=1))
    if scale == 0:
        raise ValueError("Saddle boundary is degenerate")
    offsets /= scale
    area = np.cross(offsets, np.roll(offsets, -1, axis=0))
    axis = area.sum(axis=0)
    axis_length = np.linalg.norm(axis)
    if axis_length <= 1e-12:
        raise ValueError("Saddle boundary has no stable projection")
    axis /= axis_length
    heights = offsets @ axis
    planar = offsets - heights[:, None] * axis
    sector_areas = area @ axis
    angles = np.arctan2(sector_areas, (planar * np.roll(planar, -1, axis=0)).sum(axis=1))
    if np.any(angles <= 0) or not np.isclose(angles.sum(), 2 * np.pi):
        raise ValueError("Saddle boundary does not project to a simple radial loop")

    # The radial derivative on the seam lies in the supplied tangent plane.
    # Cubic Hermite heights minimize the squared radial second derivative with
    # the height and slope fixed at the seam and a flat tangent at the center.
    normal_height = normals @ axis
    if np.any(np.abs(normal_height) <= 1e-12 * np.linalg.norm(normals, axis=1)):
        raise ValueError("Saddle normals do not define tangent planes over the projection")
    slopes = -(normals * planar).sum(axis=1) / normal_height
    ring_count = max(2, count // 6)
    t = (1 - np.arange(1, ring_count) / ring_count)[:, None]
    ring_heights = t**2 * ((3 - 2*t) * heights + (t - 1) * slopes)
    rings = t[..., None] * planar + ring_heights[..., None] * axis
    vertices = np.vstack((boundary, center + scale * rings.reshape(-1, 3), center))

    # Split each ring sector along its shorter diagonal. At the innermost
    # ring the sectors meet at one center vertex.
    outer = np.arange((ring_count - 1) * count).reshape(-1, count)
    next_outer = np.roll(outer, -1, axis=1)
    inner = outer + count
    next_inner = next_outer + count
    forward = ((vertices[outer] - vertices[next_inner])**2).sum(axis=2)
    backward = ((vertices[next_outer] - vertices[inner])**2).sum(axis=2)
    split = forward <= backward
    first = np.stack((outer, next_outer, np.where(split, next_inner, inner)), axis=-1)
    second = np.stack((np.where(split, outer, next_outer), next_inner, inner), axis=-1)
    last = np.arange((ring_count - 1) * count, ring_count * count)
    fan = np.stack((last, np.roll(last, -1), np.full(count, len(vertices) - 1)), axis=-1)
    triangles = np.vstack((first.reshape(-1, 3), second.reshape(-1, 3), fan))
    return vertices, triangles
