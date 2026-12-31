"""Helpers built on the core badcad API.

The functions here are useful, but more specific than the methods on Solid
and Shape. Import them from this module:

    from badcad.contrib import extrude_edges
"""
from . import engines as _engines
from . import names as _names
from .badcad import Solid


def extrude_edges(shape, height, radius, style='round', top=True, bottom=True, fn=0):
    """Extrude with rounded or 45 degree chamfered top and bottom edges.

    `shape` is a badcad Shape; the result is a Solid. Works for any
    shape: several polygons, and polygons with holes. The side walls
    follow the shape; convex corners in plan get a radius of `radius`. style is 'round' or 'chamfer'. Set top or
    bottom to False to keep that edge sharp (for example, the face
    on the print bed)."""
    c = radius
    if 2 * c >= height and top and bottom:
        raise ValueError('radius must be less than height / 2')
    if style not in ('round', 'chamfer'):
        raise ValueError(f"style must be 'round' or 'chamfer', not {style!r}")
    e = _engines.of(shape.cross_section)
    return Solid(*_names.tag(e.extrude_edges(shape.cross_section, height, c, style, top, bottom, fn), 'extrude', _names.ends))
