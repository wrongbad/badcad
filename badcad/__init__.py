"""badcad — Pythonic constructive solid geometry.

Start with `python -m badcad.docs --short` to list the installed API.
Then ask for the functions, classes or methods you need:

    python -m badcad.docs cylinder
    python -m badcad.docs Solid
    python -m badcad.docs Solid.fillet Solid.chamfer
    python -m badcad.docs                          # full Markdown reference

Modeling operations return new objects. Angles are in degrees and lengths
are conventionally in millimeters.

    from badcad import *

    plate = cube(40, 30, 5)
    hole = cylinder(h=5, d=6).move(20, 15)
    part = plate - hole
    part.stl('plate.stl')
"""
from .badcad import *
from .scene import Scene, Node, Material, Animation
