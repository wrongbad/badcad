---
name: badcad
description: Designs 3D parts in Python with badcad, checks them by measurement and rendered images, and exports STL, 3MF or STEP. Use when the user wants a physical part, enclosure, bracket, mount, adapter, thread or assembly designed, changed or 3D printed, asks for an STL, 3MF or STEP file, or works with badcad code.
license: MIT
compatibility: Needs Python 3.9 or newer, and network access to install badcad from PyPI. STEP export needs Python 3.10 or newer.
---

# badcad

## Setup

Try `python -m badcad.docs --short`. If badcad is missing, install it into the project's environment,
or into a new venv if there is none:

```bash
python -m pip install "badcad>=0.2.2"                # STL and 3MF
python -m pip install "badcad[opencascade]>=0.2.2"   # also STEP
```

The installed version documents its own API:

```bash
python -m badcad.docs --short                 # every signature
python -m badcad.docs Solid.fillet threads    # details and examples
```

## The script

Units are mm, angles are degrees, z is up. Build from solids with `+`, `-` and `&`. Each step returns a
new solid. Run cutters past the surface on both sides, because faces that only coincide leave skins.

```py
from badcad import *

W, D, H = 60, 40, 25        # outside
WALL = 2.4
SCREW = 4.3                 # clearance for M4

outer = cube(W, D, H)
inner = cube(W - 2*WALL, D - 2*WALL, H).move(WALL, WALL, WALL)
hole  = cylinder(d=SCREW, h=20, center=True).move(W/2, D/2)

f = outer.faces
uprights = (f.left | f.right) & (f.front | f.back)

part = outer - inner - hole
part = part.fillet(uprights, 3)
part = part.chamfer(f.bottom & hole.faces.side, 0.8)
```

Pick edges by the faces that meet there, as above, not by coordinates. Edges that share a corner go
into one `fillet` or `chamfer` call. Chamfer both ends of extrusions unless told otherwise:
`plate.chamfer(plate.faces.top | plate.faces.bottom, 0.5)`. A `NameNotFound` error lists the names that exist.

## Asserts can check for errors

badcad raises no error for a cut that misses, but it shows in the bounds and the volume. A fillet or chamfer
that does not fit raises a `FilletError` that names the edges.

```py
print(part)                       # bounds, volume and triangle count
assert not part.is_empty()
assert len(part.decompose()) == 1 # separate pieces
assert part.genus() == 1          # through holes: here, the screw hole
```

- `(a & b).volume()` is the overlap of two parts, and `a.min_gap(b)` the clearance between them.
- `cross_section(part, z)` and `part.section(normal, origin)` give a 2D slice.

`png` renders without a display:

```py
part.png('above.png')
part.png('under.png', elev=-30, azim=120)
part.trim_by_plane(y=1, offset=D/2).png('cut.png')    # keeps the +y half
```

## Export

```py
part.stl('box.stl')
save_3mf('box.3mf', [('box', part, '#6aa0c8')])       # several parts, with names and colors
```

STEP needs exact surfaces: call `engine('opencascade')` before the first primitive, and
`part.step('box.step')` at the end. That engine is slower, and can't do threads or most hulls. A mesh
can't be turned into STEP afterwards.

For interactive demos and movies, export a GLB with named parts and materials.
See `python -m badcad.docs Scene Animation`. Use groups as pivots and reuse solids
to share geometry. Add independent clips with `scene.add(clip)`. In
`for f in clip.frames(61): f[wheel].rotate(z=360*f.t)`, each sample starts from
the rest pose. The viewer chooses playback and whether to honor loop or control hints.
Choose a renderer for the environment, inspect frames, and check framing, lighting
and anti-aliasing before delivery. Keep using PNG for quick modeling checks.
