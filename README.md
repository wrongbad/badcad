# badcad

**the ultimate pythonic CAD interface for AI**

jupyter for humans, super lean intuitive python for agents. same code, same objects

two engines under one api: fast meshes for 3d prints, or exact curves and STEP files. [which one?](#two-engines)

[API reference](#api-reference): `python -m badcad.docs --short`

**example prompt for an agent**

> Using github.com/wrongbad/badcad, make me a working cutaway model of a four-cylinder car engine so I can see how everything works together. Make it look like a real manufactured engine, with realistic materials, fasteners, fillets, and subtle chamfers on machined edges.
>
> Make me a beautiful little product demo video of it running and coming apart, and an interactive 3D model I can explore.

![A cutaway inline-four runs, shows its valve train and crankshaft, then comes apart and reassembles](img/inline_four.webp)

the [python model](docs/inline_four.py) has 407 parts and [two animation clips](#scenes-and-motion). one runs the
four-stroke cycle, the other pulls the engine apart. we asked the agent for a second pass on the chamfers.
it exported a GLB with badcad and rendered the movie with Embree.

**[organ-console](https://github.com/wrongbad/organ-console)** is a whole practice organ in badcad: 660 bodies, 32 moving
pedals, 1,345 lines of python for the parts and assembly. [more about it](#a-whole-project)

# quick look

![a bearing bracket with fillets and chamfers](img/hero.png)

```py
from badcad import *

base  = square(80, 44, center=True).extrude(8)
base  = base.fillet(base.faces.side.sharp(), 6)
base  = base.chamfer(base.faces.top | base.faces.bottom, 0.5)

wall  = (square(40, 32) + circle(d=40).move(20, 32)).extrude(12)
wall  = wall.chamfer(wall.faces.top | wall.faces.bottom, 0.5)
wall  = wall.rotate(x=90).align(x=0, ymax=22, zmin=0)

boss  = cylinder(d=26, h=18).rotate(x=90).move(0, 22, 32)
bore  = cylinder(d=14, h=60, center=True).rotate(x=90).move(z=32)
screw = cylinder(d=6, h=20)

part  = base + wall + boss - bore - screw.move(-30, -8) - screw.move(30, -8)

part  = part.fillet(base.faces.top & wall.faces, 4)             # where the wall stands on it
part  = part.fillet(wall.faces.top & boss.faces.side, 3)        # foot of the boss
part  = part.chamfer(base.faces.top & screw.faces.side, 2)      # both screw holes
part  = part.chamfer(boss.faces.top & bore.faces.side, 1)       # mouth of the bore
part.threemf('bracket.3mf')
```

you point at an edge by what it is: `base.faces.top & wall.faces` is where the two meet

# install

```bash
# everything: jupyter previews, svg import, the opencascade engine and the test tools
pip install "badcad[all]"
# enough for scripts and agents, with text and png renders
pip install badcad
# with the opencascade engine, for exact shapes and STEP files
pip install "badcad[opencascade]"
```

in jupyter, a solid on the last line of a cell is a 3d preview that you can turn

# for coding agents

describe a part, and the agent writes the script, measures it, looks at renders and exports the file. one
[skill](https://github.com/wrongbad/badcad/blob/main/plugin/skills/badcad/SKILL.md) teaches it how, and installs badcad if it is missing

**Claude Code**

```
/plugin marketplace add wrongbad/badcad
/plugin install badcad@badcad
```

**Codex, Grok Build (formerly Cursor) and Antigravity** all read `~/.agents/skills`, so one command does for the three

```bash
mkdir -p ~/.agents/skills/badcad
curl -fsSL https://raw.githubusercontent.com/wrongbad/badcad/main/plugin/skills/badcad/SKILL.md -o ~/.agents/skills/badcad/SKILL.md
```

**on Windows, or for other agents**, with Node.js: `npx skills add wrongbad/badcad`

then start a new session, and ask for something:

> design a wall hook for a 32 mm broom handle, with two countersunk holes for 4 mm screws. I'll print it in PETG

# API reference

ask the installed version of badcad. start with `--short` to see what's available:

    python -m badcad.docs --short          # signatures only
    python -m badcad.docs cylinder         # one function, with examples
    python -m badcad.docs Solid            # a class and its methods
    python -m badcad.docs Solid.fillet Solid.chamfer
    python -m badcad.docs                  # the whole reference as Markdown

examples assume `from badcad import *`. for entries like `gcode.Engraver`,
import from the submodule: `from badcad.gcode import Engraver`.

# shapes and booleans

```py
a = cube(20, 20, 20, center=True)
b = sphere(d=26)

a + b    # join
a & b    # overlap
a - b    # cut
```

![join, overlap and cut](img/booleans.png)

every step returns a new solid, so they chain

# 2d to 3d

```py
twist = square(12, 12, center=True).extrude(30, fn=40, twist=90, scale_top=(.6, .6))
hook  = circle(d=6).move(12).revolve(250)
duct  = loft([square(24, 24, center=True), circle(d=14)], [0, 20], match='shortest')

t      = np.linspace(0, 8 * np.pi, 200)
helix  = np.stack([8 * np.cos(t), 8 * np.sin(t), t], axis=1)
spring = sweep(circle(d=2.5), helix)
```

![extrude, revolve, loft and sweep](img/sweeps.png)

```py
head = circle(r=5, fn=6).offset(1, 'round').extrude(4)
head = head.chamfer(head.faces.top | head.faces.bottom, 0.25)
bolt = threads(d=8, h=16, pitch=1) + head.move(0, 0, 15)
bolt.align(x=0, y=0, z=0).rotate(x=-60)
```

![bolt](img/bolt.png)

to break the sharp edges of an extrusion, pick both ends. this bevels the bore too, and leaves the
edges running up the teeth sharp

```py
tooth = polygon([(13, -2), (18, -1), (18, 1), (13, 2)])
teeth = union([tooth.rotate(a) for a in range(0, 360, 30)])
gear  = (circle(r=15) + teeth - circle(r=5)).extrude(6)
gear  = gear.chamfer(gear.faces.top | gear.faces.bottom, 0.4)

lobe = hull2d(circle(r=12), circle(r=5).move(17, 0))
cam  = (lobe - circle(r=4)).extrude(9)
cam  = cam.chamfer(cam.faces.top | cam.faces.bottom, 0.5)
```

![both rims of a simple gear and cam, including their bores, chamfered in blue](img/gear_cam.png)

# faces and edges

every solid knows its faces by name, and finds them again in whatever it is built into

```py
plate = cube(40, 30, 6, center=True)
boss  = cylinder(d=16, h=20)
part  = plate + boss - cylinder(d=6, h=60, center=True)

foot  = plate.faces.top & boss.faces.side    # where the two meet
```

![the edge that the query finds](img/foot.png)

```pycon
>>> foot                 # only a question
<query (faces.top & faces.side)>
>>> part.edges(foot)     # the answer, in this part
[EdgePath(64 points, closed, length 50.25)]
>>> part.faces
Faces(cube.back, cube.bottom, cube.front, cube.left, cube.right, cube.top, cylinder.side, cylinder.top)
```

so it still works when the part is moved, cut, or made in another size

```py
def knob(w, d, fn=0):
    plate, boss = cube(w, 30, 6, center=True), cylinder(d=d, h=20, fn=fn)
    return plate + boss, plate.faces.top & boss.faces.side

a, foot_a = knob(40, 16)
b, foot_b = knob(60, 24, fn=6)
c = a.rotate(y=-30) - cube(50, 50, 50).move(4, -25, -25)
```

![the same query on three parts](img/follows.png)

```py
bracket  = polygon([(0, 0), (40, 0), (40, 8), (8, 8), (8, 30), (0, 30)]).extrude(16)

uprights = bracket.faces.side.sharp()                     # bends within one face
inner    = uprights.near(8, 8, 8)                         # the nearest one
outline  = bracket.faces.top & bracket.faces.side         # all round the top
```

![three queries on one bracket](img/queries.png)

| | |
|---|---|
| `faces & faces` | the edges where they touch |
| `edges & faces` | those that are also round these faces |
| `faces \| faces`, `edges \| edges` | both |
| `faces.sharp(40)` | the edges within them that bend by more than 40° |
| `.near(x, y, z)` | only the nearest piece, of faces or edges |
| `solid.named('lid')` | your own name: `part.faces.lid.top` |

# fillets

a ball of radius `r` rolls along the edges. inside edges are filled, outside edges are cut

```py
rim  = boss.faces.top & boss.faces.side
part = part.fillet(foot, 3)
part = part.fillet(rim, 2)
part
```

![rounded foot and rim](img/fillets.png)

faces stand for the edges round them, so `part.fillet(boss.faces.top, 2)` does the same as `rim`. edges that share a corner go
into one call

```py
box   = cube(40, 30, 20)
f     = box.faces
soft  = box.fillet(f.sharp(), 4)
three = box.fillet(f.top & f.front | f.top & f.left | f.front & f.left, 8)
```

![all edges, and three at one corner](img/corners.png)

round faces are fine

```py
run  = cylinder(d=20, h=44, center=True)
side = cylinder(d=14, h=30).rotate(y=90)
tee  = run + side - cylinder(d=15, h=80, center=True) - cylinder(d=9, h=40).rotate(y=90)
tee.fillet(run.faces.side & side.faces.side, 4)
```

![one pipe runs into another](img/pipes.png)

more shapes in [docs/fillets.md](docs/fillets.md)

# chamfers

`chamfer` takes the same edges, and makes a flat in place of the arc. it cuts back by the same distance on both faces, whatever
their angle

```py
plate = cube(40, 30, 10, center=True)
hole  = cylinder(d=12, h=20, center=True)
part  = plate - hole
part  = part.chamfer(plate.faces.top & hole.faces.side, 3)
part  = part.chamfer(plate.faces.sharp(), 2)
part
```

![countersunk hole and a chamfered plate](img/chamfers.png)

round an inside corner, as at the rim of a pocket, it keeps that distance too. `join_type='miter'` runs the flats on until they
meet, for crisp corners. the sharper the corner, the further out that is, and with `miter_limit=2` those under 60° stay round

```py
t     = text('yo', font='monospace')
yo    = t.offset(1, 'round').extrude(2) - t.extrude(2)
soft  = yo.chamfer(yo.faces.top & yo.faces.side, 0.4)

sharp = t.offset(1, 'miter').extrude(2) - t.extrude(2)
sharp = sharp.chamfer(sharp.faces.top & sharp.faces.side, 0.4, join_type='miter')
```

![round corners, and mitered ones](img/miter.png)

with `@`, each side can have its own size. `f.top @ 5` is 5 across the top, measured from its edges

```py
caps  = f.top | f.bottom
walls = f.left | f.right | f.front | f.back

ramp  = box.chamfer(f.top @ 12 & f.front @ 5)             # one edge: 12 across the top, 5 down the front
bevel = box.chamfer(caps @ 6 & walls @ 2)                 # where they meet: 6 across the caps, 2 on the walls
mixed = box.chamfer(f.sharp() @ 2 | f.top @ 6)            # 2 on all edges, but 6 across the top
```

![one ramp, wide bevels, and one wide side](img/sizes.png)

| | |
|---|---|
| `faces @ 5` | the edges round them, with 5 on the side of these faces |
| `edges @ 5` | 5 on both sides |
| `a & b` | only the edges in both |
| `a \| b` | the edges in either |
| `chamfer(query, 3)` | 3 for all sides that have no size |

if `a` and `b` both have a size for the same side, `b` counts. a side without one takes that of the other side. sums need
brackets, `f.top @ (r/2)`, and without them you get an error

`fillet` takes the same queries, but a round edge with two sizes would be elliptic, and that is not implemented

# two engines

the same script can build with meshes, or with exact surfaces

| | `manifold`, the default | `opencascade` |
|---|---|---|
| a round hole is | many flat strips | one true cylinder |
| use it for | 3d prints, quick previews, collision checks, threads, hulls, warped and organic shapes | parts for a machine shop or another CAD program, bought parts from STEP files, exact sizes, smooth curves |
| files | STL, 3MF | STEP, STL, 3MF |
| speed | fast | about 10x slower |
| hard cuts and fillets | nearly always work | sometimes fail |

```pycon
>>> engine('opencascade')       # for all that is made from here on. it returns the one before
'manifold'
>>> plate, pin = cube(40, 30, 5), cylinder(d=8, h=20, center=True).move(10, 10)
>>> part = plate - pin
>>> part.edges(plate.faces.top & pin.faces.side)        # a circle, not 64 points
[EdgePath(circle r 4, closed, length 25.13)]
>>> part.step('plate.step')
Solid(x 0..40, y 0..30, z 0..5, volume 5748.67, 7 faces)
>>> [(name, solid.volume()) for name, solid, color in load_step_parts('plate.step')]
[('part 1', 5748.67...)]
>>> engine('manifold')
'opencascade'
```

faces, names, queries, fillets and chamfers work the same on both, but for a few corners that only `manifold` can do. `BADCAD_ENGINE=opencascade python part.py` switches a
whole script. to have the best of both, design in `opencascade`, and use `part.meshed()` for the fast checks

if unsure, stay with `manifold`. it can make threads, any hull, and the rounded letters above, and `opencascade` can't.
see `python -m badcad.docs engine Solid.meshed` for switching and converting.

# scenes and motion

`Scene(part).glb('part.glb')` writes one solid for a 3D viewer. for an assembly, add the parts to a scene.
here's a crank you can spin or take apart

```py
scene = Scene()
crank = scene.group('crank')
crank.add(cube(60, 12, 5).move(-6, -6, 0), color='#ed672b')
steel = Material('#bbc2ca', metallic=.85, roughness=.25)
grip = crank.add(cylinder(d=10, h=24), name='grip', material=steel).move(48, 0, 5)

spin = Animation('running', duration=4, loop=True)
for f in spin.frames(61):
    f[crank].rotate(z=720*f.t)
scene.add(spin)

lift = Animation('take apart', duration=2, control='slider')
lift.at(0)[grip].move(z=0)
lift.at(2)[grip].move(z=30)
scene.add(lift)
scene.glb('crank.glb')
```

scene builders change in place. use the same solid on several nodes to share a mesh.
a group puts the pivot at its own origin. each frame starts at the rest pose and works in the
node's local axes. `f.time` is seconds, `f.t` goes from 0 to 1. sample both endpoints,
independently of the video's frame rate. for sparse keys keep the same sequence of transforms
so the exporter can split large turns. sample curved paths yourself

the file holds named clips. loop and control are hints in each clip's `extras` for your viewer.
the viewer decides what plays and how to light it. see `python -m badcad.docs Scene Animation`

# write, inspect, fix

results and mistakes are text. to look at it, `part.png('lid.png')` needs no jupyter either

in a long script, `print(part)` now and then. a cut that misses, or takes away everything, is no error, but the size, volume
and triangle count show it

```pycon
>>> lid  = cube(40, 30, 8)
>>> post = cylinder(d=10, h=20).move(20, 15)
>>> hole = cylinder(d=4, h=15).move(20, 15)
>>> part = (lid + post - hole).fillet(lid.faces.top & post.faces.sides, 2)
Traceback (most recent call last):
    ...
badcad.names.NameNotFound: there is no faces.sides in the solid it was picked from. That has: cylinder.bottom, cylinder.side, cylinder.top
>>> part = (lid + post - hole).fillet(lid.faces.top & post.faces.side, 2)
>>> part
Solid(x 0..40, y 0..30, z 0..20, volume 10382.3, 2572 triangles)
>>> part.genus()         # holes that go right through. there should be one
0
>>> hole = cylinder(d=4, h=60, center=True).move(20, 15)
>>> part = (lid + post - hole).fillet(lid.faces.top & post.faces.side, 2)
>>> part.genus()
1
>>> part.stl('lid.stl')
Solid(x 0..40, y 0..30, z 0..20, volume 10319.6, 2576 triangles)
```

# a whole project

[![a practice organ with its bench, pedalboard and keyboard rack, coming apart into its parts and back together](https://raw.githubusercontent.com/wrongbad/organ-console/main/docs/images/overview.webp)](https://github.com/wrongbad/organ-console)

[organ-console](https://github.com/wrongbad/organ-console) is a 32-note pedalboard, a bench and a rack for two keyboards, with
lumber, 3d printed parts, electronics and every screw in place. one python model gives

- the [print plates](https://github.com/wrongbad/organ-console/tree/main/prints) as 3MF, and the [whole assembly](https://github.com/wrongbad/organ-console/blob/main/cad/organ.3mf)
- a STEP file of the same design, from the `opencascade` engine
- the pictures and animations in the [build guide](https://github.com/wrongbad/organ-console#build-one)
- a check that nothing collides, with any two pedals anywhere in their travel, and that every screw has enough to bite into

the check is [196 lines of python](https://github.com/wrongbad/organ-console/blob/main/organ/checks.py) on top of `a & b`,
`volume()` and `min_gap()`. it answers in text, so an agent can change a part, run it, and read what broke:

    $ python -m organ.checks
    Parts: 123 different ones, 123 with no skins
    Standing still: 660 bodies, 2146 pairs near each other
      342 of 342 screw grips hold. The shortest is small_screws[5], with 4.8 mm of thread in toe_cap_4[0]
    Moving: 32 pedals, 1352 pairs, 5498 positions
      Most that a pedal squeezes a felt: g3[0] into heel_felts[19], 0.10 mm
      Closest two pedals, at any two angles: d3[0] and ds3[0], 4.30 mm
      Between the positions, parts can meet no more than 0.01 mm deeper than this shows
    PASS

the design is complete, but the organ hasn't been fully built and played yet. to see how it is put together, start with
[assembly.py](https://github.com/wrongbad/organ-console/blob/main/organ/assembly.py)

# tests

from a checkout:

```bash
python -m pip install -e ".[test]"
python -m pytest
python -m pytest tests/test_fillets.py -k chamfer
```

tests for optional features skip when their dependencies are missing. install `.[all]` to exercise both engines and the optional features.

# credits

- [manifold](https://github.com/elalish/manifold) - constructive solid geometry
- [opencascade](https://dev.opencascade.org), by way of [OCP](https://github.com/CadQuery/OCP) - exact shapes and STEP files
- [pythreejs](https://github.com/jupyter-widgets/pythreejs) - jupyter 3d previews

every python snippet here is run, and every image in `img/` drawn from it, by `python docs/render.py`
