# badcad

**pythonic vibe-cad for agents and humans**

the cleanest and most pythonic cad sdk - objects and their parts are just values - no builder contexts, no selector strings

- **edges by name:** `plate.faces.top & boss.faces.side` is where the boss meets the plate, even after you move or resize it
- **[two engines](#two-engines):** manifold for fast previews and collision checks, opencascade for exact curves and .step files

[api reference](#api-reference): `python -m badcad.docs --short`

**example prompt for an agent**

> using github.com/wrongbad/badcad, make me a working cutaway model of a four-cylinder car engine so i can see how everything works together. make it look like a real manufactured engine, with realistic materials, fasteners, fillets, and subtle chamfers on machined edges.
>
> make me a beautiful little product demo video of it running and coming apart, and an interactive 3d model i can explore.

[![a cutaway inline-four runs, shows its valve train and crankshaft, then comes apart and reassembles](img/inline_four.webp)](docs/inline_four.py)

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

# install

```bash
# everything: jupyter previews, svg import, the opencascade engine and the test tools
pip install "badcad[all]"
# enough for scripts and agents, with text and png renders
pip install badcad
# with the opencascade engine, for exact shapes and .step files
pip install "badcad[opencascade]"
```

in jupyter, a solid on the last line of a cell is a 3d preview that you can turn

# for coding agents

describe a part, and the agent writes the script, measures it, looks at renders and exports the file. one
[skill](https://github.com/wrongbad/badcad/blob/main/plugin/skills/badcad/SKILL.md) teaches it how, and installs badcad if it is missing

**claude code**

```
/plugin marketplace add wrongbad/badcad
/plugin install badcad@badcad
```

**codex, grok build (formerly cursor) and antigravity** all read `~/.agents/skills`, so one command does for the three

```bash
mkdir -p ~/.agents/skills/badcad
curl -fsSL https://raw.githubusercontent.com/wrongbad/badcad/main/plugin/skills/badcad/SKILL.md -o ~/.agents/skills/badcad/SKILL.md
```

**on windows, or for other agents**, with node.js: `npx skills add wrongbad/badcad`

then start a new session, and ask for something:

> design a wall hook for a 32 mm broom handle, with two countersunk holes for 4 mm screws. i'll print it in PETG

# api reference

ask the installed version of badcad. start with `--short` to see what's available:

    python -m badcad.docs --short          # signatures only
    python -m badcad.docs cylinder         # one function, with examples
    python -m badcad.docs Solid            # a class and its methods
    python -m badcad.docs Solid.fillet Solid.chamfer
    python -m badcad.docs                  # the whole reference as markdown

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

```py
part.edges(foot)    # in this part: one closed edge, 50.25 mm long
part.faces          # every name: cube.top, cube.left, cylinder.side, ...
```

the query still works when the part is moved, cut, or made in another size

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

# fillets and chamfers

pick the edges, then round them or cut them flat. faces stand for the edges round them, and edges that share a corner go into
one call

```py
part = part.fillet(foot, 3)                                        # round
part = part.chamfer(boss.faces.top, 1)                             # flat, on the rim and the bore
part = part.chamfer(plate.faces.top @ 3 & plate.faces.front @ 1)   # 3 across the top, 1 down the front
```

round an inside corner, a chamfer turns as a cone. `join_type='miter'` runs the flats on until they meet, for crisp corners

```py
t     = text('yo', font='monospace')
yo    = t.offset(1, 'round').extrude(2) - t.extrude(2)
soft  = yo.chamfer(yo.faces.top & yo.faces.side, 0.4)

sharp = t.offset(1, 'miter').extrude(2) - t.extrude(2)
sharp = sharp.chamfer(sharp.faces.top & sharp.faces.side, 0.4, join_type='miter')
```

![round corners, and mitered ones](img/miter.png)

[docs/fillets.md](docs/fillets.md) has many more shapes, and the rules for corners and `@` sizes

# two engines

the same script runs on either one

| | `manifold`, the default | `opencascade` |
|---|---|---|
| a round hole is | many flat strips | one true cylinder |
| best for | 3d prints, previews, collision checks, threads, organic shapes | machine shops, other CAD programs, exact sizes |
| files | .stl, .3mf | .step, .stl, .3mf |
| speed | fast | about 10x slower |

```py
engine('opencascade')                # exact curves from here on
plate = cube(40, 30, 5) - cylinder(d=8, h=20, center=True).move(10, 10)
plate.step('plate.step')             # the hole is a true circle

engine('manifold')                   # back to fast meshes
ball = sphere(d=10).move(20, 15, 15)
plate.meshed().min_gap(ball)         # 5 mm of clearance
```

if unsure, stay with `manifold`. threads, most hulls and some hard fillets only work there

# scenes and motion

`Scene(part).glb('part.glb')` writes one solid for a 3d viewer. for an assembly, add the parts to a scene.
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

each frame starts from the rest pose, and a group turns around its own origin. `f.t` runs from 0 to 1, and `f.time` is in seconds.
the .glb holds named clips, and your viewer decides how to play and light them. more in `python -m badcad.docs Scene Animation`

# write, inspect, fix

results and mistakes are text, and `part.png('lid.png')` draws a picture without jupyter. a cut that misses is no error, but
the size, volume and hole count show it

```py
lid  = cube(40, 30, 8)
post = cylinder(d=10, h=20).move(20, 15)
hole = cylinder(d=4, h=15).move(20, 15)
part = lid + post - hole

print(part)                     # Solid(x 0..40, y 0..30, z 0..20, volume 10352.8, 524 triangles)
print(part.genus())             # 0 holes go right through: the cutter is too short

hole = cylinder(d=4, h=60, center=True).move(20, 15)
part = lid + post - hole
assert part.genus() == 1        # fixed

part = part.fillet(lid.faces.top & post.faces.side, 2)
part.stl('lid.stl')
```

a wrong name tells you the right ones. `post.faces.sides` in that fillet gives

```
NameNotFound: there is no faces.sides in the solid it was picked from. That has: cylinder.bottom, cylinder.side, cylinder.top
```

# a whole project

[![a practice organ with its bench, pedalboard and keyboard rack, coming apart into its parts and back together](https://raw.githubusercontent.com/wrongbad/organ-console/main/docs/images/overview.webp)](https://github.com/wrongbad/organ-console)

[organ-console](https://github.com/wrongbad/organ-console) is a whole practice organ in badcad, with 660 bodies and 32 moving
pedals from one python model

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
- [opencascade](https://dev.opencascade.org), by way of [OCP](https://github.com/CadQuery/OCP) - exact shapes and .step files
- [pythreejs](https://github.com/jupyter-widgets/pythreejs) - jupyter 3d previews

every python snippet here is run, and every image in `img/` drawn from it, by `python docs/render.py`
