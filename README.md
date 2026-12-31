# badcad

**the ultimate pythonic CAD interface for AI**

jupyter for humans, super lean intuitive python for agents. same code, same objects

two engines under one api: fast meshes for 3d prints, or exact curves and STEP files. [which one?](#two-engines)

![a bearing bracket with fillets and chamfers](img/hero.png)

```py
from badcad import *

base  = square(80, 44, center=True).extrude(8)
wall  = (square(40, 32) + circle(d=40).move(20, 32)).extrude(12).rotate(x=90).align(x=0, ymax=22, zmin=0)
boss  = cylinder(d=26, h=18).rotate(x=90).move(0, 22, 32)
bore  = cylinder(d=14, h=60, center=True).rotate(x=90).move(z=32)
screw = cylinder(d=6, h=20)

part  = base + wall + boss - bore - screw.move(-30, -8) - screw.move(30, -8)

part  = part.fillet(base.faces.side.sharp(), 6)                 # corners of the base
part  = part.fillet(base.faces.top & wall.faces, 4)             # where the wall stands on it
part  = part.fillet(wall.faces.top & boss.faces.side, 3)        # foot of the boss
part  = part.chamfer(base.faces.top & screw.faces.side, 2)      # both screw holes
part  = part.chamfer(boss.faces.top & bore.faces.side, 1)       # mouth of the bore
part.threemf('bracket.3mf')
```

you point at an edge by what it is: `base.faces.top & wall.faces` is where the two meet

# install

```bash
# everything (jupyter previews, text, svg, png)
pip install "badcad[all] @ git+https://github.com/wrongbad/badcad.git"
# only numpy and manifold3d, enough for plain scripts
pip install git+https://github.com/wrongbad/badcad.git
# with the opencascade engine, for exact shapes and STEP files
pip install "badcad[opencascade] @ git+https://github.com/wrongbad/badcad.git"
```

in jupyter, a solid on the last line of a cell is a 3d preview that you can turn

all functions are in [DOCUMENTATION.md](DOCUMENTATION.md). it is one page, so give it to your AI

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

```py
deathstar = sphere(r=1) - sphere(r=0.5).move(1.2, 0, 0)
deathstar.rotate(y=-45, z=45).stl('deathstar.stl')
```

![deathstar](img/deathstar.png)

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

`extrude_to` finds the shortest way from one outline to another

```py
plus  = square(3, 1, center=True) + square(1, 3, center=True)
p_lil = plus.offset(-0.4, 'round')
p_big = plus.offset(+0.4, 'round')
p_big.extrude_to(p_lil, 1)
```

![plus](img/plus.png)

```py
head = circle(r=5, fn=6).offset(1, 'round').extrude(4)
head = head.fillet((head.faces.top | head.faces.bottom) & head.faces.side, 0.8)
bolt = threads(d=8, h=16, pitch=1) + head.move(0, 0, 15)
bolt.align(x=0, y=0, z=0).rotate(x=-60)
```

![bolt](img/bolt.png)

```py
t = text('yo', font='monospace')
yo = t.offset(1, 'round').extrude(2) - t.extrude(2)
yo.fillet(yo.faces.top & yo.faces.side, 0.4)
```

![text](img/txt.png)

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

edges that share a corner go into one call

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

`chamfer` takes the same edges, and makes a flat in place of the arc

```py
plate = cube(40, 30, 10, center=True)
hole  = cylinder(d=12, h=20, center=True)
part  = plate - hole
part  = part.chamfer(plate.faces.top & hole.faces.side, 3)
part  = part.chamfer(plate.faces.sharp(), 2)
part
```

![countersunk hole and a chamfered plate](img/chamfers.png)

the flat goes between the two places where the ball would touch, so it cuts back by `r / tan(angle/2)`

```py
from math import cos, radians, sin

def wedge(angle, r=4):
    x, y = 20 * sin(radians(angle/2)), 20 * cos(radians(angle/2))
    w = polygon([(0, 0), (x, y), (-x, y)]).extrude(8)
    return w.chamfer(w.faces.side.sharp().near(0, 0, 4), r)

wedge(60)
```

![the same r at 60, 90 and 120 degrees](img/angles.png)

| angle of the edge | 60° | 90° | 120° | 135° |
|---|---|---|---|---|
| cuts back | 1.73 r | r | 0.58 r | 0.41 r |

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
Solid(x 0..40, y 0..30, z 0..5, volume 5748.67)
>>> [(name, solid.volume()) for name, solid, color in load_step_parts('plate.step')]
[('part 1', 5748.67...)]
>>> engine('manifold')
'opencascade'
```

faces, names, queries, fillets and chamfers work the same on both. `BADCAD_ENGINE=opencascade python part.py` switches a
whole script. to have the best of both, design in `opencascade`, and use `part.meshed()` for the fast checks

if unsure, stay with `manifold`. it can make threads, any hull, and the rounded letters above, and `opencascade` can't.
[more about engines](DOCUMENTATION.md#engines)

# write, inspect, fix

results and mistakes are text. to look at it, `part.png('lid.png')` needs no jupyter either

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
Solid(x 0..40, y 0..30, z 0..20, volume 10382.3)
>>> part.genus()         # holes that go right through. there should be one
0
>>> hole = cylinder(d=4, h=60, center=True).move(20, 15)
>>> part = (lid + post - hole).fillet(lid.faces.top & post.faces.side, 2)
>>> part.genus()
1
>>> part.stl('lid.stl')
Solid(x 0..40, y 0..30, z 0..20, volume 10319.6)
```

# motivation

to escape openscad syntax - op wrapping and nesting is an editing nightmare compared to `A + B.move(...) - C` style

to escape openscad render times - manifold lib is 1000x faster for high-poly boolean ops

to enable easier prototyping of mesh algorithms in the CAD environment

# credits

most of the hard work is done by
- [manifold](https://github.com/elalish/manifold) - constructive solid geometry
- [opencascade](https://dev.opencascade.org), by way of [OCP](https://github.com/CadQuery/OCP) - exact shapes and STEP files
- [pythreejs](https://github.com/jupyter-widgets/pythreejs) - jupyter 3d previews

every snippet here is run, and every image drawn from it, by `python docs/render.py`
