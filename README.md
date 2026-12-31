# badcad

a jupyter based cad workflow

most of the hard work is done by
- [manifold](https://github.com/elalish/manifold) - constructive solid geometry 
- [pythreejs](https://github.com/jupyter-widgets/pythreejs) - jupyter 3d previews

this project aims to focus on usability in a jupyter environment

specifically for creating and exporting functional parts

also the pythonic API turns out to be extremely effective for AI agents to build 3d models

# setup

```bash
pip install "badcad[jupyter] @ git+https://github.com/wrongbad/badcad.git"
# everything (text + svg + png support too)
pip install "badcad[all] @ git+https://github.com/wrongbad/badcad.git"
# only what plain scripts need
pip install git+https://github.com/wrongbad/badcad.git
```

# example

```py
from badcad import *
plus = square(3, 1, center=True) + square(1, 3, center=True)
p_lil = plus.offset(-0.4, 'round')
p_big = plus.offset(+0.4, 'round')
p_big.extrude_to(p_lil, 1)
```

![plus](img/plus.png)

```py
from badcad import *
deathstar = sphere(r=1) - sphere(r=0.5).move(1.2,0,0)
deathstar.stl('deathstar.stl')
deathstar.rotate(y=-45, z=45)
```

![deathstar](img/deathstar.png)

```py
from badcad import *
bolt = threads(d=8, h=16, pitch=1) 
bolt += circle(r=5, fn=6).offset(1,'round').extrude(4).move(0,0,15)
bolt.align(x=0,y=0,z=0).rotate(x=-90)
```

![bolt](img/bolt.png)

```py
from badcad import *
t = text('yo', font='monospace')
t = t.offset(1,'round').extrude(2) - t.extrude(2)
t.align(x=0)
```

![txt](img/txt.png)

# faces and edges

every solid knows its faces, and can find them again in whatever it is built into

```py
from badcad import *

plate = cube(40, 30, 6, center=True)
boss = cylinder(d=16, h=20)
part = plate + boss - cylinder(d=6, h=60, center=True)

foot = plate.faces.top & boss.faces.side    # only a query

part.edges(foot)    # the edges it finds: [EdgePath(64 points, closed, length 50.25)]
part.faces          # all faces, such as cube.top and cylinder.side
```

it still works when `part` is moved or bent, and when sizes or `fn` change

| made by | faces |
|---|---|
| `cube` | `left` `right` (x), `front` `back` (y), `bottom` `top` (z) |
| `cylinder` `conic` `extrude` `extrude_to` `threads` | `bottom` `top` `side` |
| `revolve` | `side`, and `start` `end` if it is not a full turn |
| `sphere` `hull` `load_stl` `as_original` | `side` |
| `split_by_plane` `trim_by_plane` | `cut.face` where they cut |

- `faces & faces` is the edge where they touch, and `|` joins two choices of faces, or of edges
- `faces.sharp(40)` is the edges within those faces that bend by more than 40 degrees, such as the upright corners in `bracket.faces.side.sharp()`
- `.near(x, y, z)` keeps only the nearest piece, for a face or an edge that a cut has split
- `part.edges(query)` gives paths with `.points` and `.closed`, and `part.faces(query)` gives faces with `.names` and `.triangles`. A query has no edges until it is asked of a solid
- `boss.faces` finds every copy of `boss`. After `left = boss.move(-10)`, `left.faces` finds only that one
- `x.named('boss')` is for solids that you have no variable for, as inside a function: `part.faces.boss.side`. Joining two solids, or two places, that share a name you gave raises `NameConflict`

# fillets

`part.fillet(edges, r)` rolls a ball of radius `r` along the edges. Inside edges are filled, outside edges are cut

```py
part = part.fillet(plate.faces.top & boss.faces.side, 2)     # the foot of the boss
part = part.fillet(boss.faces.top & boss.faces.side, 1)      # its rim
box = cube(40, 30, 20)
box = box.fillet(box.faces.sharp(), 3)                       # all edges
```

- the faces on both sides can be flat, round or free-form, such as a pipe that runs into another
- edges that meet at a corner should go into one call, `part.fillet(a | b | c, 2)`, so that the corner is rounded too
- the new faces are `part.faces.fillet`
- `part.chamfer(edges, r)` takes the same choices, and makes a flat in place of the arc, named `part.faces.chamfer`. It goes between the two places where the ball touches, so how far it cuts back depends on the angle between the faces: `r / tan(angle/2)`

  | angle of the edge | 60° | 90° | 120° | 135° |
  |---|---|---|---|---|
  | cuts back | 1.73 r | r | 0.58 r | 0.41 r |

- `sharp=40`: bends of more than 40 degrees are edges, where a face or a run of edges ends. Smaller ones are a round face made of flats. For a real octagon in place of a coarse circle, use less than 45
- `uneven=r/10`: folds within a face that are no deeper than this are only an uneven face
- `fn`: flats in a full circle, as for a cylinder
- `FilletError` is raised if there is no such fillet or chamfer.

# motivation

to escape openscad syntax - op wrapping and nesting is an editing nightmare compared to `A + B.move(...) - C` style

to escape openscad render times - manifold lib is 1000x faster for high-poly boolean ops

to enable easier prototyping of mesh algorithms in the CAD environment
