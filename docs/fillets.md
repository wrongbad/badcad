# fillets

`part.fillet(edges, r)` rolls a ball along the edges. `part.chamfer(edges, r)` makes a flat instead. new faces are blue

## flat faces

```py
from badcad import *

box = cube(40, 30, 20)
f   = box.faces

floor, wall, side = cube(40, 30, 6), cube(40, 6, 30), cube(6, 30, 30)
niche = floor + wall + side
seams = (floor.faces.top & wall.faces.back) | (floor.faces.top & side.faces.right) | (wall.faces.back & side.faces.right)

plate, block = cube(40, 30, 6), cube(16, 12, 14).move(12, 9, 0)
step    = plate + block
foot    = plate.faces.top & block.faces

void    = cube(30, 30, 20).move(10, 10, 10)
room    = cube(50, 50, 40) - void
inner   = room.faces(void.faces).sharp()
pyramid = hull_points([(25, 2, 0), (3, 24, 0), (-22, 8, 0), (-15, -21, 0), (12, -20, 0), (2, 3, 26)])
```

| one edge | two at a corner | three at a corner |
|---|---|---|
| ![one edge](../img/fillets/one.png) | ![two edges](../img/fillets/two.png) | ![three edges](../img/fillets/three.png) |
| `box.fillet(f.top & f.front, 6)` | `box.fillet(f.top & (f.front \| f.left), 6)` | `box.fillet(f.top & f.front \| f.top & f.left \| f.front & f.left, 6)` |

| all edges | inside edges | a cavity, cut open |
|---|---|---|
| ![all edges](../img/fillets/all.png) | ![three inside edges](../img/fillets/inside.png) | ![cavity](../img/fillets/cavity.png) |
| `box.fillet(f.sharp(), 4)` | `niche.fillet(seams, 6)` | `room.fillet(inner, 5).trim_by_plane(y=1, offset=25)` |

| all round a block | one radius after another | a crooked pyramid |
|---|---|---|
| ![foot of a block](../img/fillets/block.png) | ![two radii](../img/fillets/radii.png) | ![pyramid](../img/fillets/pyramid.png) |
| `step.fillet(foot, 4)` | `box.fillet(f.top & f.front, 3).fillet(f.top & f.left, 8)` | `pyramid.fillet(pyramid.faces.sharp(), 2)` |

## all edges at once

inside and outside edges can go in one call, also where they share a corner. there, a smooth patch goes over from one to the
other

```py
plate  = cube(44, 40, 6, center=True).align(zmax=0)
block  = cube(16, 12, 14, center=True).align(zmin=0)
island = plate + block
around = plate.faces.top & block.faces | island.faces(block.faces).sharp()

pocket = cube(40, 30, 20) - cube(22, 16, 12).move(9, 7, 8)

arm    = cube(36, 10, 10, center=True)
cross  = arm + arm.rotate(z=90) + arm.rotate(y=90)

t      = np.arange(10) * np.pi/5
d      = np.where(np.arange(10) % 2, 8, 16)
star   = plate + polygon(np.stack([d * np.cos(t), d * np.sin(t)], axis=1)).extrude(9)

steps  = cube(28, 24, 10) + cube(18, 16, 20).move(-3, -3, 3) - cube(14, 12, 20).move(18, 15, 6)

slab, bar = cube(34, 26, 8, center=True), cube(12, 10, 34, center=True).rotate(20, 25, 30)
tilted = slab + bar
slot   = slab - bar

stone  = hull_points([(20, 2, 0), (4, 20, 0), (-18, 9, 0), (-14, -16, 0), (11, -17, 0), (13, 3, 15), (-3, 11, 18), (-8, -8, 13)])
die    = cube(20, 20, 20)
```

| a block, its foot and its edges | a pocket | three bars, six edges at a corner |
|---|---|---|
| ![block on a plate](../img/fillets/island.png) | ![pocket](../img/fillets/pocketall.png) | ![cross](../img/fillets/cross.png) |
| `island.fillet(around, 2.5)` | `pocket.fillet(pocket.faces.sharp(), 2)` | `cross.fillet(cross.faces.sharp(), 2.5)` |

| a star on a plate | steps, with corners close together | a tilted bar through a slab |
|---|---|---|
| ![star](../img/fillets/star.png) | ![steps](../img/fillets/steps.png) | ![tilted bar](../img/fillets/tilted.png) |
| `star.fillet(star.faces.sharp(), 1.5)` | `steps.fillet(steps.faces.sharp(), 1.2)` | `tilted.fillet(tilted.faces.sharp(), 1.2)` |

| a tilted slot | a stone | `r` is half of the cube |
|---|---|---|
| ![tilted slot](../img/fillets/slot.png) | ![stone](../img/fillets/stone.png) | ![cube to ball](../img/fillets/ball.png) |
| `slot.fillet(slot.faces.sharp(), 1.2)` | `stone.fillet(stone.faces.sharp(5), 2, sharp=5)` | `die.fillet(die.faces.sharp(), 10)` |

## round the corner

the ball does not stop where a wall ends. it turns round the corner, and goes on along the next wall

```py
knob  = cube(14, 12, 1.5, center=True).align(zmin=0)
blade = polygon([(-16, -1.5), (16, 0), (-16, 1.5)]).extrude(12)
globe = sphere(d=32, fn=96)
peg   = cube(12, 10, 24, center=True).move(z=14)

drum  = cylinder(d=24, h=24, center=True).rotate(x=90)
brick = cube(26, 20, 16, center=True).rotate(8, -35, 6).move(-12, -8, 8)
odd   = drum + brick
tilt  = cube(26, 20, 16, center=True).rotate(13, 18, 41).move(-14, -13, 11)
crack = drum + tilt         # a corner of the box hangs over the drum
ell   = cube(40, 30, 8) + cube(8, 30, 30)
```

| lower than the ball | a blade | a square peg on a ball |
|---|---|---|
| ![low block](../img/fillets/low.png) | ![blade](../img/fillets/knife.png) | ![peg on a ball](../img/fillets/globe.png) |
| `(plate + knob).fillet(plate.faces.top & knob.faces, 3)` | `(plate + blade).fillet(plate.faces.top & blade.faces.side, 2.5)` | `(globe + peg).fillet(globe.faces & peg.faces, 2.5)` |

| a box off the end of a drum | the same as a chamfer | two blocks that lie flush, all edges |
|---|---|---|
| ![box and drum](../img/fillets/odd.png) | ![box and drum](../img/fillets/oddchamfer.png) | ![L of two blocks](../img/fillets/ell.png) |
| `odd.fillet(drum.faces & brick.faces, 2.5)` | `odd.chamfer(drum.faces & brick.faces, 2)` | `ell.fillet(ell.faces.sharp(), 2.5)` |

Here a corner of the box hangs over the drum, and the ball is too big for the crack between them. So it rests on the edge
of the box instead of its face.

| a narrow crack | a ball that fits only in part | a ball that is wider than the crack |
|---|---|---|
| ![crack](../img/fillets/crack.png) | ![filled crack](../img/fillets/crack2.png) | ![filled crack](../img/fillets/crack4.png) |
| `crack` | `crack.fillet(drum.faces & tilt.faces, 2.5)` | `crack.fillet(drum.faces & tilt.faces, 4)` |

## round faces

```py
base   = cube(40, 40, 6, center=True)
post   = cylinder(d=16, h=20)
stand  = base + post
foot   = base.faces.top & post.faces.side
rim    = post.faces.top & post.faces.side

pin    = cylinder(d=10, h=16)
hole   = cylinder(d=20, h=20).move(z=6)
cup    = cube(36, 36, 20, center=True).align(zmin=0) - hole
edges  = cup.faces.cube.top & hole.faces.side | hole.faces.bottom & hole.faces.side

ball   = sphere(d=18, fn=128)
moon   = sphere(d=14, fn=128).move(10, 4, 3)
pipe   = cylinder(d=20, h=44, center=True)
bulb   = sphere(d=16).move(11, 0, 1)
cone   = conic(h=25, d1=16, d2=8).rotate(y=90)
branch = lambda d: cylinder(d=d, h=25).rotate(y=90)
b12, b19, b20 = branch(12), branch(19), branch(20)
```

| foot and rim of a post | r almost as large as the post | mouth and floor of a hole |
|---|---|---|
| ![post](../img/fillets/post.png) | ![dome](../img/fillets/dome.png) | ![hole](../img/fillets/hole.png) |
| `stand.fillet(foot \| rim, 3)` | `pin.fillet(pin.faces.top & pin.faces.side, 4.95)` | `cup.fillet(edges, 3).trim_by_plane(y=1)` |

| ball on ball | ball on pipe | cone into pipe |
|---|---|---|
| ![two balls](../img/fillets/balls.png) | ![ball on pipe](../img/fillets/bulb.png) | ![cone into pipe](../img/fillets/cone.png) |
| `(ball + moon).fillet(ball.faces & moon.faces, 2)` | `(pipe + bulb).fillet(pipe.faces & bulb.faces, 2)` | `(pipe + cone).fillet(pipe.faces & cone.faces, 3)` |

| 12 mm pipe into 20 mm | 19 mm into 20 mm | equal pipes |
|---|---|---|
| ![12 into 20](../img/fillets/pipe12.png) | ![19 into 20](../img/fillets/pipe19.png) | ![20 into 20](../img/fillets/pipe20.png) |
| `(pipe + b12).fillet(pipe.faces & b12.faces, 4)` | `(pipe + b19).fillet(pipe.faces & b19.faces, 4)` | `(pipe + b20).fillet(pipe.faces & b20.faces, 4)` |

## free form

```py
base = cube(44, 44, 5, center=True).align(zmax=0)

t    = np.arange(90) * 2*np.pi/90
d    = 12 + 2.5 * np.cos(2*t) + 1.8 * np.sin(3*t)
bean = polygon(np.stack([d * np.cos(t), d * np.sin(t)], axis=1)).extrude(16)
hole = bean.move(z=-8)
lean = bean.warp_batch(lambda p: p + p[:, 2:] * (.4, .2, 0))

t    = np.linspace(np.pi/3, 5*np.pi/3, 48)
drop = polygon([(18, 0), *zip(9 * np.cos(t), 9 * np.sin(t))]).extrude(16).move(-4)

x     = np.linspace(-16, 16, 60)
snake = sweep(circle(d=9), np.stack([x, 5 * np.sin(x / 7), 0*x], axis=1))

def crumple(p):
    x, y, z = p.T
    return np.stack([x + 1.5*np.sin(z/9), y*(1 + .01*x) + .01*x**2, z + .4*np.sin(x/3)], axis=1)

big, small = cylinder(d=20, h=44, center=True, fn=48), cylinder(d=12, h=26, fn=40).rotate(y=90)
rough = (big + small).refine_to_length(2.5).warp_batch(crumple)
```

| any outline | as a hole | leaning |
|---|---|---|
| ![bean](../img/fillets/bean.png) | ![bean hole](../img/fillets/beanhole.png) | ![leaning bean](../img/fillets/lean.png) |
| `(base + bean).fillet(base.faces.top & bean.faces.side, 3)` | `(base - hole).fillet(base.faces.top & hole.faces.side, 2)` | `(base + lean).fillet(base.faces.top & lean.faces.side, 2)` |

| one sharp corner | a swept bar, half sunk | a crumpled mesh |
|---|---|---|
| ![teardrop](../img/fillets/drop.png) | ![swept bar](../img/fillets/snake.png) | ![crumpled pipes](../img/fillets/crumpled.png) |
| `(base + drop).fillet(base.faces.top & drop.faces.side, 3)` | `(base + snake).fillet(base.faces.top & snake.faces, 2)` | `rough.fillet(big.faces.side & small.faces.side, 2)` |

## edge or round?

bends of more than `sharp` degrees are edges, 40 by default. this post has 8 flats, so it bends by 45

```py
post = cylinder(d=20, h=16, fn=8)
```

| an octagon | a coarse round post |
|---|---|
| ![octagon](../img/fillets/sharp30.png) | ![round](../img/fillets/sharp50.png) |
| `post.fillet(post.faces.sharp(30), 3, sharp=30)` | `post.fillet(post.faces.sharp(50), 3, sharp=50)` |

## chamfers

| all edges | equal pipes | a crooked pyramid |
|---|---|---|
| ![box](../img/fillets/chamferbox.png) | ![pipes](../img/fillets/chamferpipes.png) | ![pyramid](../img/fillets/chamferpyramid.png) |
| `box.chamfer(f.sharp(), 4)` | `(pipe + b20).chamfer(pipe.faces & b20.faces, 4)` | `pyramid.chamfer(pyramid.faces.sharp(), 2)` |

| inside and outside edges | six edges at a corner | a tilted bar |
|---|---|---|
| ![pocket](../img/fillets/chamferpocket.png) | ![cross](../img/fillets/chamfercross.png) | ![tilted bar](../img/fillets/chamfertilted.png) |
| `pocket.chamfer(pocket.faces.sharp(), 2)` | `cross.chamfer(cross.faces.sharp(), 2)` | `tilted.chamfer(tilted.faces.sharp(), 1.2)` |

a chamfer cuts back by the same distance on both faces, whatever their angle. with `@`, each side can have its own size:
`f.top @ 12` is 12 across the top, measured from its edges

| one edge | foot of a post | all edges, but more on the top |
|---|---|---|
| ![two sizes](../img/fillets/uneven.png) | ![skirt](../img/fillets/skirt.png) | ![wide top](../img/fillets/widetop.png) |
| `box.chamfer(f.top @ 12 & f.front @ 5)` | `stand.chamfer(foot @ 4 & stand.faces.cube.top @ 8)` | `box.chamfer(f.sharp() @ 2 \| f.top @ 6)` |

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

### corners

round an inside corner, as at the rim of a pocket, a chamfer keeps its distance too, so the flat turns as a cone.
`join_type='miter'` runs the flats on until they meet, for crisp corners. the sharper the corner, the further out that is, and
with `miter_limit=2` those under 60° stay round. the [readme](../README.md#fillets-and-chamfers) shows both on the same letters

## limits

- on `opencascade`, a chamfer only turns round a corner where the walls stand square on a flat face. else it raises `FilletError`,
  and `join_type='miter'` may do
- where edges meet at very sharp angles, more so with outside and inside edges at one corner, you may get a `FilletError`. a
  smaller `r` can help
- where the ball is larger than a wall is thick, it can't pass, and you get a `FilletError`. for a long wall, `r`
  can be up to half of its thickness
- strongly crumpled meshes can raise `FilletError`, or keep a tiny tunnel
- opposite fillets that touch exactly (`r` is half the thickness) can leave tunnels too small to see
- an `r` that does not fit raises `FilletError`. on `manifold` two fillets that need the same space do too, and the ball rolls
  on the flats of the mesh, so a round post takes a bit less than its radius. the message names the largest `r` that fits
- `r` well above the size of the part gets less exact, and not always with a warning. compare `volume()` and `bounding_box()`

## how it works

this is about the `manifold` engine. `opencascade` has its own fillets, and badcad only calls them

```py
ground = cube(40, 30, 6)
tower  = cube(16, 12, 14).move(12, 9, 0)
joint  = ground + tower
seam   = ground.faces.top & tower.faces

rolls  = [sphere(r=4).move(x, y, 10) for x, y in ((12, 5), (28, 5), (32, 9), (32, 21), (28, 25), (12, 25), (8, 21), (8, 9))]
pipes  = [rolls[i].hull(rolls[i+1]) for i in (0, 2, 4, 6)]
```

| a ball touches both faces | each edge has its pipe | what the pipes leave is the fillet |
|---|---|---|
| ![ball in a corner](../img/fillets/howball.png) | ![pipes along the edges](../img/fillets/howpipes.png) | ![fillet](../img/fillets/howfillet.png) |
| `joint + rolls[1]` | `joint + sum(pipes[1:], pipes[0])` | `joint.fillet(seam, 4)` |

a call comes down to a list of edges, with a size on each side. that list is a graph, and everything else is a walk over it:

1. **the graph.** the edges are lines of the mesh. where exactly two of them go on as one, both inside or both outside, they
   are one run. where edges end, branch, or change between inside and outside, there is a node
2. **halfpipes.** along each run, a ball rolls over the triangles on the two sides. its two contacts draw the rims, and between
   the rims it leaves a strip of a pipe. at a bend, two strips meet in a miter, or the ball turns round a corner and leaves a
   piece of itself. a chamfer needs no ball, since you give it the two distances: its rims are that far from the edge, measured
   over the mesh
3. **nodes.** at a node, the pipes are cut back to where their rims cross. if they don't cross, a curve over the face joins
   them. inside of that, there is a patch. if the cuts at both ends take all of a short pipe, its two nodes share one patch
4. **sewing.** the rims are cut into the old faces, what was between them is dropped, and the strips and patches go in its
   place. all other triangles keep their face names. the new ones are `fillet` or `chamfer`

the patch is part of the ball if all pipes end at the same ball, as at the corner of a box. else it is the smooth sheet that
bends least, and comes in level with the strips and faces round it. between the flats of chamfers it is made of
plain triangles, without dents if all edges are outside ones

### why like this

**one way for all shapes.** nothing asks if this is a box, a hole or a pipe, or how many edges meet. inside or outside is only
a sign: on which side of the edge the ball is. so what works for the star also works for the stone

**the mesh is the truth.** the ball rolls on the flats that are there, not on the cylinder that they stand for. so there is no
guessing of curves, and a crumpled mesh is no special case. but a post with 64 flats is a bit thinner than its radius, and a
ball that would just fit in the real one may not fit in the mesh. use a higher `fn`, or `opencascade`, if that matters

**no loose tools.** the usual way with meshes is to build a tool for each edge, and to add or cut it. then surfaces that should
be the same are only almost the same, and that leaves slits, films and crumbs. here the new faces share their points with the
old ones

**one step for all edges.** at a shared corner the order would matter, if edges were done one by one. and a second fillet would
have to follow the many slim triangles of the first

**an error, not a guess.** if two pipes need the same piece of a face, which one should win? you can say that better: take a
smaller `r`, or separate calls. the result is checked too. rims may not cross, and the mesh must be closed

**what you pay.** all this is python and numpy, so an edge with hundreds of bends takes seconds. and the patches where inside
and outside edges meet are smooth, but there is no ball behind them, so their radius is not exactly `r`
