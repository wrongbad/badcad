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

| foot and rim of a post | r as large as the post | mouth and floor of a hole |
|---|---|---|
| ![post](../img/fillets/post.png) | ![dome](../img/fillets/dome.png) | ![hole](../img/fillets/hole.png) |
| `stand.fillet(foot \| rim, 3)` | `pin.fillet(pin.faces.top & pin.faces.side, 5)` | `cup.fillet(edges, 3).trim_by_plane(y=1)` |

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

## a radius that changes

`r` can be a function of the place `p` on the edge

| from end to end | round a post | all edges |
|---|---|---|
| ![ramp](../img/fillets/ramp.png) | ![wavy foot](../img/fillets/wave.png) | ![all edges, larger at the top](../img/fillets/grow.png) |
| `box.fillet(f.top & f.front, lambda p: 2 + p[0]/5)` | `stand.fillet(foot, lambda p: 5 + 2.5*np.sin(3*np.arctan2(p[1], p[0])))` | `box.fillet(f.sharp(), lambda p: 1 + p[2]/4)` |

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

two distances give a flat that is not the same on both sides. the first is on the face that comes first in the query

| more on top | foot of a post | rim of a post, with a function |
|---|---|---|
| ![two distances](../img/fillets/uneven.png) | ![foot](../img/fillets/skirt.png) | ![rim](../img/fillets/crown.png) |
| `box.chamfer(f.top & f.front, (12, 5))` | `stand.chamfer(foot, (8, 4))` | `stand.chamfer(rim, lambda p: (3, 5 + p[0]/2))` |

## limits

- strongly crumpled meshes can raise `FilletError`, or keep a tiny tunnel
- opposite fillets that touch exactly (`r` is half the thickness) can leave tunnels too small to see
- `r` well above the size of the part gets less exact, with no error. compare `volume()` and `bounding_box()`
