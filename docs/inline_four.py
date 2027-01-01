"""Build the cutaway engine from the README and write InlineFour-Machined.glb.

Run with badcad installed from this checkout and the DejaVu Sans font available.
The two clips show a four-stroke cycle and the assemblies separating.
This is a motion study in millimeters. Valve motion is prescribed, the belt
is unmarked and stationary, and the model omits the fluid circuits.
"""

from badcad import *
from math import pi, cos, sin, radians, degrees, asin, sqrt
from functools import lru_cache

scene = Scene()
alloys = dict(
    cast=('#476079', 0.54, 0.43),
    edge=('#A3B2C1', 0.74, 0.32),
    steel=('#8596A6', 0.83, 0.25),
    alu=('#D6DADC', 0.78, 0.27),
    dark=('#354353', 0.74, 0.28),
    brass=('#DC9B4D', 0.78, 0.27),
    red=('#E74924', 0.34, 0.3),
    black=('#191F28', 0.07, 0.56),
    white=('#FAF6E8', 0.1, 0.3),
    rod=('#CFB58D', 0.73, 0.3),
    blue=('#31BFCB', 0.35, 0.27),
)
materials = {k: Material(*v) for k, v in alloys.items()}


def add(g, s, n, m, x=0, y=0, z=0, rx=0, ry=0, rz=0):
    return g.add(s, n, material=materials[m]).rotate(rx, ry, rz).move(x, y, z)


def C(r, n=48):
    return circle(r=r, fn=n)


def rect(a, b, r):
    return square(a - 2 * r, b - 2 * r, center=True).offset(r, join_type='round', circular_segments=28)


# Select end faces before orienting the extrusion, like the README cam and gear.
def cut(part, query, width, tag):
    result = part.chamfer(query, width, join_type='miter')
    delta = part.volume() - result.volume()
    assert 0 < delta < 0.15 * part.volume(), (tag, delta)
    assert len(part.decompose()) == len(result.decompose()), tag
    print(tag, width, round(delta, 4))
    return result


_finished = {}


def finish(s, width, tag='end faces', sides=False):
    if tag in ('liner', 'main housing', 'cam bridge') and tag in _finished:
        return _finished[tag]
    f = s.faces
    edges = f.top | f.bottom
    if sides:
        edges = edges | f.side.sharp()
    result = cut(s, edges, width, tag)
    if tag in ('liner', 'main housing', 'cam bridge'):
        _finished[tag] = result
    return result


@lru_cache(None)
def strip(a, b, r, h, edge):
    return finish(rect(a, b, r).extrude(h), edge)


def X(p, w, b=0, tag='axial'):
    s = p.extrude(w, center=True)
    if b:
        s = finish(s, b, tag)
    return s.rotate(x=90).rotate(z=90)


@lru_cache(None)
def turn(r, w, hole=0, b=0.6, n=56):
    pts = [
        (hole, -w / 2),
        (r - b, -w / 2),
        (r, -w / 2 + b),
        (r, w / 2 - b),
        (r - b, w / 2),
        (hole, w / 2),
    ]
    if hole:
        # Both mouths of each turned sleeve. Keep enough land on narrow races.
        v = min(0.48, 0.23 * (r - hole), 0.22 * w)
        pts = [(hole, -w / 2 + v), (hole + v, -w / 2), *pts[1:-1], (hole + v, w / 2), (hole, w / 2 - v)]
    return polygon(pts).revolve(fn=n)


def journal(g, n, m, x, y, z, r, w, h=0, b=0.6):
    return add(g, turn(r, w, h, b), n, m, x, y, z, ry=90)


blank = cylinder(r=5, h=5, fn=24, center=True)
socket = C(2.8, 6).extrude(4).move(z=-0.5)
hexhead = finish(blank, 0.6, 'screw head') - socket
hexhead = cut(hexhead, blank.faces.top & socket.faces.side, 0.32, 'socket entry')


def bolt(g, x, y, z, orient='front', size=1):
    rx, ry = {'front': (90, 0), 'top': (0, 0), 'right': (0, 90), 'left': (0, -90)}[orient]
    for s, off, m, n in [
        (turn(6.4, 1.2, 0, 0.25, 24), 0.6, 'dark', 'Washer'),
        (hexhead, 3.7, 'alu', 'Socket screw'),
    ]:
        g.add(s, n, material=materials[m]).move(z=off).scale(size, size, size).rotate(rx, ry).move(
            x, y, z
        )


groups = []


def module(name, dx=0, dy=0, dz=0):
    g = scene.group(name, extras={'pull': [dx, dy, dz]})
    groups.append((g, dx, dy, dz))
    return g


block = module('Block', 0, 154, 0)
sump = module('Oil pan', 0, 50, -120)
head = module('Cylinder head', 0, 130, 87)
cover = module('Cam cover', 0, 75, 149)
bottom = module('Crankshaft', 0, -25, -93)
camgroup = module('Camshaft', 0, -30, 105)
timing = module('Timing drive', 126, 0, 0)
fly = module('Flywheel', -101, 0, -40)
crank = bottom.group('Throws')
cam = camgroup.group('Cam').move(z=256)
wheels = [timing.group('Lower pulley'), timing.group('Upper pulley').move(z=256)]
fw = fly.group('Ring gear')
centers = [-138, -46, 46, 138]
mains = [-184, -92, 0, 92, 184]
phases = [0, 540, 180, 360]


# Machined deck and bore liners. Section plane lies just ahead of bore center.
def section(w, d, rad, z, h, mat, g, holes=0, front=-3):
    p = rect(w, d, rad)
    if holes:
        for x in centers:
            p -= C(holes, 80).move(x, 0)
    p &= square(600, 200, center=True).move(0, 100 + front)
    body = p.extrude(h)
    if mat not in ('red', 'black'):
        body = finish(body, 0.7 if mat == 'cast' else 0.55, 'section ' + str(z), True)
    add(g, body, 'Section casting', mat, z=z)


section(392, 120, 14, 68, 115, 'cast', block, 43)
section(396, 128, 13, 183, 6, 'edge', block, 43)
section(393, 126, 12, 189, 2, 'red', block, 40)
section(396, 128, 14, 191, 6, 'alu', head, 39)
section(391, 117, 13, 197, 18, 'cast', head, 0, 14)
rail = rect(388, 83, 8).move(0, 17)
for x in centers:
    for dx in [-17, 17]:
        rail -= C(11).move(x + dx, 0)
rail &= square(430, 80, center=True).move(0, 39)
add(head, finish(rail.extrude(6), 0.48, 'valve seats', True), 'Seat carrier', 'edge', z=193)
section(394, 124, 12, 215, 5, 'edge', head, 0, 14)
section(390, 120, 11, 220, 51, 'cast', head, 0, 26)
section(396, 128, 14, 271, 3, 'black', cover, 0, 22)
section(395, 125, 15, 274, 8, 'red', cover, 0, 18)
lid = cube(389, 116, 27, center=True)
lid = lid.fillet(lid.faces.sharp(), 6, fn=5).trim_by_plane(y=1, offset=0)
add(cover, lid, 'Enamel cover', 'red', z=295.5)
for y in [10, 20, 30, 40]:
    add(cover, strip(324, 4, 1.9, 2.4, 0.38), 'Polished rib', 'alu', 0, y, 309)
for x in mains:
    add(head, strip(14, 32, 6, 32, 0.65), 'Cam support', 'cast', x, 24, 220)
    bolt(cover, x, 28, 309, 'top', 0.88)
    bolt(cover, x, 0, 294, 'front', 0.86)
for i, x in enumerate(centers):
    label = text('0' + str(i + 1), size=12, font='DejaVu Sans', fn=4)
    add(cover, label.extrude(0.8), 'Cylinder ID', 'white', x - 8, 0, 292, rx=90)
    p = (C(42.96, 80) - C(39.8, 80)) & square(120, 120, center=True).move(0, 57)
    add(block, finish(p.extrude(121), 0.48, 'liner', True), 'Honed sleeve', 'steel', x, 0, 68)
    # Tubular ports through rear of head
    for side, m in [(-1, 'blue'), (1, 'red')]:
        u = x + side * 17
        add(head, turn(13, 32, 9), 'Port flange', m, u, 73, 205, rx=90)
        add(head, turn(11.5, 4, 9), 'Seat', 'brass', u, 0, 195)
section(396, 136, 14, 57, 11, 'edge', block, 40)
section(392, 145, 15, -54, 111, 'cast', block, 0, 62)
section(402, 151, 14, -63, 9, 'edge', block, 0, 0)
section(400, 150, 13, -66, 3, 'red', sump, 0, 0)
section(401, 151, 14, -72, 6, 'dark', sump, 0, 0)
pan = cube(375, 130, 42, center=True)
pan = pan.fillet(pan.faces.sharp(), 10, fn=5).trim_by_plane(y=1, offset=0)
add(sump, pan, 'Wet sump', 'cast', z=-93)
for x in range(-160, 161, 20):
    add(sump, strip(5, 33, 2, 3, 0.48), 'Cooling fin', 'steel', x, 0, -92, rx=90)
for x in mains:
    for z in [-58, 62, 186]:
        bolt(block, x, 0 if z < 0 else -3, z, 'front', 0.67)
    # Support towers and bearing caps
    cap = (C(27) + rect(44, 82, 10).move(0, 16) + rect(77, 29, 8).move(29, 7)) - C(19)
    add(block, X(cap, 16, 0.95, 'main housing'), 'Main bearing housing', 'cast', x)
    journal(block, 'Main shell', 'brass', x, 0, 0, 19, 17, 16.6)
    journal(crank, 'Main journal', 'alu', x, 0, 0, 16.5, 38)
    for y in [-15, 15]:
        bolt(block, x, y, -23, 'top', 0.68)
    p = (C(16) + rect(24, 38, 8).move(0, -17)) - C(10)
    add(head, X(p, 14, 0.78, 'cam bridge'), 'Cam bridge', 'edge', x, 0, 256)
    journal(head, 'Cam bearing', 'brass', x, 0, 256, 12, 16, 9.6)
    bolt(head, x, -16, 256, 'front', 0.84)
    for z in [90, 120, 150, 177]:
        add(block, strip(12, 19, 5, 4, 0.65), 'Web boss', 'edge', x, -3, z, rx=90)
        bolt(block, x, -7, z, 'front', 0.64)
for z in [82, 125, 167]:
    add(block, strip(374, 7, 3, 6, 0.58), 'Reinforcement', 'cast', 0, 65, z, rx=90)
journal(cam, 'Chilled iron shaft', 'steel', 12, 0, 0, 9.4, 424)
journal(crank, 'Drive nose', 'steel', 211, 0, 0, 13, 35)
journal(crank, 'Output hub', 'dark', -210, 0, 0, 19, 24)
# Crank webs are tapered into radiused counterweights.
web = hull2d(C(17).move(0, 37), C(22), C(24).move(0, -29))
websolid = X(web, 15, 1.15, 'crank cheek')
beam = hull2d(C(14).move(0, 16), C(10).move(0, 108))
recess = hull2d(C(8).move(0, 29), C(5).move(0, 94))
forging = (beam - C(15) - C(10).move(0, 117)).extrude(12, center=True)
tool = recess.extrude(7, center=True)
shank = forging - tool.move(z=7.5) - tool.move(z=-7.5)
# Chamfer the perimeter and both pocket entrances together.
shank = cut(shank, forging.faces.top | forging.faces.bottom, 0.78, 'rod and pockets')
shank = shank.rotate(x=90).rotate(z=90)
skirt = cylinder(r=39.35, h=44, center=True, fn=80).move(z=6)
cavity = turn(33, 48).move(z=-3)
pin = X(C(9.2), 90)
piston = finish(skirt, 1.2, 'piston outer') - cavity - pin
piston = cut(piston, skirt.faces.side & pin.faces.side, 0.56, 'pin mouth')
for z in (13, 18, 23):
    piston -= turn(42, 2.6, 37, 0.15).move(z=z)
dish = cylinder(r=28, h=5, center=True, fn=56).move(z=28)
dish = cut(dish, dish.faces.bottom, 0.9, 'dish tool')
piston -= dish
piston = cut(piston, skirt.faces.top & dish.faces.side, 0.68, 'crown pocket')
spring = sweep(C(1.35, 8), helix(r=8, pitch=4.4, turns=5).points(lambda r: 22))
lobe = X(hull2d(C(13), C(6).move(0, -14)), 14, 0.68, 'cam lobe')
motions = []
for i, (x, phase) in enumerate(zip(centers, phases)):
    s = 1 if i in [0, 3] else -1
    for side in [-1, 1]:
        add(crank, websolid, 'Counterweight', 'steel', x + side * 19.5, 0, 0, rx=0 if s == 1 else 180)
        journal(crank, 'Balance plug', 'dark', x + side * 27, 0, -32 * s, 10, 2, 0, 0.4)
    journal(crank, 'Crank pin', 'alu', x, 0, 37 * s, 14, 24)
    pg = module('Piston ' + str(i + 1), 0, -104, 30)
    rg = module('Rod ' + str(i + 1), 0, -69, -30)
    p = pg.group('Crown').move(x, 0, 117 + 37 * s)
    rod = rg.group('Connecting rod').move(x, 0, 37 * s)
    add(p, piston, 'Slipper skirt', 'alu')
    for z in (13, 18, 23):
        add(
            p,
            turn(39.45, 2.3, 37, 0.24),
            'Oil control' if z == 13 else 'Compression ring',
            'brass' if z == 13 else 'dark',
            z=z,
        )
    journal(p, 'Wrist pin', 'steel', 0, 0, 0, 9, 76, 5)
    for side in [-1, 1]:
        journal(p, 'Pin boss', 'alu', side * 24, 0, 0, 13, 19, 9.2)
    add(rod, shank, 'Forged beam', 'rod')
    journal(rod, 'Big end', 'rod', 0, 0, 0, 21, 21, 14.7)
    journal(rod, 'Bearing', 'brass', 0, 0, 0, 15, 22, 14.1)
    journal(rod, 'Small end', 'rod', 0, 0, 117, 13, 19, 9.1)
    for y in [-16, 16]:
        bolt(rod, 0, y, 14, 'top', 0.64)
    motions.append((p, rod, phase, []))
    for j, (name, peak, col) in enumerate([('Intake', 450, 'blue'), ('Exhaust', 270, 'red')]):
        xx = x + 34 * j - 17
        add(cam, lobe, name + ' lobe', 'alu', xx, rx=-(peak + phase) / 2)
        vg = module(name + ' ' + str(i + 1), 0, -50, 58)
        initial = max(0, 14 * cos(radians((phase + peak) / 2)) - 7)
        v = vg.group(name).move(xx, 0, -initial)
        coil = vg.group('Spring').scale(z=1 - initial / 22).move(xx, 0, 208)
        add(coil, spring, 'Return spring', 'brass')
        add(v, turn(3.2, 48), 'Stem', 'alu', z=216)
        add(v, turn(13, 3.5, 0, 1), 'Poppet', 'alu', z=191.5)
        add(v, turn(12, 4), 'Retainer', col, z=233)
        add(v, turn(14.2, 8), 'Bucket', 'steel', z=239)
        add(vg, turn(10.5, 5, 3.5), 'Guide', 'steel', xx, 0, 204)
        motions[-1][3].append((v, coil, phase + peak))


# Two-to-one timing drive and lightened flywheel.
def pulley(g, x, r, n, w, holes, face, m):
    profile = C(r - 1.2, n * 3)
    tooth = rect(3.8, 4, 0.75).move(r - 1.9, 0)
    for j in range(n):
        profile += tooth.rotate(j * 360 / n)
    for j in range(holes):
        profile -= C(r * 0.165, 26).move(r * 0.64, 0).rotate(j * 360 / holes)
    add(g, X(profile, w, 0.46, 'toothed rim'), 'Toothed rim', m, x)
    for side in [-1, 1]:
        journal(g, 'Retaining lip', 'alu', x + side * (w * 0.5 + 0.8), 0, 0, r + 1.1, 1.6, r - 6, 0.3)
    journal(g, 'Hub', 'dark', x + face * (w * 0.5 + 2), 0, 0, r * 0.32, 5, 0, 0.5)
    bolt(g, x + face * (w * 0.5 + 4.5), 0, 0, 'right' if face == 1 else 'left', 1.2)


pulley(fw, -215, 88, 88, 16, 10, -1, 'steel')
for n in range(6):
    bolt(fw, -226, 19 * sin(n * pi / 3), 19 * cos(n * pi / 3), 'left', 0.84)
for j, r in enumerate([24, 48]):
    pulley(wheels[j], 218, r, r, 16, 6 if not j else 8, 1, 'brass')


def loop(d):
    return hull2d(C(24 + d, 96), C(48 + d, 96).move(0, 256))


add(timing, X(loop(4) - loop(0.4), 13), 'Timing belt', 'black', 218)
for x in [213, 223]:
    add(timing, X(loop(4.2) - loop(3.95), 1), 'Belt piping', 'rod', x)


def pose(f, a):
    for g, t in [(crank, a), (cam, a / 2), (fw, a), (wheels[0], a), (wheels[1], a / 2)]:
        f[g].rotate(x=t)
    for p, r, phase, vs in motions:
        theta = radians(a - phase)
        y = -37 * sin(theta)
        z = 37 * cos(theta)
        rest = 37 * cos(radians(phase))
        f[p].move(z=z + sqrt(117**2 - y * y) - 117 - rest)
        f[r].rotate(x=degrees(asin(y / 117))).move(y=y, z=z - rest)
        for v, c, peak in vs:
            lift = max(0, 14 * cos(radians((a - peak) / 2)) - 7)
            initial = max(0, 14 * cos(radians(peak / 2)) - 7)
            f[v].move(z=initial - lift)
            f[c].scale(z=(22 - lift) / (22 - initial))


run = scene.add(Animation('Four stroke cycle', 4, loop=True))
for f in run.frames(161):
    pose(f, 720 * f.t)
pull = scene.add(Animation('Explode', 2))
for f in pull.frames(3):
    for g, x, y, z in groups:
        f[g].move(x * f.t, y * f.t, z * f.t)
scene.glb('InlineFour-Machined.glb')
