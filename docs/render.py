"""
Runs every snippet in the docs, and draws the images in img/ from them.

    python docs/render.py               # check all, draw all, write the notebook
    python docs/render.py hero dome     # check all, draw only these
    python docs/render.py --check       # draw nothing, write nothing

The ```py blocks of the README run from top to bottom in one namespace. The image
that follows a block shows what the block left behind, as VIEWS says. In the tables
of docs/fillets.md, each image shows what the code below it gives. Blocks of 
```pycon must print exactly what the page says they print, also in DOCUMENTATION.md

It needs nothing that badcad doesn't, apart from pycairo and svgelements for text(), and
the opencascade extra for the snippets about engines.
"""
import ast, doctest, json, os, re, struct, sys, tempfile, time, zlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from badcad.names import Surfaces

BODY = (.93, .78, .22)
ACCENT = (.16, .50, .92)    # faces that a fillet or chamfer made, in docs/fillets.md
EDGE = (.93, .10, .32)      # edges that a query found
LINE = (.17, .15, .10)

# What to draw for each image: its width and height, and a row of (expression, choices).
# _ is the value of the block's last line, as in jupyter
# turn, tilt: where the camera is, in degrees. edges: a query to highlight. span: how many mm fit in the width
# at: the point in the middle
VIEWS = {
    'hero':     (1000, 720, [('part', dict(turn=-32, tilt=30))]),
    'booleans': (1000, 330, [('a + b', {}), ('a & b', {}), ('a - b', {})]),
    'plus':     (640, 420, [('_', dict(turn=-25, tilt=48))]),
    'deathstar': (640, 420, [('_', dict(turn=112, tilt=22))]),
    'sweeps':   (1000, 300, [('twist', dict(tilt=25)), ('hook', dict(turn=-20, tilt=45)), ('duct', dict(tilt=25)), ('spring', dict(tilt=20))]),
    'bolt':     (640, 420, [('_', dict(turn=30, tilt=20))]),
    'txt':      (640, 420, [('_', dict(turn=-12, tilt=62))]),
    'foot':     (640, 420, [('part', dict(edges='foot'))]),
    'follows':  (1000, 340, [('a', dict(edges='foot_a')), ('b', dict(edges='foot_b')), ('c', dict(edges='foot_a'))]),
    'queries':  (1000, 240, [('bracket', dict(edges=q, turn=152, tilt=38)) for q in ('uprights', 'inner', 'outline')]),
    'fillets':  (640, 420, [('_', {})]),
    'corners':  (1000, 380, [('soft', {}), ('three', {})]),
    'pipes':    (640, 460, [('_', dict(turn=28, tilt=22))]),
    'chamfers': (640, 420, [('_', {})]),
    'angles':   (1000, 230, [(f'wedge({a})', dict(turn=-14, tilt=38, span=39)) for a in (60, 90, 120)]),
}

# The tiles in docs/fillets.md
TILE = 500, 400
TILES = {
    'one': {}, 'two': {}, 'three': {}, 'all': {}, 
    'inside': dict(turn=135, tilt=30), 'block': {}, 'radii': dict(crease=15),
    'cavity': dict(turn=20, tilt=25), 'pyramid': dict(tilt=35),
    'post': dict(tilt=22), 'dome': dict(tilt=18), 'hole': dict(turn=-20, tilt=32),
    'balls': dict(turn=-12, tilt=25), 'bulb': dict(turn=30, tilt=20, at=(4, 0, 0), span=36), 
    **{k: dict(turn=30, tilt=20, at=(7, 0, 0), span=42) for k in ('cone', 'pipe12', 'pipe19', 'pipe20', 'chamferpipes')},
    'bean': {}, 'beanhole': dict(tilt=45), 'lean': {}, 'drop': dict(turn=40, tilt=35), 'snake': dict(tilt=40), 
    'crumpled': dict(turn=30, tilt=20, at=(7, 0, 0), span=42, crease=80),
    'sharp30': dict(tilt=35), 'sharp50': dict(tilt=35), 'chamferbox': {}, 'chamferpyramid': dict(tilt=35),
}


# drawing. A z-buffer finds the triangle that each pixel sees, and then all pixels are shaded at once

SUPER = 3       # pixels are averaged from this many in each direction
CREASE = 35     # bends of more degrees than this are drawn as edges, unless a view says otherwise

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

def corner_normals(s):
    """A normal for each corner of each triangle, that is smooth across small bends of one surface"""
    n, tris = s.normals, s.tris
    p = s.verts[tris]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    corner = tris.ravel()
    order = np.argsort(corner, kind='stable')
    first = np.searchsorted(corner[order], np.arange(len(s.verts)))
    count = np.bincount(corner, minlength=len(s.verts))
    # all pairs of corners that are at one vertex
    size = count[corner]
    a = np.repeat(np.arange(len(corner)), size)
    b = order[first[corner[a]] + np.arange(len(a)) - np.repeat(np.cumsum(size) - size, size)]
    ta, tb = a // 3, b // 3
    ok = (s.surface[ta] == s.surface[tb]) & ((n[ta] * n[tb]).sum(1) > np.cos(np.radians(CREASE)))
    total = np.zeros((len(corner), 3))
    np.add.at(total, a[ok], (n[tb] * area[tb, None])[ok])
    flat = np.repeat(n, 3, axis=0)
    size = np.linalg.norm(total, axis=1, keepdims=True)
    return np.where(size > 1e-12, total / np.maximum(size, 1e-12), flat).reshape(-1, 3, 3)


def draw(solid, width, height, turn=-35, tilt=28, edges=None, span=None, at=None, crease=CREASE, margin=.04, color=BODY, accent=BODY):
    """(height, width, 4) picture with a transparent background, from 0 to 1"""
    s = Surfaces(solid.manifold, solid.names)
    W, H = width * SUPER, height * SUPER

    # Camera space: x right, y up, z towards the camera. With a little perspective
    a, e = np.radians((turn, tilt))
    back = np.array((np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)))
    right = np.array((np.cos(a), np.sin(a), 0))
    view = np.stack((right, np.cross(back, right), back))
    middle = (s.verts.min(0) + s.verts.max(0)) / 2
    size = np.linalg.norm(np.ptp(s.verts, axis=0))
    far = 3.2 * size
    def project(p):
        c = (p - middle) @ view.T
        return c, c[..., :2] * (far / (far - c[..., 2:]))
    cam, flat = project(s.verts)
    lo, hi = flat.min(0), flat.max(0)
    centre = (lo + hi) / 2 if at is None else project(np.array(at, float))[1]
    zoom = min(W / (hi - lo)[0], H / (hi - lo)[1]) * (1 - 2 * margin)
    if span: zoom = W / span
    def pixel(q):
        return (q - centre) * (zoom, -zoom) + (W / 2, H / 2)
    near = lambda c: 1 / (far - c[..., 2])   # is linear on the screen, and larger is nearer

    # Which triangle each pixel sees
    seen, depth = np.full((H, W), -1), np.zeros((H, W))
    xy, inv = pixel(flat)[s.tris], near(cam)[s.tris]
    d1, d2 = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    low = np.clip(np.floor(xy.min(1)).astype(int), 0, (W, H))
    high = np.clip(np.ceil(xy.max(1)).astype(int) + 1, low, (W, H))
    for t in np.flatnonzero(det < -1e-9):     # the others face away
        (x0, y0), (x1, y1) = low[t], high[t]
        x, y = np.arange(x0, x1) + .5 - xy[t, 0, 0], np.arange(y0, y1)[:, None] + .5 - xy[t, 0, 1]
        u = (x * d2[t, 1] - y * d2[t, 0]) / det[t]
        v = (y * d1[t, 0] - x * d1[t, 1]) / det[t]
        z = inv[t, 0] + u * (inv[t, 1] - inv[t, 0]) + v * (inv[t, 2] - inv[t, 0])
        box = np.s_[y0:y1, x0:x1]
        hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (z > depth[box])
        depth[box][hit] = z[hit]
        seen[box][hit] = t

    # Where that is, and which way it faces
    ys, xs = np.nonzero(seen >= 0)
    t = seen[ys, xs]
    q = np.stack((xs, ys), 1) + .5 - xy[t, 0]
    u = (q[:, 0] * d2[t, 1] - q[:, 1] * d2[t, 0]) / det[t]
    v = (q[:, 1] * d1[t, 0] - q[:, 0] * d1[t, 1]) / det[t]
    w = np.stack((1 - u - v, u, v), 1) * inv[t]
    w = (w / w.sum(1, keepdims=True))[..., None]
    normal = unit((corner_normals(s)[t] * w).sum(1)) @ view.T
    place = (cam[s.tris[t]] * w).sum(1)
    faces, height_ = np.zeros((H, W, 3)), np.full((H, W), -np.inf)
    faces[ys, xs], height_[ys, xs] = normal, place[:, 2]

    # Light
    made = np.array([p[-2] in ('fillet', 'chamfer') for p in s.paths])[s.surface]
    base = np.where(made[t, None], accent, color)
    key, fill = unit(np.array((-.42, .60, .85))), unit(np.array((.8, .1, .5)))
    eye = unit(np.array((0, 0, far)) - place)
    lit = .60 * np.maximum(normal @ key, 0) + .22 * np.maximum(normal @ fill, 0)
    sky = .30 + .12 * (normal @ view[:, 2])
    shine = np.maximum((normal * unit(key + eye)).sum(1), 0) ** 40
    open_ = openness(seen >= 0, ys, xs, normal, place, size, zoom)
    rgb = base * (lit * (.35 + .65 * open_) + sky * open_)[:, None] + .16 * (shine * open_)[:, None]
    image = np.zeros((H, W, 4))
    image[ys, xs, :3], image[ys, xs, 3] = np.clip(rgb, 0, 1) ** (1 / 1.25), 1

    # Lines, where they are not behind something
    reach = depth.copy()   # the farthest thing within 2 pixels
    for axis in (0, 1):
        for step in (-2, -1, 1, 2): reach = np.minimum(reach, np.roll(depth, step, axis))
    def line(p, q, color, thick, lift, always=False):
        n = np.maximum(np.ceil(np.linalg.norm(pixel(project(p)[1]) - pixel(project(q)[1]), axis=1) * 1.5), 1).astype(int)
        i = np.repeat(np.arange(len(p)), n + 1)
        f = (np.arange(len(i)) - np.repeat(np.cumsum(n + 1) - n - 1, n + 1)) / n[i]
        c, on = project(p[i] + (q[i] - p[i]) * f[:, None])
        c[:, 2] += lift * size
        on, z = pixel(on), near(c)
        x, y = np.clip(on.astype(int), 0, (W - 1, H - 1)).T
        show = z >= reach[y, x]
        if not always:   # nor where the surface looks smooth, as where two pieces of a fillet meet
            along = (pixel(project(q)[1]) - pixel(project(p)[1]))[i]
            side = 1.4 * SUPER * unit(along[:, ::-1] * (-1, 1))
            (x0, y0), (x1, y1) = (np.clip((on + d).astype(int), 0, (W - 1, H - 1)).T for d in (-side, side))
            with np.errstate(invalid='ignore'):
                level = abs(height_[y0, x0] - height_[y1, x1]) < .03 * size
            show &= ~(level & ((faces[y0, x0] * faces[y1, x1]).sum(1) > np.cos(np.radians(crease / 2))))
        on = on[show]
        r = thick * SUPER / 2
        k = np.arange(-int(r + 1), int(r + 2))
        for dx in k:
            for dy in k:
                at = np.floor(on).astype(int) + (dx, dy)
                ok = (np.linalg.norm(at + .5 - on, axis=1) <= r) & (at >= 0).all(1) & (at < (W, H)).all(1)
                image[at[ok, 1], at[ok, 0]] = (*color, 1)
    start, end, _, left, right, ok = s.half_edges
    n = s.normals
    toward = ((np.array((0, 0, far)) @ view + middle - s.verts[s.tris[:, 0]]) * n).sum(1) > 0
    bend = (n[left] * n[right]).sum(1) < np.cos(np.radians(crease))
    outline = toward[left] != toward[right]
    real = n.any(1) & ~np.array([p[-2:] == ('threads', 'side') for p in s.paths])[s.surface]   # too fine for lines
    pick = ok & (start < end) & (bend & (toward[left] | toward[right]) | outline) & real[left] & real[right]
    line(s.verts[start[pick]], s.verts[end[pick]], LINE, 1.1, .002)
    if edges is not None:
        for path in solid.edges(edges):
            line(*path.segments(), EDGE, 4.5, .012, always=True)

    # Average, with colours weighted by how solid they are
    image[..., :3] *= image[..., 3:]
    image = image.reshape(height, SUPER, width, SUPER, 4).mean((1, 3))
    image[..., :3] /= np.maximum(image[..., 3:], 1e-9)
    return image


def openness(solid, ys, xs, normal, place, size, zoom):
    """How much of the sky each pixel sees past what is near it, which darkens inside corners"""
    H, W = solid.shape
    index = np.full((H, W), -1)
    index[ys, xs] = np.arange(len(ys))
    some = np.flatnonzero((ys % SUPER == 1) & (xs % SUPER == 1))
    n, p = normal[some], place[some]
    turn = np.random.default_rng(0).uniform(0, 2 * np.pi, len(some))
    hidden = np.zeros(len(some))
    reach, count = .09 * size, 24
    for i in range(count):
        a, d = turn + i * 2.39996, reach * ((i + .5) / count) ** .8 * zoom
        x = (xs[some] + np.cos(a) * d).astype(int).clip(0, W - 1)
        y = (ys[some] + np.sin(a) * d).astype(int).clip(0, H - 1)
        j = index[y, x]
        v = place[j] - p
        r = np.linalg.norm(v, axis=1) + 1e-9
        hidden += (j >= 0) * np.maximum((v * n).sum(1) / r - .08, 0) * np.maximum(1 - (r / (1.6 * reach)) ** 2, 0)
    # blur away the noise, but not across edges
    h, w = H // SUPER, W // SUPER
    grid = np.zeros((h, w, 5))
    at = ys[some] // SUPER, xs[some] // SUPER
    grid[at] = np.c_[hidden / count, n, np.ones(len(some))]
    total, weight = np.zeros((h, w)), np.zeros((h, w))
    for dy in range(-4, 5, 2):
        for dx in range(-4, 5, 2):
            g = np.roll(grid, (dy, dx), (0, 1))
            k = np.maximum((g[..., 1:4] * grid[..., 1:4]).sum(-1), 0) ** 16 * g[..., 4]
            total += k * g[..., 0]
            weight += k
    dark = total / np.maximum(weight, 1e-9)
    return np.clip(1 - 2.1 * dark[ys // SUPER, xs // SUPER], .25, 1)


def write_png(file, image):
    data = (np.clip(image, 0, 1) * 255 + .5).astype(np.uint8)
    data[data[..., 3] == 0] = 0
    h, w, _ = data.shape
    # Each row is stored as differences to what is above or before, whichever gives the smallest numbers
    here = data.astype(np.int16)
    a, b, d = np.zeros_like(here), np.zeros_like(here), np.zeros_like(here)
    a[:, 1:], b[1:], d[1:, 1:] = here[:, :-1], here[:-1], here[:-1, :-1]
    pa, pb, pd = abs(b - d), abs(a - d), abs(a + b - 2 * d)
    paeth = np.where((pa <= pb) & (pa <= pd), a, np.where(pb <= pd, b, d))
    kinds = [(1, here - a), (2, here - b), (4, here - paeth)]
    cost = np.stack([np.minimum(k % 256, -k % 256).sum((1, 2)) for _, k in kinds])
    rows = b''.join(bytes([kinds[i][0]]) + (kinds[i][1][y] % 256).astype(np.uint8).tobytes()
        for y, i in enumerate(cost.argmin(0)))
    def chunk(kind, body):
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body))
    with open(file, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(rows, 9)) + chunk(b'IEND', b''))


# the docs

BLOCK = re.compile(r'^```(\w*)\n(.*?)^```$', re.M | re.S)    # the language, and the code
IMAGE = re.compile(r'!\[[^]]*\]\((?:\.\./)?img/([\w/]+)\.png\)')
ROWS = re.compile(r'^(\|.*img/.*)\n(\|.*)$', re.M)     # of a table, the images and the code below them

def run(code, space, name):
    """Runs a block, and keeps the value of its last line as _"""
    tree = ast.parse(code, name)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, name, 'exec'), space)
    if last: space['_'] = eval(compile(ast.Expression(last.value), name, 'eval'), space)

def check(code, space, name, line):
    """Runs a block that shows its output, and compares that"""
    test = doctest.DocTestParser().get_doctest(code, {}, name, name, line)
    test.globs = space
    flags = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS
    if doctest.DocTestRunner(verbose=False, optionflags=flags).run(test, clear_globs=False).failed:
        sys.exit(f'{name}: what it prints is not what the page says')

def picture(name, space):
    tile = TILES.get(os.path.basename(name)) if '/' in name else None
    width, height, items = VIEWS[name] if tile is None else (*TILE, [('_', dict(tile, accent=ACCENT))])
    row = []
    for expression, choices in items:
        choices = {k: eval(v, space) if k == 'edges' else v for k, v in choices.items()}
        row.append(draw(eval(expression, space), width // len(items), height, **choices))
    file = os.path.join(ROOT, 'img', name + '.png')
    write_png(file, np.concatenate(row, axis=1))
    return os.path.getsize(file)

def report(image, space):
    start = time.time()
    print(f'img/{image}.png {picture(image, space) / 1000:.0f} kB, {time.time() - start:.0f} s', flush=True)

def page(file, wanted=()):
    """Runs all blocks of a page, and draws the images that are wanted"""
    text, space, drawn = open(os.path.join(ROOT, file)).read(), {}, set()
    exec('from badcad import *', space)
    blocks = [m for m in BLOCK.finditer(text) if m[1] in ('py', 'pycon')]
    for i, m in enumerate(blocks):
        line = text[:m.start()].count('\n') + 1
        name = f'{file}:{line}'
        if m[1] == 'py':
            run('\n' * line + m[2], space, name)
        else:
            check(m[2], space, name, line)
        # An image belongs to the block before it, or at the top of the page to the first one
        end = blocks[i+1].start() if i + 1 < len(blocks) else len(text)
        for image in IMAGE.findall(text, 0 if i == 0 else m.end(), end):
            drawn.add(image)
            if image in wanted:
                report(image, space)
    print(f'{file}: {len(blocks)} snippets ran')
    return drawn


def tiles(file, wanted=()):
    """Runs a page of tiles, and draws those that are wanted"""
    text, space, drawn = open(os.path.join(ROOT, file)).read(), {}, set()
    for m in sorted([*BLOCK.finditer(text), *ROWS.finditer(text)], key=lambda m: m.start()):
        line = text[:m.start()].count('\n') + 1
        if m.re is BLOCK:
            run('\n' * line + m[2], space, f'{file}:{line}')
            continue
        codes = [c.strip().strip('`').replace('\\|', '|') for c in re.split(r'(?<!\\)\|', m[2])[1:-1]]
        for image, code in zip(IMAGE.findall(m[1]), codes, strict=True):
            run(code, space, f'{file}:{line + 1}')
            drawn.add(image)
            if image in wanted: report(image, space)
    print(f'{file}: {len(drawn)} tiles ran')
    return drawn


def notebook(readme):
    """The same snippets as cells"""
    cells = []
    def cell(kind, source, **metadata):
        more = dict(execution_count=None, outputs=[]) if kind == 'code' else {}
        cells.append(dict(cell_type=kind, metadata=metadata, source=source.strip('\n').splitlines(True), **more))
    text = open(os.path.join(ROOT, readme)).read()
    at = 0
    for m in BLOCK.finditer(text):
        words = IMAGE.sub('', text[at:m.start()])
        words = re.sub(r'\]\((?!http|#)', '](../', words)
        if words.strip(): cell('markdown', re.sub(r'\n{3,}', '\n\n', words))
        at = m.end()
        if m[1] == 'bash':
            cell('code', '%' + m[2].splitlines()[0])
        elif m[1] == 'py':
            cell('code', m[2])
        elif m[1] == 'pycon':
            lines = ''
            for e in doctest.DocTestParser().get_examples(m[2]):
                lines += e.source
                if e.want:
                    cell('code', lines, **({'tags': ['raises-exception']} if e.exc_msg else {}))
                    lines = ''
            if lines: cell('code', lines)
    book = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python')), nbformat=4, nbformat_minor=2)
    with open(os.path.join(ROOT, 'examples', 'readme.ipynb'), 'w') as f:
        json.dump(book, f, indent=1, ensure_ascii=False)
        f.write('\n')


if __name__ == '__main__':
    os.chdir(tempfile.mkdtemp())    # for what the snippets write
    names = sys.argv[1:]
    known = {*VIEWS, *('fillets/' + t for t in TILES)}
    wanted = {k for k in known if not names or os.path.basename(k) in names}
    if len(wanted) < len(set(names) - {'--check'}): sys.exit(f'the images are: {", ".join(sorted(known))}')
    drawn = page('README.md', wanted) | tiles('docs/fillets.md', wanted)
    page('DOCUMENTATION.md')
    if drawn != known: sys.exit(f'images without a view, or views without an image: {drawn ^ known}')
    if not names: notebook('README.md')
