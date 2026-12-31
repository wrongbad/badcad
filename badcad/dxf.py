import numpy as np
from .path import Arc, Curve

CURVES = Arc, Curve


def _pairs(data):
    lines = data.splitlines()
    return [(lines[i].strip(), lines[i + 1].strip()) for i in range(0, len(lines) - 1, 2)]


def _entities(data):
    # yield (type, [(code, value), ...]) for each entity in the ENTITIES section
    ents, cur, in_ent = [], None, False
    for code, val in _pairs(data):
        if code == '2' and val == 'ENTITIES':
            in_ent = True
            continue
        if not in_ent:
            continue
        if code == '0':
            if cur:
                ents.append(cur)
            if val == 'ENDSEC':
                break
            cur = (val, [])
            continue
        if cur:
            cur[1].append((code, val))
    return ents if in_ent else None


def _arc(cx, cy, r, a0, a1, fn):
    # counter-clockwise arc from a0 to a1 (radians)
    while a1 <= a0:
        a1 += 2 * np.pi
    n = max(2, int(np.ceil((a1 - a0) / (2 * np.pi) * fn)) + 1)
    p, q = ((cx + r * np.cos(a), cy + r * np.sin(a)) for a in (a0, a1))
    return Arc(p, p if a1 - a0 >= 2 * np.pi else q, (cx, cy), a1 - a0, n)


def _bulge(p1, p2, b, fn):
    # polyline segment from p1 to p2; bulge = tan(included angle / 4), > 0 is ccw
    if abs(b) < 1e-12:
        return p2
    c = p2 - p1
    d = np.linalg.norm(c)
    left = np.array([-c[1], c[0]]) / d
    centre = (p1 + p2) / 2 + left * d * (1 - b * b) / (4 * b)
    sweep = 4 * np.arctan(b)
    n = max(2, int(np.ceil(abs(sweep) / (2 * np.pi) * fn)) + 1)
    return Arc(p1, p2, centre, sweep, n)


def _spline(codes, spline_tol):
    # SPLINE entity: control points (10/20), knots (40), weights (41), degree (71)
    get = dict((k, v) for k, v in codes if k in ('70', '71'))
    p = int(get.get('71', 3))
    knots = np.array([float(v) for k, v in codes if k == '40'])
    xs = [float(v) for k, v in codes if k == '10']
    ys = [float(v) for k, v in codes if k == '20']
    ws = [float(v) for k, v in codes if k == '41']
    if not xs:
        raise ValueError('dxf: SPLINE without control points (fit-point splines are not supported)')
    if len(knots) != len(xs) + p + 1:
        raise ValueError(f'dxf: SPLINE has {len(knots)} knots for {len(xs)} control points of degree {p}')
    out = [Curve(np.column_stack([xs, ys]), knots, p, ws or None, tol=spline_tol)]
    if int(get.get('70', 0)) & 1 and np.hypot(*(out[0].p - out[0].q)) > 1e-9:
        out.append(out[0].p)
    return out


def _start(item): return item.p if isinstance(item, CURVES) else item
def _end(item): return item.q if isinstance(item, CURVES) else item
def _back(seg): return [s.reversed() if isinstance(s, CURVES) else s for s in reversed(seg)]


def _chain(segs, tol):
    # join open segments end to end into closed loops
    segs = [s for s in segs if len(s) >= 2 or len(s) and isinstance(s[0], CURVES)]
    loops = []
    while segs:
        loop = list(segs.pop(0))
        grew = True
        while grew and np.linalg.norm(_start(loop[0]) - _end(loop[-1])) > tol:
            grew = False
            here = _end(loop[-1])
            for i, s in enumerate(segs):
                if np.linalg.norm(_start(s[0]) - here) < tol:
                    pass
                elif np.linalg.norm(_end(s[-1]) - here) < tol:
                    s = _back(s)
                else:
                    continue
                # it begins right where the last one ended
                loop += [s[0].starting(here), *s[1:]] if isinstance(s[0], CURVES) else s[1:]
                segs.pop(i)
                grew = True
                break
        first, last = _start(loop[0]), _end(loop[-1])
        if np.linalg.norm(first - last) >= tol:
            x, y = last
            raise ValueError(f'dxf: open outline, no segment continues at ({x:g}, {y:g})')
        if not isinstance(loop[-1], CURVES):
            loop.pop()
        elif len(loop) > 1:     # and the last one ends right where the first began
            loop[-1] = loop[-1].reversed().starting(first).reversed()
        loops.append(loop)
    return loops


def dxf2polygons(data, fn=64, tol=1e-3, on_unknown=None, spline_tol=0.005):
    """Read LINE, ARC, CIRCLE, LWPOLYLINE and SPLINE entities from DXF text.
    Returns a list of closed polygons (numpy arrays). `fn` is the number
    of segments for a full circle; `tol` is the gap that still joins.
    A SPLINE (control points, with or without weights) stays within
    `spline_tol` of the true curve.

    Any other entity type raises ValueError, unless you give
    `on_unknown(kind, codes)`. It gets the entity type and its list of
    (group code, value) pairs, and returns a list of point paths to add
    (Nx2 arrays; repeat the first point to close a path), or None to
    skip the entity. An outline that does not close raises ValueError."""
    from .engines.manifold import flats
    return [np.array(flats(o)) for o in dxf2outlines(data, fn, tol, on_unknown, spline_tol)]


def dxf2outlines(data, fn=64, tol=1e-3, on_unknown=None, spline_tol=0.005):
    """As dxf2polygons, but curves stay curves, for polygons()"""
    segs, loops, unknown = [], [], {}
    ents = _entities(data)
    if ents is None:
        raise ValueError('dxf: no ENTITIES section')
    for kind, codes in ents:
        get = {}
        for k, v in codes:
            get.setdefault(k, v)

        def f(k):
            if k not in get:
                raise ValueError(f'dxf: {kind} has no group code {k}')
            return float(get[k])

        if float(get.get('230', 1)) < 0 and kind in ('ARC', 'CIRCLE', 'LWPOLYLINE'):
            # the entity is in a mirrored coordinate system
            raise ValueError(f'dxf: {kind} with extrusion direction -z is not supported')

        if kind == 'LINE':
            segs.append([np.array([f('10'), f('20')]), np.array([f('11'), f('21')])])
        elif kind == 'ARC':
            segs.append([_arc(f('10'), f('20'), f('40'), np.radians(f('50')), np.radians(f('51')), fn)])
        elif kind == 'CIRCLE':
            loops.append([_arc(f('10'), f('20'), f('40'), 0, 2 * np.pi, fn)])
        elif kind == 'LWPOLYLINE':
            closed = int(get.get('70', 0)) & 1
            verts, bulges = [], []
            for k, v in codes:
                if k == '10':
                    verts.append([float(v), 0.0])
                    bulges.append(0.0)
                elif k == '20':
                    verts[-1][1] = float(v)
                elif k == '42':
                    bulges[-1] = float(v)
            verts = np.array(verts)
            n = len(verts)
            pts = [verts[0]]
            for i in range(n if closed else n - 1):
                pts.append(_bulge(verts[i], verts[(i + 1) % n], bulges[i], fn))
            if closed:
                loops.append(pts if isinstance(pts[-1], CURVES) else pts[:-1])
            else:
                segs.append(pts)
        elif kind == 'SPLINE':
            segs.append(_spline(codes, spline_tol))
        elif on_unknown is not None:
            for path in on_unknown(kind, codes) or []:
                segs.append(list(np.asarray(path, dtype=float)))
        else:
            unknown[kind] = unknown.get(kind, 0) + 1
    if unknown:
        found = ', '.join(f'{k} ({n})' for k, n in sorted(unknown.items()))
        raise ValueError(f'dxf: unsupported entity types: {found}. '
                         'Supported: LINE, ARC, CIRCLE, LWPOLYLINE, SPLINE. '
                         'Pass on_unknown to handle or skip them.')
    return loops + _chain(segs, tol)
