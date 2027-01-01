"""Outlines of text, from the fonts that matplotlib finds"""
import numpy as np

# Fonts of the same widths, for systems without Helvetica
STAND_INS = {'helvetica': ('Arial', 'Liberation Sans')}

def find_font(name):
    """The font of this family. Its name can end in a weight and style, like 'DejaVu Sans Bold Oblique'"""
    from matplotlib.font_manager import FontProperties, findfont, weight_dict
    weights = {k.replace(' ', ''): v for k, v in weight_dict.items()}
    family, look = name.split(), {}
    while True:
        for f in (' '.join(family), *STAND_INS.get(' '.join(family).lower(), ())):
            prop = FontProperties(family=f, **look)
            try: findfont(prop, fallback_to_default=False)
            except ValueError: continue
            return prop
        word = family.pop().lower() if len(family) > 1 else ''
        if word in ('italic', 'oblique'): look['style'] = word
        elif word in weights: look['weight'] = weights[word]
        else: return FontProperties(family=name)    # matplotlib warns, and takes its own DejaVu Sans

def text_path(text, size=10, font='Helvetica'):
    """[(command, points), ...] with the commands M, L, Q, C and Z of SVG, and y pointing up.
    The ink starts at x = size/5, and its top is at y = -size/5."""
    from matplotlib.path import Path
    from matplotlib.textpath import text_to_path
    verts, codes = text_to_path.get_text_path(find_font(font), text)
    if not len(verts): return []
    path = Path(np.array(verts) * (size / text_to_path.FONT_SCALE), codes)
    box = path.get_extents()
    move = size * 0.2 - box.x0, -size * 0.2 - box.y1
    names = {Path.MOVETO: 'M', Path.LINETO: 'L', Path.CURVE3: 'Q', Path.CURVE4: 'C', Path.CLOSEPOLY: 'Z'}
    return [(names[code], [] if code == Path.CLOSEPOLY else (points.reshape(-1, 2) + move).tolist())
        for points, code in path.iter_segments(simplify=False)]

def text2outlines(text, size=10, font='Helvetica', fn=8):
    """Glyph outlines for polygons(), with y pointing up. `fn` subdivides Béziers."""
    from .path import PolyPath
    p = PolyPath(fn=fn)
    for command, points in text_path(text, size, font):
        if command == 'M': p.move(tuple(points[0]))
        elif command == 'L': p.line(tuple(points[0]))
        elif command == 'Z': p.close()
        else: p.bez([tuple(q) for q in points])
    return p.polys

def text2svg(text, size=10, font="Helvetica"):
    """Render glyph outlines to SVG bytes. Use `text()` for a ready-to-extrude shape."""
    path = text_path(text, size, font)
    points = [q for _, ps in path for q in ps] or [(0, 0)]
    w, h = max(x for x, _ in points) + size * 0.2, size * 0.2 - min(y for _, y in points)
    d = ' '.join(c + ' '.join(f'{x:.6g},{-y:.6g}' for x, y in ps) for c, ps in path)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.6g}" height="{h:.6g}" '
        f'viewBox="0 0 {w:.6g} {h:.6g}"><path fill-rule="evenodd" d="{d}"/></svg>').encode()
