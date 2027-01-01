"""Print the installed badcad API as Markdown. Examples assume `from badcad import *`."""
import argparse
import inspect
import re
from operator import attrgetter

import badcad
from . import gcode  # expose badcad.gcode for lookup


# Only the reading order lives here. Keep methods with their class, in source order.
SECTIONS = {
    '3D primitives': 'cube cylinder conic sphere threads',
    '2D primitives': 'square circle ellipse polygon polygons text dxf',
    'Curves': 'arc bezier spline helix',
    'Combining parts': 'union difference intersection hull hull_points hull2d hull2d_points',
    'Sections and paths': 'cross_section loft sweep',
    'Solids from data': 'mesh level_set',
    'Solid': 'Solid',
    'Shape': 'Shape',
    'Face and edge queries': 'names.Faces names.Edges names.EdgePath',
    'Files and previews': 'load_stl save_3mf load_step load_step_parts save_step display',
    'GLB scenes': 'Scene Node Material Animation',
    'Engines and resolution': ('engine get_circular_segments set_circular_segments '
                               'set_min_circular_angle set_min_circular_edge_length'),
    'Errors': 'EngineError NameConflict NameNotFound FilletError',
    'Outline tools': 'Arc Curve path.Helix PolyPath path.radpoly',
    'Conversion': ('svg2polygons svg2outlines svg.shape2svg text2svg text2outlines dxf2polygons '
                   'dxf2outlines triangle_normals polygon_nearest_alignment'),
    'Extras': 'gcode.Engraver',
}


def members(cls):
    for name, obj in vars(cls).items():
        if not name.startswith('_') and (inspect.isfunction(obj) or isinstance(obj, property)):
            yield name, obj


def entries():
    for section, group in SECTIONS.items():
        for name in group.split():
            obj = attrgetter(name)(badcad)
            yield section, name, obj
            if inspect.isclass(obj):
                for method, member in members(obj):
                    yield section, f'{name}.{method}', member


def signature(obj):
    if isinstance(obj, property) or (inspect.isclass(obj) and issubclass(obj, Exception)):
        return ''
    sig = inspect.signature(obj)
    params = [p for p in sig.parameters.values() if not p.name.startswith('_') and p.name != 'self']
    # NumPy scalar types used as defaults otherwise render as <class 'numpy.float64'>.
    return re.sub(r"<class 'numpy\.(\w+)'>", r'np.\1', str(sig.replace(parameters=params)))


def reference(topics=(), short=False):
    api = list(entries())
    if topics:
        selected = []
        for topic in topics:
            matches = [entry for entry in api if entry[1] == topic or entry[1].startswith(topic + '.')]
            if not matches:
                raise ValueError(f'unknown topic {topic!r}; use --short to list names')
            selected.extend(matches)
        api = selected

    lines = []
    if not topics and not short:
        lines.extend(['# badcad API', '', 'Examples assume `from badcad import *`.', ''])
    previous = None
    for section, name, obj in api:
        if not topics and section != previous:
            if short and lines:
                lines.append('')
            lines.extend([f'## {section}', ''])
            previous = section
        title = name + signature(obj)
        if short:
            lines.append(title)
        else:
            lines.extend([f'### `{title}`', '', inspect.getdoc(obj), ''])
    return '\n'.join(lines).rstrip()


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m badcad.docs', description=__doc__)
    parser.add_argument('--short', action='store_true', help='show only signatures')
    parser.add_argument('topics', nargs='*', help='e.g. Solid, Solid.fillet, cylinder')
    args = parser.parse_args(argv)
    try:
        print(reference(args.topics, args.short))
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
