"""Run with pytest, or as `python tests/test_basics.py`"""
import os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from badcad import *

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

def python(code):
    return subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

def test_measures():
    box = cube(4, 3, 2)
    assert np.isclose(box.volume(), 24) and np.isclose(box.surface_area(), 52)
    assert box.get_volume() == box.volume() and box.get_surface_area() == box.surface_area()
    assert box.genus() == 0 and (box - cube(1, 1, 9, center=True).move(2, 1.5)).genus() == 1
    assert box.precision() > 0

def test_split():
    box, ball = cube(4, 4, 4, center=True), sphere(r=2.5, fn=32)
    inside, outside = box.split(ball)
    assert np.isclose(inside.volume(), (box & ball).volume())
    assert np.isclose(outside.volume(), (box - ball).volume())
    assert 'sphere.side' in outside.faces.names and 'cube.top' in inside.faces.names

def test_hull_points():
    corners = np.array(np.meshgrid([0, 1], [0, 2], [0, 3])).reshape(3, -1).T
    solid = hull_points(corners)
    assert isinstance(solid, Solid) and np.isclose(solid.volume(), 6) and solid.faces.names == ['hull.side']

def test_repr():
    assert repr(cube(40, 30, 20)) == 'Solid(x 0..40, y 0..30, z 0..20, volume 24000)'
    assert repr(square(3, 1, center=True)) == 'Shape(x -1.5..1.5, y -0.5..0.5, area 3)'
    assert repr(cube() - cube()) == 'Solid(empty)' and repr(square() - square()) == 'Shape(empty)'

def test_scripts_do_not_load_jupyter():
    seen = python('import sys; from badcad import *; cube().stl(); print([m for m in ("pythreejs", "ipywidgets", "IPython") if m in sys.modules])')
    assert seen == '[]', seen

def test_preview():
    """With pythreejs a widget, and without it a hint"""
    hide = 'import sys; sys.modules["pythreejs"] = None; '
    show = 'from badcad import *; print(*(sorted(x._repr_mimebundle_()) for x in (cube(), square())))'
    assert python(hide + show) == "['text/plain'] ['text/plain']"
    text = python(hide + 'from badcad import *; print(cube()._repr_mimebundle_()["text/plain"])')
    assert 'volume 1)' in text and 'pip install pythreejs' in text
    try: import pythreejs
    except ImportError: return
    assert python(show).count('application/vnd.jupyter.widget-view+json') == 2


if __name__ == '__main__':
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            try:
                test()
                print('ok    ', name)
            except Exception as e:
                failed += 1
                print('FAILED', name, type(e).__name__, e)
    print(f'{failed} failed')
    sys.exit(failed > 0)
