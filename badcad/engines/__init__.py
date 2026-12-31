"""The geometry engines behind Solid and Shape.

    manifold      triangle meshes. Fast, and it never fails. Curves become flats
    opencascade   exact surfaces and curves, and STEP files. Slower. Needs
                  pip install cadquery-ocp-novtk

An engine is a module with one function for each way to make a body, and bodies 
have the methods that manifold3d's Manifold and CrossSection have. All that turns 
curves into flats is in the manifold engine. A body knows its own engine, and the 
setting here only picks the one for new primitives.
"""
import os
from importlib import import_module

ENGINES = ('manifold', 'opencascade')
_name = None

class EngineError(ValueError):
    """One engine can't do what was asked, though another may"""

def engine(name=None):
    """With no argument, return the current engine name. Pass `'manifold'`
    (triangle meshes) or `'opencascade'` (exact surfaces, optional extra)
    to switch engines and return the previous name. `BADCAD_ENGINE` sets
    the initial choice, defaulting to `'manifold'`.

    Switching affects new primitives, not existing bodies. To combine
    solids from different engines, convert the exact one with `meshed()`."""
    global _name
    if name is None: return _name
    if name not in ENGINES: raise ValueError(f'no engine {name!r}. There are: {", ".join(ENGINES)}')
    import_module(f'.{name}', __name__)     # fail here if it isn't installed
    before, _name = _name, name
    return before

def current():
    return import_module(f'.{_name}', __name__)

def of(body):
    """The engine that a body belongs to"""
    return getattr(body, 'engine', None) or import_module('.manifold', __name__)

def flat_path(path):
    """Points along a curve in space"""
    return import_module('.manifold', __name__).path_points(path)

def same(a, b):
    """Raises an error if two bodies are of different engines"""
    if of(a) is not of(b):
        raise EngineError(f'one of these is a {of(a).NAME} body, and the other a {of(b).NAME} body. '
            'solid.meshed() turns an opencascade solid into a manifold one')

engine(os.environ.get('BADCAD_ENGINE') or 'manifold')
