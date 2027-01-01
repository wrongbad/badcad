"""Composable scene objects. Only the exporter needs to know about glTF."""
from dataclasses import dataclass

import numpy as np

from . import names
from .badcad import Solid


@dataclass(frozen=True)
class Material:
    """PBR surface. Colors are sRGB hex strings, other factors range from 0 to 1."""
    color: str = '#ffffff'
    metallic: float = 0
    roughness: float = .5
    emissive: str = '#000000'
    opacity: float = 1
    double_sided: bool = False


class _Pose:
    def __init__(self):
        self.ops = []
        self.absolute = False

    def look_at(self, position, target=(0, 0, 0)):
        """Replace the pose with a view from position toward target, with Z up.
        Both points are in the parent's coordinates (world mm for scene cameras).
        On a keyframe this overrides the rest pose: f[cam].look_at(eye, focus).
        """
        view = _aim(_Pose(), np.subtract(target, position)).move(*position)
        self.ops = view.ops
        self.absolute = True
        return self

    def move(self, x=0, y=0, z=0):
        """Translate in mm. Builder transforms mutate and return this object."""
        self.ops.append(('move', np.array([x, y, z], float)))
        return self

    def rotate(self, x=0, y=0, z=0, origin=None):
        """Rotate about x, then y, then z in degrees, optionally around a point."""
        if origin is not None:
            self.move(*-np.asarray(origin, float))
        self.ops.append(('rotate', np.array([x, y, z], float)))
        return self if origin is None else self.move(*origin)

    def scale(self, x=1, y=1, z=1):
        """Scale along the three axes."""
        self.ops.append(('scale', np.array([x, y, z], float)))
        return self

    def transform(self, matrix):
        """Apply a 3x4 affine matrix. glTF cannot represent shear."""
        value = np.array(matrix, float)
        if value.shape != (3, 4):
            raise ValueError('expected a 3x4 matrix')
        self.ops.append(('matrix', value))
        return self

    def _matrix(self):
        result = np.eye(4)
        for kind, value in self.ops:
            if kind == 'move':
                result[:3, 3] += value
            elif kind == 'rotate':
                result[:3] = names.rotation(*value)[:3].T @ result[:3]
            elif kind == 'scale':
                result[:3] *= value[:, None]
            else:
                result[:3] = value @ result
        return result


class _Frame:
    def __init__(self, time, duration):
        self.time, self.t = time, time / duration
        self.poses = {}

    def __getitem__(self, node):
        if not isinstance(node, Node):
            raise TypeError('expected a node returned by add() or group()')
        return self.poses.setdefault(node, _Pose())


class Animation:
    """Named clip in seconds. loop and control are viewer hints in animation.extras.
    Each frame[node] is a fresh local transform relative to the node's rest pose.
    For a camera, frame[cam].look_at(position, target) sets an absolute view instead.
    Add the finished clip with scene.add(clip).
    """
    def __init__(self, name, duration=1, loop=False, control=None, extras=None):
        self.name, self.duration = name, float(duration)
        if not 0 < self.duration < np.inf:
            raise ValueError('duration must be positive and finite')
        self.extras = dict(extras or {})
        if loop:
            self.extras['loop'] = True
        if control is not None:
            self.extras['control'] = control
        self._frames = {}

    def at(self, seconds):
        """Get or create a keyframe. Use clip.at(0)[lid].rotate(x=10)."""
        time = float(seconds)
        if not 0 <= time <= self.duration:
            raise ValueError('keyframe outside clip duration')
        return self._frames.setdefault(time, _Frame(time, self.duration))

    def frames(self, n):
        """Yield n poses including both ends. f.time is seconds, f.t runs from 0 to 1."""
        if n < 2:
            raise ValueError('expected at least two frames')
        for time in np.linspace(0, self.duration, n):
            yield self.at(time)


class Node(_Pose):
    """A mesh or group in its parent's coordinates. Chain move, rotate, scale or transform."""
    look_at = _Pose.look_at
    move = _Pose.move
    rotate = _Pose.rotate
    scale = _Pose.scale
    transform = _Pose.transform

    def __init__(self, name=None, extras=None):
        super().__init__()
        self.name, self.extras = name, extras
        self.children = []
        self.solid = self.material = self.camera = self.light = None

    def group(self, name=None, extras=None):
        """Add and return an empty child, useful for a pivot."""
        child = Node(name, extras)
        self.children.append(child)
        return child

    def add(self, solid, name=None, color=None, material=None, extras=None):
        """Add a solid and return its node. Reuse the same solid to share geometry."""
        if not isinstance(solid, Solid):
            raise TypeError('expected a Solid')
        if color is not None and material is not None:
            raise ValueError('choose color or material')
        if material is not None and not isinstance(material, Material):
            raise TypeError('expected a Material')
        child = self.group(name, extras)
        child.solid = solid
        child.material = Material(color) if color is not None else material
        return child


class Scene:
    """Build a binary glTF scene in mm and degrees, with z up.
    Scene(a, b) adds two solids. Use add() for names, materials and animation.

    ```py
    scene = Scene()
    wheel = scene.add(cylinder(d=40, h=6), name='wheel', color='#3288aa')
    spin = Animation('spin', duration=2, loop=True)
    for f in spin.frames(25):
        f[wheel].rotate(z=360*f.t)
    scene.add(spin)
    data = scene.glb()
    ```
    """
    def __init__(self, *solids):
        self._root = Node()
        self._clips = []
        for solid in solids:
            self.add(solid)

    def add(self, solid, name=None, color=None, material=None, extras=None):
        """Add a solid and return its node, or attach a named Animation."""
        if isinstance(solid, Animation):
            if any(x is not None for x in (name, color, material, extras)):
                raise ValueError('set clip options on Animation itself')
            self._clips.append(solid)
            return solid
        return self._root.add(solid, name, color, material, extras)

    def group(self, name=None, extras=None):
        """Add a top-level group and return its node."""
        return self._root.group(name, extras)

    def camera(self, position, target=(0, 0, 0), fov=35, name=None):
        """Add a perspective camera. fov is the vertical angle in degrees."""
        if not 0 < fov < 180:
            raise ValueError('expected 0 < fov < 180')
        node = self.group(name)
        node.camera = fov
        return node.look_at(position, target)

    def light(self, kind, position=(0, 0, 0), direction=(0, 0, -1),
              intensity=1, color='#ffffff', name=None):
        """Add a directional (lux) or point (candela) light via KHR_lights_punctual."""
        if kind not in ('directional', 'point') or intensity < 0:
            raise ValueError('expected directional or point light and nonnegative intensity')
        node = self.group(name)
        node.light = kind, intensity, color
        if kind == 'directional':
            _aim(node, direction)
        return node.move(*position)

    def glb(self, filename=None):
        """Write a GLB and return the scene. Omit filename to get bytes."""
        from .glb import encode
        data = encode(self)
        if filename is None:
            return data
        with open(filename, 'wb') as out:
            out.write(data)
        return self


def _aim(node, direction):
    # glTF cameras and directional lights look along local -Z.
    z = -np.asarray(direction, float)
    if not np.linalg.norm(z):
        raise ValueError('zero view direction')
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z) if abs(z[2]) < .999999 else np.array([1., 0, 0])
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return node.transform(np.column_stack((np.cross(y, z), y, z, np.zeros(3))))
