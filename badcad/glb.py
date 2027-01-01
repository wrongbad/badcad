"""glTF 2.0 binary encoding for scene.py."""
import json
import math
import struct

import numpy as np

from .scene import _Pose


def _rgb(color):
    from matplotlib.colors import to_rgb
    # glTF factors are linear, unlike CSS colors.
    return [c / 12.92 if c <= .04045 else ((c + .055) / 1.055)**2.4
            for c in to_rgb(color)]


def _material(m):
    if not all(0 <= x <= 1 for x in (m.metallic, m.roughness, m.opacity)):
        raise ValueError('material factors must be in [0, 1]')
    result = dict(pbrMetallicRoughness=dict(baseColorFactor=_rgb(m.color) + [m.opacity],
                                           metallicFactor=m.metallic, roughnessFactor=m.roughness),
                  emissiveFactor=_rgb(m.emissive), doubleSided=m.double_sided)
    if m.opacity < 1:
        result['alphaMode'] = 'BLEND'
    return result


def _trs(matrix):
    """Split affine transform into translation, unit quaternion (xyzw) and scale."""
    r = matrix[:3, :3].copy()
    scale = np.linalg.norm(r, axis=0)
    if np.linalg.det(r) < 0:
        scale[0] *= -1
    if not np.all(scale):
        raise ValueError('singular scale in GLB transform')
    r /= scale
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-7):
        raise ValueError('GLB cannot represent shear')
    # Each row is 4*q[i]*q. Use the largest diagonal for stability near half turns.
    x, y, z = np.diag(r)
    a, b, c = r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1]
    d, e, f = r[0,1]+r[1,0], r[0,2]+r[2,0], r[1,2]+r[2,1]
    rows = np.array([[1+x-y-z, d, e, a], [d, 1-x+y-z, f, b],
                     [e, f, 1-x-y+z, c], [a, b, c, 1+x+y+z]])
    q = rows[np.argmax(rows.diagonal())]
    return dict(translation=matrix[:3, 3].tolist(), rotation=(q / np.linalg.norm(q)).tolist(),
                scale=scale.tolist())


def _samples(keys):
    """Split large Euler turns before glTF shortest-arc quaternion interpolation."""
    t0, start = keys[0]
    yield t0, start
    for t1, end in keys[1:]:
        ops = start.ops
        dest = end.ops
        if not ops or not dest:
            identity = [(k, np.ones(3) if k == 'scale' else np.zeros_like(v)) for k, v in ops or dest]
            ops, dest = ops or identity, dest or identity
        if [k for k, _ in ops] == [k for k, _ in dest] and all(k != 'matrix' for k, _ in ops):
            pairs = [(k, a, b) for (k, a), (_, b) in zip(ops, dest)]
            angle = sum(np.abs(b-a).sum() for k, a, b in pairs if k == 'rotate')
            steps = math.ceil(angle / 90)
            for i in range(1, steps):
                pose = _Pose()
                pose.ops = [(k, a + (b-a)*(i/steps)) for k, a, b in pairs]
                yield t0 + (t1-t0)*(i/steps), pose
        yield t1, end
        t0, start = t1, end


class _Writer:
    def __init__(self):
        self.doc = dict(asset=dict(version='2.0', generator='badcad'), scene=0)
        self.data = bytearray()
        self.nodes = {}
        self.geometry = {}
        self.materials = {}
        self.meshes = {}
        self.times = {}

    def append(self, table, item):
        entries = self.doc.setdefault(table, [])
        entries.append(item)
        return len(entries)-1

    def accessor(self, values, indices=False, bounds=False, target=None):
        array = np.asarray(values, dtype='<u4' if indices else '<f4')
        if not np.isfinite(array).all():
            raise ValueError('non-finite GLB data')
        view = dict(buffer=0, byteOffset=len(self.data), byteLength=array.nbytes)
        if target:
            view['target'] = target
        self.data.extend(array.tobytes())
        kind = 'SCALAR' if array.ndim == 1 else 'VEC' + str(array.shape[1])
        acc = dict(bufferView=self.append('bufferViews', view), count=len(array),
                   componentType=5125 if indices else 5126, type=kind)
        if bounds:
            acc.update(min=np.atleast_1d(array.min(axis=0)).tolist(),
                       max=np.atleast_1d(array.max(axis=0)).tolist())
        return self.append('accessors', acc)

    def mesh(self, solid, material):
        key = id(solid), material
        if key in self.meshes:
            return self.meshes[key]
        if id(solid) not in self.geometry:
            mesh = solid.meshed().manifold.calculate_normals(0, 40).to_mesh()
            if not len(mesh.tri_verts):
                raise ValueError('cannot export an empty solid')
            v = mesh.vert_properties
            attrs = dict(POSITION=self.accessor(v[:, :3], bounds=True, target=34962),
                         NORMAL=self.accessor(v[:, 3:6], target=34962))
            self.geometry[id(solid)] = dict(attributes=attrs,
                indices=self.accessor(mesh.tri_verts.ravel(), indices=True, target=34963))
        primitive = self.geometry[id(solid)].copy()
        if material is not None:
            if material not in self.materials:
                self.materials[material] = self.append('materials', _material(material))
            primitive['material'] = self.materials[material]
        self.meshes[key] = self.append('meshes', dict(primitives=[primitive]))
        return self.meshes[key]

    def node(self, node):
        obj = _trs(node._matrix()) if node.ops else {}
        index = self.nodes[node] = self.append('nodes', obj)
        if node.name is not None:
            obj['name'] = node.name
        if node.extras is not None:
            obj['extras'] = node.extras
        if node.solid is not None:
            obj['mesh'] = self.mesh(node.solid, node.material)
        if node.camera is not None:
            perspective = dict(yfov=math.radians(node.camera), znear=.0001)
            obj['camera'] = self.append('cameras', dict(type='perspective', perspective=perspective))
        if node.light:
            kind, intensity, color = node.light
            ext = 'KHR_lights_punctual'
            self.doc['extensionsUsed'] = [ext]
            lights = self.doc.setdefault('extensions', {ext: {'lights': []}})[ext]['lights']
            obj['extensions'] = {ext: dict(light=len(lights))}
            lights.append(dict(type=kind, intensity=intensity, color=_rgb(color)))
        if node.children:
            obj['children'] = [self.node(child) for child in node.children]
        return index

    def animation(self, clip):
        channels, samplers, tracks = [], [], {}
        for time, frame in sorted(clip._frames.items()):
            for node, pose in frame.poses.items():
                if node not in self.nodes:
                    raise ValueError('animation targets a node outside this scene')
                tracks.setdefault(node, []).append((time, pose))
        for node, keys in tracks.items():
            if keys[0][0] > 0:
                keys.insert(0, (0., _Pose()))
            if keys[-1][0] < clip.duration:
                keys.append((clip.duration, keys[-1][1]))
            times, poses = zip(*_samples(keys))
            if times not in self.times:
                if not np.all(np.diff(np.asarray(times, dtype='<f4')) > 0):
                    raise ValueError('key times too close for glTF float32')
                self.times[times] = self.accessor(times, bounds=True)
            rest = node._matrix()
            base = _trs(rest)
            samples = [_trs(pose._matrix() if pose.absolute else rest @ pose._matrix())
                       for pose in poses]
            for path in base:
                values = np.array([s[path] for s in samples])
                if path == 'rotation':
                    for i in range(1, len(values)):
                        if values[i-1] @ values[i] < 0:
                            values[i] *= -1
                if np.allclose(values, base[path], rtol=0, atol=1e-12):
                    continue
                target = dict(node=self.nodes[node], path=path)
                channels.append(dict(sampler=len(samplers), target=target))
                samplers.append(dict(input=self.times[times], output=self.accessor(values)))
        if not channels:
            raise ValueError(f'animation {clip.name!r} has no motion')
        obj = dict(name=clip.name, channels=channels, samplers=samplers)
        if clip.extras:
            obj['extras'] = clip.extras
        self.append('animations', obj)


def _chunk(kind, data, pad):
    data += pad * (-len(data) % 4)
    return struct.pack('<I4s', len(data), kind) + data


def encode(scene):
    writer = _Writer()
    # One parent converts mm/Z-up to meters/Y-up, including all motion tracks.
    root = scene._root
    if not root.children:
        raise ValueError('empty scene')
    index = writer.node(root)
    writer.doc['nodes'][index].update(scale=[.001]*3, rotation=[-math.sqrt(.5), 0, 0, math.sqrt(.5)])
    writer.append('scenes', dict(nodes=[index]))
    for clip in scene._clips:
        writer.animation(clip)
    binary = b''
    if writer.data:
        writer.append('buffers', dict(byteLength=len(writer.data)))
        binary = _chunk(b'BIN\0', writer.data, b'\0')
    doc = json.dumps(writer.doc, separators=(',', ':'), allow_nan=False).encode()
    header = _chunk(b'JSON', doc, b' ')
    return struct.pack('<4sII', b'glTF', 2, 12+len(header)+len(binary)) + header + binary
