import json
import struct

import numpy as np
import pytest

from badcad import Animation, Material, Scene, cube, cylinder


def unpack(data):
    magic, version, length, size, kind = struct.unpack_from('<4sIII4s', data)
    assert (magic, version, length, kind) == (b'glTF', 2, len(data), b'JSON')
    doc = json.loads(data[20:20+size])
    length, kind = struct.unpack_from('<I4s', data, 20+size)
    binary = data[28+size:]
    assert (kind, length) == (b'BIN\0', len(binary))
    assert size % 4 == length % 4 == 0

    def read(index):
        acc = doc['accessors'][index]
        view = doc['bufferViews'][acc['bufferView']]
        assert view['byteOffset'] % 4 == 0
        dtype = {5126: '<f4', 5125: '<u4'}[acc['componentType']]
        return np.frombuffer(binary, dtype, offset=view['byteOffset'],
                             count=view['byteLength']//4).reshape(acc['count'], -1)
    return doc, read


def test_single(tmp_path, engine):
    solid = cube(10, 20, 30)
    path = tmp_path / 'single.glb'
    scene = Scene(solid)
    assert scene.glb(path) is scene
    doc, read = unpack(path.read_bytes())
    assert doc['nodes'][0]['scale'] == [.001]*3
    assert np.allclose(doc['nodes'][0]['rotation'], [-.5**.5, 0, 0, .5**.5])
    assert not {'animations', 'materials', 'extensions', 'cameras'} & doc.keys()
    primitive = doc['meshes'][0]['primitives'][0]
    attrs = primitive['attributes']
    assert np.allclose(read(attrs['POSITION']).max(axis=0), [10, 20, 30])
    assert len(np.unique(read(attrs['NORMAL']).round(5), axis=0)) == 6
    assert read(primitive['indices']).max() < len(read(attrs['POSITION']))
    assert scene.glb() == path.read_bytes()
    pair, _ = unpack(Scene(solid, solid).glb())
    assert len(pair["nodes"][0]["children"]) == 2
    assert len(pair["meshes"]) == 1


def test_instancing():
    scene = Scene()
    part = cylinder(d=8, h=3)
    group = scene.group('wheel').rotate(z=90).move(x=20)
    for x in range(3):
        group.add(part, name=str(x), color='#808080', extras={'copy': x}).move(x=x)
    scene.add(part, material=Material('#ff0000', opacity=.5, metallic=.9))
    scene.camera((0, 0, 50))
    scene.light('directional', direction=(-1, 2, -3))
    doc, read = unpack(scene.glb())
    assert len(doc['meshes']) == 2
    a, b = [mesh['primitives'][0] for mesh in doc['meshes']]
    assert a['attributes'] == b['attributes']
    assert np.allclose(np.linalg.norm(read(a['attributes']['NORMAL']), axis=1), 1)
    nodes = doc['nodes']
    assert nodes[1]['children'] == [2, 3, 4]
    assert [node['mesh'] for node in nodes[2:5]] == [0]*3
    assert nodes[4]['extras']['copy'] == 2
    assert doc['materials'][1]['alphaMode'] == 'BLEND'
    assert doc['materials'][0]['pbrMetallicRoughness']['baseColorFactor'][0] == pytest.approx(.21586, abs=1e-5)
    assert doc['cameras'][0]['type'] == 'perspective'
    assert doc['extensionsUsed'] == ['KHR_lights_punctual']


def test_independent_tracks():
    scene = Scene()
    wheel = scene.add(cube()).move(x=12)
    run = Animation('spin', 9, loop=True)
    run.at(9)[wheel].rotate(z=1800)
    lift = Animation('lift', 2, control='slider')
    for f in lift.frames(5):
        f[wheel].move(z=40*f.t)
    scene.add(run)
    scene.add(lift)
    doc, read = unpack(scene.glb())
    spin, lift = doc['animations']
    assert spin['extras'] == {'loop': True}
    assert lift['extras'] == {'control': 'slider'}
    assert doc['nodes'][1]['translation'] == [12, 0, 0]
    assert len(spin['channels']) == 1
    assert spin['channels'][0]['target'] == {'node': 1, 'path': 'rotation'}
    quat = read(spin['samplers'][0]['output'])
    angle = 2*np.unwrap(np.arctan2(quat[:, 2], quat[:, 3]))
    assert np.allclose(angle, np.linspace(0, 10*np.pi, len(quat)), atol=1e-5)
    sampler = lift['samplers'][0]
    assert np.allclose(read(sampler['input']).ravel(), np.arange(5)/2)
    assert np.allclose(read(sampler['output']), [[12, 0, i*10] for i in range(5)])


def test_invalid():
    scene = Scene()
    scene.add(cube())
    clip = Animation('move')
    with pytest.raises(ValueError):
        clip.at(-1)
    clip.at(1)[Scene().add(cube())].move(x=4)
    scene.add(clip)
    with pytest.raises(ValueError, match='outside'):
        scene.glb()


def test_look_at_overrides_rest_pose():
    scene = Scene()
    camera = scene.camera((8, 9, 10), (2, 3, 1))
    clip = scene.add(Animation('camera'))
    clip.at(0)[camera].look_at((3, -7, 5), (3, 0, 5))
    clip.at(1)[camera].look_at((3, 0, 25), (3, 0, 5))
    doc, read = unpack(scene.glb())
    assert doc['nodes'][1]['translation'] == [8, 9, 10]
    anim = doc['animations'][0]
    tracks = {ch['target']['path']: read(anim['samplers'][ch['sampler']]['output'])
              for ch in anim['channels']}
    assert np.allclose(tracks['translation'], [[3, -7, 5], [3, 0, 25]])
    assert np.allclose(tracks['rotation'], [[.5**.5, 0, 0, .5**.5], [0, 0, 0, 1]])
    with pytest.raises(ValueError, match='zero view direction'):
        clip.at(1)[camera].look_at((0, 0, 0))
