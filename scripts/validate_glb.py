"""Validate the exported asset rather than inferring GLB contents from Blender."""

import json
import struct
import sys
from pathlib import Path

from expressions import EXPRESSIONS


source, report = map(Path, sys.argv[1:])
with source.open('rb') as glb:
    magic, version, _ = struct.unpack('<4sII', glb.read(12))
    chunk_size, chunk_kind = struct.unpack('<I4s', glb.read(8))
    assert (magic, version, chunk_kind) == (b'glTF', 2, b'JSON')
    scene = json.loads(glb.read(chunk_size))

assert scene['skins'] and scene['skins'][0]['joints'], 'Missing armature in GLB'
meshes, accessors = scene['meshes'], scene['accessors']
meshes_by_object = {node['name']: meshes[node['mesh']] for node in scene['nodes'] if 'mesh' in node}
channels = set()
info = {}
for name, mesh in meshes_by_object.items():
    assert not any(mesh.get('weights', [])), f'{name} has active default morphs'
    names = mesh.get('extras', {}).get('targetNames', [])
    channels.update(names)
    triangles = 0
    for prim in mesh['primitives']:
        assert prim.get('mode', 4) == 4 and 'indices' in prim, name
        assert len(names) == len(prim.get('targets', [])), name
        triangles += accessors[prim['indices']]['count'] // 3
    info[name] = {'triangles': triangles, 'primitives': len(mesh['primitives']), 'targets': names}

faceunits = {n for n in channels if n.startswith('fu_')}
visemes = {n for n in channels if n.startswith('viseme_')}
assert len(faceunits) == 52 and len(visemes) == 15, (len(faceunits), len(visemes), sorted(channels))
assert channels == faceunits | visemes, sorted(channels - faceunits - visemes)
expected = {name for _, pose, _ in EXPRESSIONS.values() for name in pose}
assert expected <= channels, sorted(expected - channels)
triangles = sum(mesh['triangles'] for mesh in info.values())
assert triangles <= 40_000, triangles
body = meshes_by_object['Professor_Body']
keys = body['extras']['targetNames']
skin_prim = body['primitives'][0]
positions = skin_prim['attributes']['POSITION']
bounds = [accessors[positions][field] for field in ('min', 'max')]
assert bounds[1][0] - bounds[0][0] > 0.18, bounds
jaw = accessors[skin_prim['targets'][keys.index('fu_jawOpen')]['POSITION']]
assert jaw['min'][1] < -0.020, jaw
assert 'COLOR_0' in skin_prim['attributes'], 'Warm skin vertex tint missing from GLB'
eye_prims = meshes_by_object['Professor_Eyes']['primitives']
assert any('COLOR_0' in prim['attributes'] for prim in eye_prims), 'Iris tint missing from GLB'
skin_material = scene['materials'][skin_prim['material']]
if source.stem.endswith('_clay_hybrid'):
    assert 'normalTexture' in skin_material, 'Clay UV normal map missing from GLB'
    assert 'metallicRoughnessTexture' in skin_material['pbrMetallicRoughness'], 'Clay roughness missing from GLB'
mustache = info['Moustache']['targets']
assert {'fu_mouthSmileLeft', 'fu_mouthSmileRight', 'fu_mouthUpperUpLeft', 'viseme_PP'} <= set(mustache)
brows = info['Eyebrows']['targets']
assert {'fu_browDownLeft', 'fu_browOuterUpLeft'} <= set(brows), brows
report.write_text(json.dumps({'triangle_count': triangles, 'faceunits': len(faceunits), 'visemes': len(visemes),
                              'head_position_bounds': bounds, 'jaw_delta_bounds': [jaw['min'], jaw['max']],
                              'skin_joints': len(scene['skins'][0]['joints']),
                              'render_primitives': sum(mesh['primitives'] for mesh in info.values()),
                              'skin_material': skin_material, 'meshes': info}, indent=2) + '\n')
print(f'GLB verified: {triangles:,} tris, {len(faceunits)} faceunits, {len(visemes)} visemes, skinned')
