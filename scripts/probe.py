"""Measure the exact public source asset and render a CI-only reference."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from studio import camera, lighting, portrait_scene, render


def xyz(v):
    return [round(x, 6) for x in v]


def bounds(points):
    return [xyz(tuple(fn(p[i] for p in points) for i in range(3))) for fn in (min, max)]


out = Path(sys.argv[sys.argv.index('--') + 1])
out.mkdir(parents=True, exist_ok=True)
rig = bpy.data.objects['Professor_Rig']
report = {'rig_matrix': [list(row) for row in rig.matrix_world],
          'bones': {b.name: [xyz(rig.matrix_world @ p) for p in (b.head_local, b.tail_local)]
                    for b in rig.data.bones}, 'mesh': {}}
for obj in bpy.context.scene.objects:
    if obj.type != 'MESH' or not obj.name.startswith('Professor'):
        obj.hide_render = True
        continue
    source = obj.data
    pos = [obj.matrix_world @ v.co for v in source.vertices]
    source.calc_loop_triangles()
    slot_bounds = {}
    for i, slot in enumerate(obj.material_slots):
        ids = {v for face in source.polygons if face.material_index == i for v in face.vertices}
        if ids:
            slot_bounds[slot.name] = [len(ids), bounds([pos[v] for v in ids])]
    report['mesh'][obj.name] = {
        'parent': obj.parent.name if obj.parent else None,
        'matrix': [list(row) for row in obj.matrix_world],
        'bounds': bounds(pos),
        'tris': len(source.loop_triangles),
        'modifiers': [m.type for m in obj.modifiers],
        'materials': slot_bounds,
        'keys': {k.name: round(max(((a.co - b.co).length for a, b in zip(
            k.data, source.shape_keys.reference_key.data)), default=0), 5)
            for k in source.shape_keys.key_blocks} if source.shape_keys else {},
    }
    if obj.name in ('Professor_Body', 'Professor_Eyes', 'Professor_Eyebrows'):
        (out / f'{obj.name}.json').write_text(json.dumps(
            [xyz(p) for p in pos], separators=(',', ':')))
(out / 'source.json').write_text(json.dumps(report, indent=2))
scene = portrait_scene()
head = rig.matrix_world @ rig.pose.bones['head'].head
target = head + Vector((0, -0.015, 0.057))
lighting(scene, target, 0.10)
for angle, name in ((0, 'front'), (90, 'profile')):
    camera(scene, target, 0.35, angle)
    render(scene, out / f'base_{name}.png', 650, 16)
