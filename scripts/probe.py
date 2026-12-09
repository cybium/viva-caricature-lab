"""Measure the exact public source asset and render a CI-only reference."""

import json
import sys
from pathlib import Path

import numpy as np

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
from mesh import coords, transformed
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
        'active_keys': {k.name: [round(k.value, 5), k.relative_key.name, k.vertex_group]
                        for k in source.shape_keys.key_blocks if k.value}
                       if source.shape_keys else {},
    }
    if obj.name in ('Professor_Body', 'Professor_Eyes', 'Professor_Eyebrows'):
        (out / f'{obj.name}.json').write_text(json.dumps(
            [xyz(p) for p in pos], separators=(',', ':')))
scene = portrait_scene()
head = rig.matrix_world @ rig.pose.bones['head'].head
target = head + Vector((0, -0.015, 0.057))
lighting(scene, target, 0.10)
for angle, name in ((0, 'front'), (90, 'profile')):
    camera(scene, target, 0.35, angle)
    render(scene, out / f'base_{name}.png', 650, 16)

report['pose'] = {b.name: [list(row) for row in b.matrix_basis] for b in rig.pose.bones
                  if b.name in ('head', 'neck_01', 'spine_03')}
rig.animation_data_clear()
for b in rig.pose.bones:
    b.matrix_basis = Matrix.Identity(4)
for name in ('Professor_Body', 'Professor_Eyes', 'Professor_Eyebrows', 'Professor_Teeth', 'Professor_Tongue'):
    obj = bpy.data.objects[name]
    obj.data.shape_keys.animation_data_clear()
    for mod in obj.modifiers:
        mod.show_viewport = False
        mod.show_render = False
    for key in obj.data.shape_keys.key_blocks:
        if key.name.startswith(('fu_', 'viseme_')):
            key.value = 0
    bpy.context.view_layer.update()
    eval_obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    rest = [xyz(obj.matrix_world @ v.co) for v in eval_obj.data.vertices]
    report['mesh'][name]['evaluated_bounds'] = bounds(rest)
    (out / f'{name}_neutral.json').write_text(json.dumps(rest, separators=(',', ':')))
(out / 'source.json').write_text(json.dumps(report, indent=2))

# Dump the anatomy of every MakeHuman authoring morph so the sculpt can be
# planned as a linear combination instead of hand-guessed Gaussians.
body = bpy.data.objects['Professor_Body']
keys = body.data.shape_keys.key_blocks
authoring = [k for k in keys if k.name.startswith(('face_', 'age_', 'weight_', 'muscle_', 'gender_'))
             or k.name.startswith('corr_')]
saved_values = {k.name: k.value for k in keys}
for key in keys:
    key.value = 0.0
for key in keys:
    if not key.name.startswith(('fu_', 'viseme_')):
        continue
    key.value = 0.0
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
zero = coords(body.evaluated_get(depsgraph).data.vertices)
deltas, names = [], []
for key in authoring:
    key.value = 1.0
    bpy.context.view_layer.update()
    deltas.append(coords(body.evaluated_get(depsgraph).data.vertices) - zero)
    names.append(key.name)
    key.value = 0.0
np.savez_compressed(out / 'authoring_deltas.npz', names=np.array(names), deltas=np.array(deltas))
print(f'Authoring deltas: {len(names)} shapes, max {max(float(np.abs(d).max()) for d in deltas):.4f} m')
for key in keys:
    key.value = saved_values[key.name]
bpy.context.view_layer.update()
for name in ('Professor_Hair_short02',):
    bpy.data.objects[name].hide_render = True
target = Vector((0, .855, 1.16))
camera(scene, target, .40, 0)
render(scene, out / 'reset_front.png', 650, 16)
