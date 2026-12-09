"""Render one portrait or one expression in a matrix job."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

sys.path.insert(0, str(Path(__file__).parent))
from expressions import EXPRESSIONS, RIG_CHECKS, VIEWS
from studio import camera, render


shot, samples, size, output = sys.argv[sys.argv.index('--') + 1:]
scene = bpy.context.scene
rig = bpy.data.objects['Professor_Rig']
target = Vector(scene['portrait_target'])
poses = EXPRESSIONS | RIG_CHECKS
values = poses[shot][1] if shot not in VIEWS else {}
for obj in bpy.context.scene.objects:
    if obj.type == 'MESH' and obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks:
            if key != obj.data.shape_keys.reference_key:
                key.value = values.get(key.name, 0.0)
if shot in VIEWS:
    camera(scene, target, scene['portrait_scale'], VIEWS[shot])
else:
    _, _, angles = poses[shot]
    neck, head = rig.pose.bones['neck_01'], rig.pose.bones['head']
    for bone, share in ((neck, 0.25), (head, 0.75)):
        bone.rotation_mode = 'XYZ'
        bone.rotation_euler = Euler(tuple(math.radians(x) * share for x in angles))
    camera(scene, target + Vector((0, 0, 0.005)), scene['portrait_scale'] * 0.98, 8)
out = Path(output)
out.mkdir(parents=True, exist_ok=True)
render(scene, out / f'{shot}.png', int(size), int(samples))
