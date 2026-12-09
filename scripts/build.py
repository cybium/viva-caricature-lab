"""Build the rigged bust and its Unity transport asset; run only in CI."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
from clay import surface_detail
from clothing import plaid_material, pocket_and_pen, shirt_uv
from features import Surface, face_hair, glasses, swept_hair
from mesh import bake_subset, coords, material, set_coords, transformed, vertex_color
from sculpt import EAR, EYE, LIPS, SCALP_CENTER, face_warp, field, protect_glabella, smooth
from studio import camera, lighting, portrait_scene


def skin_color(body, mat, settings, lip_z):
    p = transformed(coords(body.data.vertices), body.matrix_world)
    color = np.tile(settings['skin'], (len(p), 1))
    mirror = p.copy()
    mirror[:, 0] = np.abs(mirror[:, 0])
    tones = (
        (mirror, [0.054, 0.760, 1.151], [.041, .039, .036], [.029, -.013, -.010]),
        (mirror, [0.092, 0.844, 1.168], [.023, .026, .030], [.028, -.018, -.012]),
        (mirror, [0.041, 0.769, 1.171], [.034, .034, .008], [-.031, -.014, -.007]),
        (p, [0, 0.745, lip_z], [.026, .014, .0047], [-.114, -.060, -.028]),
        (p, [0, 0.787, lip_z - .003], [.026, .023, .016], [-.15, -.069, -.035]),
    )
    for points, center, radius, amplitude in tones:
        color += field(points, center, radius)[:, None] * amplitude
    if settings.get('clay'):
        x, y, z = p.T
        front = np.exp(-(x/.051)**4 - ((y-.757)/.023)**2)
        for height, radius, amplitude in ((1.230, .049, .011), (1.240, .043, .009), (1.250, .035, .006)):
            arc = (z - height - .006*(x/radius)**2) / .0027
            color -= (amplitude*np.exp(-arc**2)*front)[:, None] * np.array([1, .68, .48])
    vertex_color(body, mat, np.clip(color, 0.025, 1))


def eye_actions(obj, eye_world, mat):
    local = coords(obj.data.vertices)
    world = transformed(local, obj.matrix_world)
    eyeside = np.sign(world[:, 0])
    d = np.stack(((np.abs(world[:, 0])-eye_world.x)/.0071,
                  (world[:, 2]-eye_world.z)/.0071), axis=1)
    r = np.linalg.norm(d, axis=1)
    theta = np.arctan2(d[:, 1], d[:, 0])
    bands = (.12*np.sin(theta*19 + r*3) + .11*np.sin(theta*11 - r*4)
             + .052*np.sin(theta*33 + r*6))
    pupil = smooth((r-.45)/.085)
    limbal = smooth((1.0-r)/.25)
    irises = np.array([.088, .035, .013]) + bands[:, None] * [.115, .061, .028]
    tones = .006 + irises*pupil[:, None]*(.26 + .74*limbal[:, None])
    vertex_color(obj, mat, np.clip(tones, .004, .25))
    obj.shape_key_add(name='Basis', from_mix=False)
    for sign, side in ((1, 'Left'), (-1, 'Right')):
        pivot = np.array(eye_world)
        pivot[0] *= sign
        matches = eyeside == sign
        for direction, axis, angle in (
            ('Up', 'X', -17), ('Down', 'X', 17), ('In', 'Z', -17*sign), ('Out', 'Z', 17*sign),
        ):
            rotate = np.array(Matrix.Rotation(math.radians(angle), 3, axis))
            moving = world.copy()
            moving[matches] = (moving[matches] - pivot) @ rotate.T + pivot
            key = obj.shape_key_add(name=f'fu_eyeLook{direction}{side}', from_mix=False)
            set_coords(key.data, transformed(moving, obj.matrix_world.inverted()))
            key.value = 0.0


def build(settings):
    scene = bpy.context.scene
    rig = bpy.data.objects['Professor_Rig']
    rig.animation_data_clear()
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    source = ('Professor_Body', 'Professor_Eyes', 'Professor_Eyebrows', 'Professor_Teeth', 'Professor_Tongue',
              'Professor_Cloth_jacket', 'Professor_Cloth_shirt')
    for obj in list(scene.objects):
        if obj.name not in source and obj != rig:
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()

    sculpt = settings['sculpt']
    warp = lambda p: face_warp(p, sculpt)
    eyeball = lambda p: face_warp(p, sculpt, eyes=True)
    oral = lambda p: face_warp(p, sculpt, oral=True)
    keep = lambda n: n.startswith(('fu_', 'viseme_'))
    all_faces = lambda polygon, base: True
    xyz = lambda point: Vector(warp(np.array([point]))[0])
    eye = Vector(eyeball(np.array([EYE]))[0])
    ear, lip, scalp = map(xyz, (EAR, LIPS, SCALP_CENTER))

    skin, shader = material('Mehta • warm umber skin', settings['skin'], 0.55)
    shader.inputs['Subsurface Weight'].default_value = 0.025 if settings.get('clay') else 0.13
    shader.inputs['Subsurface Scale'].default_value = 0.007
    original = bpy.data.objects['Professor_Body']
    body_cut = (original.matrix_world.inverted() @ Vector((0, 0, .943))).z
    body = bake_subset(original, warp, lambda face, base: min(base[i, 2] for i in face.vertices) > body_cut,
                       keep, [skin], correct_delta=protect_glabella)
    skin_color(body, skin, settings, lip.z)
    if settings.get('clay'):
        surface_detail(body, skin)

    sclera = material('Eyes • warm ivory sclera', [.69, .64, .58], .25)[0]
    iris = material('Eyes • deep brown iris and black pupil', [.11, .045, .019], .23)[0]
    eyes = bake_subset(bpy.data.objects['Professor_Eyes'], eyeball,
                       lambda face, base: face.material_index != 2, lambda _: False, [sclera, iris])
    eye_actions(eyes, eye, iris)
    teeth_mat = material('Teeth • warm ivory', [.69, .59, .47], .38)[0]
    tongue_mat = material('Tongue • muted rose', [.25, .056, .051], .5)[0]
    teeth = bake_subset(bpy.data.objects['Professor_Teeth'], oral, all_faces, keep, [teeth_mat])
    tongue = bake_subset(bpy.data.objects['Professor_Tongue'], oral, all_faces, keep, [tongue_mat])
    eyebrow_proxy = bake_subset(bpy.data.objects['Professor_Eyebrows'], warp, all_faces, keep)

    coat = material('Coat • warm white cotton', [.74, .72, .67], .72)[0]
    plaid = plaid_material()
    clothing = []
    for name, mat in (('Professor_Cloth_jacket', coat), ('Professor_Cloth_shirt', plaid)):
        original = bpy.data.objects[name]
        cut = (original.matrix_world.inverted() @ Vector((0, 0, .859))).z
        cloth = bake_subset(original, lambda p: p, lambda face, base: max(base[i, 2] for i in face.vertices) > cut,
                             lambda _: False, [mat])
        clothing.append(cloth)
    bpy.context.view_layer.update()
    shirt_uv(clothing[1])
    head = Surface(body)
    accents = list(face_hair(head, Surface(eyebrow_proxy), rig, eye, lip.z, settings['features']))
    bpy.data.objects.remove(eyebrow_proxy, do_unlink=True)
    accents += [glasses(head, rig, eye, ear), swept_hair(head, rig, scalp, settings['hair'])]
    accents += pocket_and_pen(rig, coat, Surface(clothing[0]))
    scene = portrait_scene()
    target = Vector((0, 0.842, 1.180))
    scene['portrait_target'] = tuple(target)
    scene['portrait_scale'] = .365
    scene['caricature_variant'] = settings['name']
    lighting(scene, target, .12)
    camera(scene, target, scene['portrait_scale'], 0)
    return [rig, body, eyes, teeth, tongue, *clothing, *accents]


def export(assets, out, stem):
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    for obj in assets:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = assets[0]
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f'{stem}.blend'), compress=True)
    result = bpy.ops.export_scene.gltf(
        filepath=str(out / f'{stem}.glb'), export_format='GLB', use_selection=True,
        export_skins=True, export_morph=True, export_morph_normal=False,
        export_morph_tangent=False, export_apply=False, export_animations=False,
        export_yup=True,
    )
    if result != {'FINISHED'}:
        raise RuntimeError(f'GLB export failed: {result}')


variant, destination = map(Path, sys.argv[sys.argv.index('--') + 1:])
out = destination.resolve()
out.mkdir(parents=True, exist_ok=True)
export(build(json.loads(variant.read_text())), out, f'dr_mehta_{variant.stem}')
