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
from features import Surface, face_hair, glasses
from hair import sculpted_hair
from mesh import bake_subset, coords, material, set_coords, transformed, vertex_color
from sculpt import EAR, EYE, LIPS, SCALP_CENTER, face_warp, field, protect_glabella, smooth
from studio import camera, lighting, portrait_scene


def linear_srgb(hex_value):
    rgb = np.array([int(hex_value[i:i+2], 16) for i in (0, 2, 4)])/255
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def skin_color(body, mat, settings, lip_z):
    p = transformed(coords(body.data.vertices), body.matrix_world)
    base = linear_srgb(settings['skin_srgb'])
    color = np.tile(base, (len(p), 1))
    mirror = p.copy()
    mirror[:, 0] = np.abs(mirror[:, 0])
    tones = (
        (mirror, [.064, .746, 1.148], [.044, .041, .037], [.048, .008, .001]),
        (mirror, [.105, .823, 1.168], [.038, .038, .038], [.038, -.008, -.006]),
        (mirror, [.043, .767, 1.174], [.026, .030, .008], [-.024, -.012, -.005]),
        (p, [0, .738, 1.144], [.025, .022, .023], [.037, .006, -.003]),
        (p, [0, .780, lip_z], [.026, .016, .014], [-.155, -.058, -.024]),
    )
    for points, center, radius, amplitude in tones:
        color += field(points, center, radius)[:, None] * amplitude
    lip = field(p, [0, .743, lip_z-.0005], [.027, .010, .0058])
    color += .80*lip[:, None]*(linear_srgb(settings['lip_srgb']) - base)
    x, y, z = p.T
    front = np.exp(-(x/.058)**4 - ((y-.751)/.025)**2)
    for height, radius, amplitude in ((1.232, .060, .034), (1.245, .053, .027), (1.257, .043, .021)):
        arc = (z - height - .007*(x/radius)**2 + .023*x)/.0033
        color -= (amplitude*np.exp(-arc**2)*front)[:, None]*np.array([1, .48, .22])
    vertex_color(body, mat, np.clip(color, .012, 1))


def eye_actions(obj, eye_world, mat):
    local = coords(obj.data.vertices)
    world = transformed(local, obj.matrix_world)
    eyeside = np.sign(world[:, 0])
    d = np.stack(((np.abs(world[:, 0])-eye_world.x)/.0085,
                  (world[:, 2]-eye_world.z)/.0085), axis=1)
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

    skin, shader = material('Mehta • warm umber skin', linear_srgb(settings['skin_srgb']), 0.60)
    shader.inputs['Specular IOR Level'].default_value = .26
    shader.inputs['Subsurface Weight'].default_value = .055
    shader.inputs['Subsurface Scale'].default_value = 0.007
    original = bpy.data.objects['Professor_Body']
    body_cut = (original.matrix_world.inverted() @ Vector((0, 0, .943))).z
    body = bake_subset(original, warp, lambda face, base: min(base[i, 2] for i in face.vertices) > body_cut,
                       keep, [skin], correct_delta=protect_glabella)
    skin_color(body, skin, settings, lip.z)
    surface_detail(body, skin)

    sclera = material('Eyes • warm ivory sclera', [.69, .64, .58], .25)[0]
    iris = material('Eyes • deep brown iris and black pupil', [.11, .045, .019], .23)[0]
    eyes = bake_subset(bpy.data.objects['Professor_Eyes'], eyeball,
                       lambda face, base: face.material_index != 2, lambda _: False, [sclera, iris])
    eye_actions(eyes, eye, iris)
    teeth_mat = material('Teeth • warm ivory', [.69, .59, .47], .38)[0]
    tongue_mat = material('Tongue • muted rose', [.25, .056, .051], .5)[0]
    original_teeth = bpy.data.objects['Professor_Teeth']
    jaw = original_teeth.data.shape_keys.key_blocks['fu_jawOpen']
    jaw_motion = np.linalg.norm(coords(jaw.data)-coords(jaw.relative_key.data), axis=1)
    upper = 1-smooth((jaw_motion-.002)/.005)

    def teeth_warp(points):
        sculpted = oral(points)
        sculpted[:, 1] -= .0075*upper
        sculpted[:, 2] -= .0048*upper
        return sculpted

    teeth = bake_subset(original_teeth, teeth_warp, all_faces, keep, [teeth_mat])
    tongue = bake_subset(bpy.data.objects['Professor_Tongue'], oral, all_faces, keep, [tongue_mat])
    eyebrow_proxy = bake_subset(bpy.data.objects['Professor_Eyebrows'], warp, all_faces, keep)

    coat = material('Coat • warm white cotton', [.74, .72, .67], .72)[0]
    plaid = plaid_material()
    clothing = []
    for name, mat in (('Professor_Cloth_jacket', coat), ('Professor_Cloth_shirt', plaid)):
        original = bpy.data.objects[name]
        cut = (original.matrix_world.inverted() @ Vector((0, 0, .859))).z
        cloth = bake_subset(original, lambda p: p*[.925, 1, 1]+[0, 0, sculpt['neck_lift']],
                             lambda face, base: max(base[i, 2] for i in face.vertices) > cut,
                             lambda _: False, [mat])
        clothing.append(cloth)
    bpy.context.view_layer.update()
    shirt_uv(clothing[1])
    head = Surface(body)
    accents = list(face_hair(head, Surface(eyebrow_proxy), rig, eye, lip.z, settings['features']))
    bpy.data.objects.remove(eyebrow_proxy, do_unlink=True)
    accents += [glasses(head, rig, eye, ear), sculpted_hair(head, rig, scalp, settings['hair'])]
    accents += pocket_and_pen(rig, coat, Surface(clothing[0]))
    scene = portrait_scene()
    target = Vector((0, 0.834, 1.176))
    scene['portrait_target'] = tuple(target)
    scene['portrait_scale'] = .405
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
