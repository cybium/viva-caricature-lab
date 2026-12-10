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
from dentition import new_teeth
from features import Surface, face_hair, glasses
from hair import sculpted_hair
from mesh import bake_subset, coords, material, set_coords, transformed, vertex_color
from sculpt import (EAR, EYE, LIPS, MOUTH, NOSE, NOSE_BASE, SCALP_CENTER, face_warp, field,
                    protect_glabella, segment, smooth)
from studio import camera, lighting, portrait_scene


def linear_srgb(hex_value):
    rgb = np.array([int(hex_value[i:i+2], 16) for i in (0, 2, 4)])/255
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def skin_color(body, mat, settings, eye, lip, nose, mouth, creases):
    p = transformed(coords(body.data.vertices), body.matrix_world)
    base = linear_srgb(settings['skin_srgb'])
    color = np.tile(base, (len(p), 1))
    mirror = p.copy()
    mirror[:, 0] = np.abs(mirror[:, 0])
    x, y, z = p.T

    # Warm, slightly redder high points of the face.
    warm = (
        (mirror, [.054, .782, eye.z - .050], [.048, .046, .033], [.026, .003, -.005]),
        (mirror, [.052, .795, eye.z - .083], [.040, .048, .034], [.012, .004, -.002]),
        (p, [0, nose.y + .004, nose.z - .012], [.030, .022, .020], [.026, .004, -.004]),
        (p, [0, .780, lip.z - .060], [.052, .034, .026], [.008, .002, -.001]),
    )
    for points, center, radius, amplitude in warm:
        color += field(points, center, radius)[:, None]*amplitude
    # Eye sockets, temples and the sides of the nose sit back in shadow.
    shade = (
        (mirror, [eye.x, .776, eye.z], [.034, .030, .022], [.020, .011, .007]),
        (mirror, [.068, .800, eye.z + .030], [.026, .030, .028], [.016, .010, .007]),
        (mirror, [.030, .752, nose.z + .030], [.010, .020, .028], [.012, .008, .006]),
    )
    for points, center, radius, amplitude in shade:
        color -= field(points, center, radius)[:, None]*amplitude
    # Forehead catches the light, the jaw carries a faint shaved shadow.
    forehead = np.exp(-(x/.062)**4 - ((y - .765)/.040)**2)*smooth((z - eye.z - .010)/.050)
    color += .010*forehead[:, None]
    stubble = smooth((lip.z - .012 - z)/.030)*smooth((.815 - y)/.040)*np.exp(-(x/.085)**4)
    color *= (1 - .085*stubble)[:, None]
    # Creases read as soft ochre shadow even where the geometry is shallow.
    for sign in (-1, 1):
        fold, _ = segment(p, [sign*.023, nose.y + .005, nose.z - .003],
                          [sign*.036, lip.y + .007, lip.z - .001], [.0045, .014, .0045])
        color -= .022*fold[:, None]
        marionette, _ = segment(p, [sign*.034, lip.y + .009, lip.z - .004],
                                [sign*.047, lip.y + .024, lip.z - .035], [.005, .014, .005])
        color -= .016*marionette[:, None]
    color -= .012*field(p, [0, lip.y + .012, lip.z - .017], [.030, .016, .0045])[:, None]
    bridge = np.exp(-(x/.010)**4)*np.exp(-((z - (nose.z + .048))/.043)**2)*np.exp(-((y - (nose.y + .012))/.020)**2)
    color += .014*bridge[:, None]
    for sign in (-1, 1):
        side = np.exp(-((mirror[:, 0] - .0165)/.0075)**2)*np.exp(-((z - (nose.z + .030))/.030)**2)
        color -= .010*side[:, None]
    for level in creases:
        arc = np.exp(-((z - level)/.0024)**2)*np.exp(-(x/.054)**4)
        color -= .020*arc[:, None]
    lash = np.exp(-((z - (eye.z + .0065))/.0016)**2)*np.exp(-((mirror[:, 0] - eye.x)/.020)**4)
    color -= .40*lash[:, None]*base
    under = np.exp(-((z - (eye.z - .017))/.006)**2)*np.exp(-((mirror[:, 0] - eye.x)/.020)**4)
    color -= .012*under[:, None]
    eye_socket = np.exp(-((z - eye.z)/.016)**2)*np.exp(-((mirror[:, 0] - eye.x)/.024)**4)
    color -= .012*eye_socket[:, None]
    for sign in (-1, 1):
        crow = np.exp(-((mirror[:, 0] - (eye.x + .017))/.008)**2)*np.exp(-((z - (eye.z - .002))/.010)**2)
        color -= .008*crow[:, None]

    # Vermilion, mouth line, nostrils and a soft corner shadow.
    lip_mask = np.exp(-((z - lip.z)/.0105)**2)*np.exp(-(x/.031)**4)
    lip_mask *= np.exp(-((y - lip.y)/.016)**2)
    lip_colour = linear_srgb(settings['lip_srgb'])
    color += (lip_mask*(.88 + .12*np.exp(-((z - lip.z + .004)/.006)**2)))[:, None]*(lip_colour - base)
    line = np.exp(-((z - lip.z - .0005)/.0011)**2)*np.exp(-(x/.030)**4)
    color -= .65*line[:, None]*np.abs(lip_colour)*.55
    for sign in (-1, 1):
        nostril = field(p, [sign*.0125, nose.y + .004, nose.z - .010], [.0060, .008, .0052])
        color -= .62*nostril[:, None]*base
        color += .0035*field(mirror, [.0295, .760, lip.z + .001], [.006, .012, .006])[:, None]
    # Gentle clay mottling, never a periodic band across the face.
    mottle = (np.sin(83*x + 31*z) + .6*np.sin(57*y - 19*z + .7))*np.sin(41*z + 13*x)
    color *= (1 + .013*mottle)[:, None]
    vertex_color(body, mat, np.clip(color, .012, 1))


def add_iris_discs(obj, eye_world):
    """Put an explicit domed iris on the front of each eyeball so the gaze can
    never slide the iris behind a lid."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    world = transformed(coords(obj.data.vertices), obj.matrix_world)
    inverse = obj.matrix_world.inverted()
    old = len(obj.data.vertices)
    centres = []
    weights = []
    for sign in (-1, 1):
        side = world[np.sign(world[:, 0]) == sign]
        front = side[:, 1].min()
        center = Vector((sign*abs(eye_world.x), front - .0009, eye_world.z - .0065))
        nearest = int(np.argmin(np.sum((world - np.array(center))**2, axis=1)))
        centres.append(center)
        weights.append([(g.group, g.weight) for g in obj.data.vertices[nearest].groups])
    faces = []
    ranges = []
    for center, copy in zip(centres, weights):
        first = len(bm.verts)
        radii = [.0024, .0046, .0062]
        rings = []
        for r in radii:
            row = []
            for k in range(20):
                angle = math.tau*k/20
                depth = (r/.0062)**2*.0018
                point = center + Vector((r*math.cos(angle), depth, r*math.sin(angle)))
                row.append(bm.verts.new(inverse @ point))
            rings.append(row)
        hub = bm.verts.new(inverse @ center)
        for k in range(20):
            nxt = (k + 1) % 20
            faces.append(bm.faces.new((hub, rings[0][k], rings[0][nxt])))
        for i in range(2):
            for k in range(20):
                nxt = (k + 1) % 20
                faces.append(bm.faces.new((rings[i][k], rings[i + 1][k],
                                           rings[i + 1][nxt], rings[i][nxt])))
        ranges.append((first, len(bm.verts), copy))
    for face in faces:
        face.material_index = 1
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    for first, last, copy in ranges:
        for group_index, weight in copy:
            obj.vertex_groups[group_index].add(list(range(old + first, old + last)), weight, 'REPLACE')


def eye_actions(obj, eye_world, iris, sclera):
    local = coords(obj.data.vertices)
    world = transformed(local, obj.matrix_world)
    eyeside = np.sign(world[:, 0])
    rho = np.sqrt((np.abs(world[:, 0]) - eye_world.x)**2 + (world[:, 2] - (eye_world.z - .0065))**2)
    theta = np.arctan2(world[:, 2] - (eye_world.z - .0065), np.abs(world[:, 0]) - eye_world.x)
    bands = (.12*np.sin(theta*19 + rho*620) + .11*np.sin(theta*11 - rho*760)
             + .052*np.sin(theta*33 + rho*1100))
    pupil = smooth((.0025 - rho)/.0006)
    iris_mask = smooth((.0072 - rho)/.0005)
    limbal = smooth((.0082 - rho)/.0006)
    sclera_colour = np.array([.90, .93, .97])
    iris_colour = np.array([.070, .028, .011]) + bands[:, None]*[.085, .042, .020]
    tone = sclera_colour*(1 - iris_mask[:, None]) + iris_mask[:, None]*(iris_colour*(.52 + .48*limbal[:, None]))
    tone = tone*(1 - .42*limbal[:, None]*(1 - iris_mask[:, None]))
    tone = np.where(pupil[:, None] > .5, np.array([.008, .006, .004]), tone)
    edge = np.exp(-((rho - .0063)/.0014)**2)*(np.sin(theta) < 0)
    tone -= .09*edge[:, None]
    vertex_color(obj, iris, np.clip(tone, .004, .95))
    vertex_color(obj, sclera, np.clip(tone, .004, .95))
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

    # MakeHuman's own face macros still exist in the scene; use them as deltas
    # before the analytic sculpt so the skull, nose and jaw share one authority.
    body_keys = bpy.data.objects['Professor_Body'].data.shape_keys.key_blocks
    for name, value in settings.get('authoring', {}).items():
        if name in body_keys:
            body_keys[name].value = value

    sculpt = settings['sculpt']
    warp = lambda p: face_warp(p, sculpt)
    eyeball = lambda p: face_warp(p, sculpt, eyes=True)
    oral = lambda p: face_warp(p, sculpt, oral=True)
    keep = lambda n: n.startswith(('fu_', 'viseme_'))
    all_faces = lambda polygon, base: True
    xyz = lambda point: Vector(warp(np.array([point]))[0])
    eye = Vector(eyeball(np.array([EYE]))[0])
    lip, nose, mouth, ear, scalp = map(xyz, (LIPS, NOSE_BASE, MOUTH, EAR, SCALP_CENTER))
    nose_tip = xyz(NOSE)

    skin, shader = material('Mehta • warm umber skin', linear_srgb(settings['skin_srgb']), 0.60)
    shader.inputs['Specular IOR Level'].default_value = .20
    shader.inputs['Subsurface Weight'].default_value = .025
    shader.inputs['Subsurface Scale'].default_value = 0.006
    original = bpy.data.objects['Professor_Body']
    body_cut = (original.matrix_world.inverted() @ Vector((0, 0, .943))).z
    body = bake_subset(original, warp, lambda face, base: min(base[i, 2] for i in face.vertices) > body_cut,
                       keep, [skin], correct_delta=protect_glabella)
    creases = [xyz([0, .765, h]).z for h in (1.221, 1.232, 1.243)]
    skin_color(body, skin, settings, eye, lip, nose, mouth, creases)
    surface_detail(body, skin, creases)

    sclera = material('Eyes • warm ivory sclera', [.70, .665, .615], .30)[0]
    iris = material('Eyes • deep brown iris and black pupil', [.085, .036, .014], .42)[0]
    iris.node_tree.nodes.get('Principled BSDF').inputs['Specular IOR Level'].default_value = .0
    sclera.node_tree.nodes.get('Principled BSDF').inputs['Specular IOR Level'].default_value = .05
    eyes = bake_subset(bpy.data.objects['Professor_Eyes'], eyeball,
                       lambda face, base: face.material_index != 2, lambda _: False, [sclera, iris])
    add_iris_discs(eyes, eye)
    eye_actions(eyes, eye, iris, sclera)
    teeth_mat = material('Teeth • warm ivory', [.62, .53, .40], .36)[0]
    tongue_mat = material('Tongue • muted rose', [.31, .075, .060], .5)[0]
    tooth_driver = bake_subset(bpy.data.objects['Professor_Teeth'], oral, all_faces, keep, [teeth_mat])
    bpy.context.view_layer.update()
    teeth = new_teeth(tooth_driver, rig, lip, nose_tip, mouth, teeth_mat)
    bpy.data.objects.remove(tooth_driver, do_unlink=True)
    tongue = bake_subset(bpy.data.objects['Professor_Tongue'], oral, all_faces, keep, [tongue_mat])
    eyebrow_proxy = bake_subset(bpy.data.objects['Professor_Eyebrows'], warp, all_faces, keep)

    coat = material('Coat • warm white cotton', [.74, .72, .67], .72)[0]
    plaid = plaid_material()
    clothing = []
    for name, mat in (('Professor_Cloth_jacket', coat), ('Professor_Cloth_shirt', plaid)):
        original = bpy.data.objects[name]
        cut = (original.matrix_world.inverted() @ Vector((0, 0, .859))).z
        cloth = bake_subset(original, lambda p: p*[.925, 1, 1] + [0, 0, sculpt['neck_lift']],
                            lambda face, base: max(base[i, 2] for i in face.vertices) > cut,
                            lambda _: False, [mat])
        clothing.append(cloth)
    bpy.context.view_layer.update()
    shirt_uv(clothing[1])
    head = Surface(body)
    accents = list(face_hair(head, Surface(eyebrow_proxy), rig, eye, lip, nose, mouth, settings['features']))
    bpy.data.objects.remove(eyebrow_proxy, do_unlink=True)
    accents += [glasses(head, rig, eye, ear), sculpted_hair(head, rig, scalp, settings['hair'])]
    accents += pocket_and_pen(rig, coat, Surface(clothing[0]))
    scene = portrait_scene()
    target = Vector((0, 0.834, 1.200))
    scene['portrait_target'] = tuple(target)
    scene['portrait_scale'] = .435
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
