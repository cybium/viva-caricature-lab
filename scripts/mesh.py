"""Rigged mesh construction without applying any topology modifier to morphs."""

import math
from array import array

import bpy
import numpy as np
from mathutils import Vector


def coords(data):
    raw = np.empty(len(data) * 3, dtype=np.float32)
    data.foreach_get('co', raw)
    return raw.reshape((-1, 3))


def set_coords(data, points):
    data.foreach_set('co', np.ascontiguousarray(points, dtype=np.float32).ravel())


def vertex_color(obj, mat, colors):
    layer = obj.data.color_attributes.get('Tint')
    if layer is None:
        layer = obj.data.color_attributes.new(name='Tint', type='FLOAT_COLOR', domain='POINT')
    alpha = np.ones((len(colors), 1))
    layer.data.foreach_set('color', np.ascontiguousarray(np.hstack((colors, alpha)), dtype=np.float32).ravel())
    tree = mat.node_tree
    paint = tree.nodes.new('ShaderNodeVertexColor')
    paint.layer_name = layer.name
    shader = tree.nodes.get('Principled BSDF')
    tree.links.new(paint.outputs['Color'], shader.inputs['Base Color'])

def transformed(points, matrix):
    m = np.array(matrix)
    return points @ m[:3, :3].T + m[:3, 3]


def material(name, color, roughness=0.48, metallic=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*color, 1)
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color, 1)
    shader.inputs['Roughness'].default_value = roughness
    shader.inputs['Metallic'].default_value = metallic
    return mat, shader


def mesh_object(name, verts, faces, materials, indices=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces, shade_flat=False)
    mesh.update()
    for mat in materials:
        mesh.materials.append(mat)
    if indices is not None:
        mesh.polygons.foreach_set('material_index', array('i', indices))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def recalculate(obj):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.select_set(False)


def weight(obj, rig, bone):
    group = obj.vertex_groups.new(name=bone)
    group.add(range(len(obj.data.vertices)), 1.0, 'REPLACE')
    skin = obj.modifiers.new('Professor armature', 'ARMATURE')
    skin.object = rig
    matrix = obj.matrix_world.copy()
    obj.parent = rig
    obj.matrix_world = matrix


def bake_subset(obj, warp, face_filter, keep_key, materials=None, correct_delta=None):
    """Preserve vertex order, UVs, normals by smoothing, bone weights and all selected morph deltas."""
    src = obj.data
    keys = src.shape_keys
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for modifier in obj.modifiers:
        modifier.show_viewport = False
    retained = []
    if keys:
        keys.animation_data_clear()
        retained = [key for key in keys.key_blocks if key != keys.reference_key and keep_key(key.name)]
        for key in retained:
            key.value = 0.0
    bpy.context.view_layer.update()
    base = coords(obj.evaluated_get(depsgraph).data.vertices)
    if len(base) != len(src.vertices):
        raise ValueError(f'Morph bake changed topology on {obj.name}')
    faces = [p for p in src.polygons if face_filter(p, base)]
    joined = sorted({i for face in faces for i in face.vertices})
    lookup = {old: new for new, old in enumerate(joined)}
    if not faces:
        raise ValueError(f'No faces left for {obj.name}')
    old_world = obj.matrix_world.copy()
    old_world_inv = old_world.inverted()
    rest = base[joined]
    resting = transformed(rest, old_world)
    sculpted_rest = warp(resting)
    local = transformed(sculpted_rest, old_world_inv)
    dest = mesh_object(f'{obj.name}_baked', local,
                       [[lookup[i] for i in p.vertices] for p in faces],
                       materials if materials is not None else list(src.materials),
                       [p.material_index for p in faces])
    for uv in src.uv_layers:
        uv_new = dest.data.uv_layers.new(name=uv.name, do_init=False)
        for p, pn in zip(faces, dest.data.polygons):
            for li, ln in zip(p.loop_indices, pn.loop_indices):
                uv_new.uv[ln].vector = uv.uv[li].vector
    for group in obj.vertex_groups:
        dest.vertex_groups.new(name=group.name)
    for new, old in enumerate(joined):
        for g in src.vertices[old].groups:
            dest.vertex_groups[g.group].add([new], g.weight, 'REPLACE')
    if retained:
        dest.shape_key_add(name='Basis', from_mix=False)
        for key in retained:
            key.value = 1.0
            bpy.context.view_layer.update()
            posed = coords(obj.evaluated_get(depsgraph).data.vertices)[joined]
            if np.any(posed != rest) or (obj.name == 'Professor_Body' and key.name == 'viseme_sil'):
                result = dest.shape_key_add(name=key.name, from_mix=False)
                sculpted = warp(transformed(posed, old_world))
                if correct_delta:
                    sculpted = sculpted_rest + correct_delta(key.name, resting, sculpted - sculpted_rest)
                set_coords(result.data, transformed(sculpted, old_world_inv))
                result.slider_max = 2.0
                result.value = 0.0
            key.value = 0.0
    for orig in obj.modifiers:
        if orig.type == 'ARMATURE':
            modifier = dest.modifiers.new(orig.name, 'ARMATURE')
            modifier.object = orig.object
            modifier.use_deform_preserve_volume = orig.use_deform_preserve_volume
    dest.parent = obj.parent
    dest.parent_type = obj.parent_type
    dest.parent_bone = obj.parent_bone
    dest.matrix_world = old_world
    original_name = obj.name
    bpy.data.objects.remove(obj, do_unlink=True)
    dest.name = original_name
    return dest


def catmull(points, steps):
    pts = [Vector(p) for p in points]
    sampled = []
    for i in range(len(pts) - 1):
        a, b, c, d = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
        for j in range(steps):
            t = j / steps
            sampled.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t*t
                                  + (-a + 3 * b - 3 * c + d) * t*t*t))
    return sampled + [pts[-1]]


class Shells:
    """Accumulate closed cross-sections into a single mobile mesh."""

    def __init__(self):
        self.verts, self.faces, self.indices = [], [], []
        self.tube_uv = {}

    def face(self, vertices, material=0):
        self.faces.append(tuple(vertices))
        self.indices.append(material)

    def tube(self, points, widths, depths=None, axis=(0, -1, 0), sides=10,
             material=0, flutes=0, stripes=None, closed=False):
        depths = widths if depths is None else depths
        start = len(self.verts)
        count = len(points)
        guide = Vector(axis)
        for i, p in enumerate(points):
            p = Vector(p)
            before = (i - 1) % count if closed or i > 0 else i
            after = (i + 1) % count if closed or i < count - 1 else i
            tangent = (Vector(points[after]) - Vector(points[before])).normalized()
            radial = guide.cross(tangent).normalized()
            if radial.length < 0.01:
                radial = Vector((0, 0, 1)).cross(tangent).normalized()
            normal = tangent.cross(radial)
            width, depth = float(widths[i]), float(depths[i])
            for j in range(sides):
                theta = math.tau * j / sides
                ripple = 1 + 0.095 * math.cos(flutes * theta + i * 0.13) if flutes else 1
                self.verts.append(p + ripple * (width * math.cos(theta) * radial
                                                 + depth * math.sin(theta) * normal))
                self.tube_uv[start + i*sides + j] = (j/sides, i/max(1, count - 1))
        for i in range(count if closed else count - 1):
            a, b = start + sides * i, start + sides * ((i + 1) % count)
            for j in range(sides):
                nxt = (j + 1) % sides
                shade = stripes[j % len(stripes)] if stripes else material
                self.face((a + j, a + nxt, b + nxt, b + j), shade)
        if not closed:
            self.face(range(start + sides - 1, start - 1, -1), material)
            end = start + sides * (count - 1)
            self.face(range(end, end + sides), material)

    def object(self, name, materials):
        return mesh_object(name, self.verts, self.faces, materials, self.indices)
