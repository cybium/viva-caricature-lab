"""White lab coat, UV-baked plaid, and a front-pocket pen."""

import bpy
import numpy as np
from mathutils import Vector

from mesh import Shells, catmull, material, mesh_object, weight


def plaid_material():
    mat, shader = material('Shirt • warm charcoal and ochre check', (0.26, 0.15, 0.075), 0.70)
    size = 128
    y, x = np.mgrid[0:size, 0:size]
    x_high, y_high = x < size/2, y < size/2
    palette = np.array([[.25, .25, .23], [.46, .34, .18], [.49, .37, .20], [.73, .52, .24]])
    rgb = palette[x_high.astype(int) + 2*y_high.astype(int)]
    pin = ((x % (size/2) < 3) | (y % (size/2) < 3))[..., None]
    weave = np.where((x + y*2) % 4 == 0, .032, -.008)[..., None]
    pixels = np.concatenate([np.clip(rgb + .047*pin + weave, 0, 1),
                             np.ones((size, size, 1))], axis=-1)
    img = bpy.data.images.new('Mehta • repeating woven check', size, size, alpha=False)
    img.pixels.foreach_set(pixels.astype(np.float32).ravel())
    img.pack()
    tree = mat.node_tree
    uv = tree.nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'Woven check'
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = img
    tree.links.new(uv.outputs['UV'], tex.inputs['Vector'])
    tree.links.new(tex.outputs['Color'], shader.inputs['Base Color'])
    return mat


def shirt_uv(obj):
    destination = obj.data.uv_layers.new(name='Woven check')
    for polygon in obj.data.polygons:
        for loop, vid in zip(polygon.loop_indices, polygon.vertices):
            x, _, z = obj.matrix_world @ obj.data.vertices[vid].co
            destination.uv[loop].vector = (x / .026, z / .026)


def pocket_and_pen(rig, coat, surface):
    seam = material('Coat • pocket seam', (.58, .55, .50), 0.74)[0]
    navy = material('Pen • midnight blue', (.016, .041, .12), 0.33, 0.08)[0]
    brass = material('Pen • brushed nickel', (.58, .43, .27), 0.29, 0.72)[0]
    xc, zc = 0.106, 1.016
    profile = [(-.028, .012), (-.028, -.031), (-.017, -.041),
               (.018, -.041), (.029, -.030), (.030, .015), (.0, .010)]
    points = catmull([(x+xc, 0, z+zc) for x, z in profile[-1:] + profile + profile[:2]], 4)[4:32]
    outer = [surface.front(p.x, p.z)[0] - Vector((0, .0015, 0)) for p in points]
    center = surface.front(xc, zc - .014)[0] - Vector((0, .0030, 0))
    faces = [(len(outer), (i+1) % len(outer), i) for i in range(len(outer))]
    patch = mesh_object('Lab coat breast pocket', outer + [center], faces, [coat])
    weight(patch, rig, 'spine_03')
    details = Shells()
    details.tube(outer, [.00058]*len(outer), sides=5, closed=True)
    pen = surface.front(xc + .009, zc + .019)[0] - Vector((0, .011, 0))
    body = catmull([pen + Vector(d) for d in ((-.001, 0, -.017), (0, 0, .011), (.001, 0, .017))], 4)
    details.tube(body, [.0029]*8 + [.0008], sides=10, material=1)
    clip = catmull([pen + Vector(d) for d in ((.003, -.0005, .010), (.003, -.0032, .005),
                                               (.002, -.0035, -.013))], 4)
    details.tube(clip, [.0009]*len(clip), sides=7, material=2)
    obj = details.object('Pocket welt and clipped pen', [seam, navy, brass])
    weight(obj, rig, 'spine_03')
    return patch, obj
