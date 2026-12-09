"""Generate tileable tangent normals and roughness for UV-attached clay tool marks."""

import bpy
import numpy as np


def image(name, rgb):
    size = rgb.shape[0]
    tex = bpy.data.images.new(name, size, size, alpha=False)
    tex.colorspace_settings.name = 'Non-Color'
    pixels = np.concatenate((rgb, np.ones((size, size, 1))), axis=-1)
    tex.pixels.foreach_set(pixels.astype(np.float32).ravel())
    tex.pack()
    return tex


def surface_detail(body, material):
    uv_name = body.data.uv_layers.active.name
    y, x = np.mgrid[0:512, 0:512] * (2*np.pi/512)
    ragged = .42*np.sin(13*x - 11*y) + .34*np.sin(6*x + 15*y)
    marks = np.sin(64*x + 36*y + 2.8*np.sin(7*x - 5*y + ragged)
                   + 3.5*np.sin(4*x + 9*y))
    crossgrain = np.sin(53*y - 47*x + 3.4*np.sin(10*x + 6*y))
    fine = np.sin(104*x - 122*y + 2.0*np.sin(11*x + 3*y))
    height = .14*marks + .078*crossgrain + .025*fine
    slope_x = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    slope_y = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    normal = np.stack((-slope_x, -slope_y, np.ones_like(height)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    roughness = .76 + .05*marks + .027*crossgrain
    rough_rgb = np.stack((np.ones_like(height), roughness, np.zeros_like(height)), axis=-1)

    tree = material.node_tree
    shader = tree.nodes.get('Principled BSDF')
    uv = tree.nodes.new('ShaderNodeUVMap')
    uv.uv_map = uv_name
    normal_tex = tree.nodes.new('ShaderNodeTexImage')
    normal_tex.image = image('Clay • tangent tool marks', normal*.5 + .5)
    tree.links.new(uv.outputs['UV'], normal_tex.inputs['Vector'])
    normals = tree.nodes.new('ShaderNodeNormalMap')
    normals.uv_map = uv_name
    normals.inputs['Strength'].default_value = .24
    tree.links.new(normal_tex.outputs['Color'], normals.inputs['Color'])
    tree.links.new(normals.outputs['Normal'], shader.inputs['Normal'])
    rough_tex = tree.nodes.new('ShaderNodeTexImage')
    rough_tex.image = image('Clay • surface roughness', rough_rgb)
    tree.links.new(uv.outputs['UV'], rough_tex.inputs['Vector'])
    separate = tree.nodes.new('ShaderNodeSeparateColor')
    tree.links.new(rough_tex.outputs['Color'], separate.inputs['Color'])
    tree.links.new(separate.outputs['Green'], shader.inputs['Roughness'])


def hair_grooves(shell, obj, material):
    uv = obj.data.uv_layers.new(name='Strand direction')
    for polygon in obj.data.polygons:
        coords = [shell.tube_uv.get(i, (0, 0)) for i in polygon.vertices]
        seam = min(u for u, _ in coords) < .10 and max(u for u, _ in coords) > .89
        for loop, (u, v) in zip(polygon.loop_indices, coords):
            uv.uv[loop].vector = (u + int(seam and u < .10), v)
    tex = bpy.data.images.get('Hair • flowing strand grooves')
    if tex is None:
        v, u = np.mgrid[0:256, 0:256] * (2*np.pi/256)
        drift = .6*np.sin(v) + .3*np.sin(3*v + 5*u)
        grain = .17*np.sin(42*u + drift) + .10*np.sin(31*u - drift) + .09*np.sin(23*u + 2*drift)
        slope = np.roll(grain, -1, axis=1) - np.roll(grain, 1, axis=1)
        normal = np.stack((-slope, np.zeros_like(slope), np.ones_like(slope)), axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        tex = image('Hair • flowing strand grooves', normal*.5 + .5)
    tree = material.node_tree
    lookup = tree.nodes.new('ShaderNodeUVMap')
    lookup.uv_map = uv.name
    texture = tree.nodes.new('ShaderNodeTexImage')
    texture.image = tex
    tree.links.new(lookup.outputs['UV'], texture.inputs['Vector'])
    normals = tree.nodes.new('ShaderNodeNormalMap')
    normals.uv_map = uv.name
    normals.inputs['Strength'].default_value = .40
    tree.links.new(texture.outputs['Color'], normals.inputs['Color'])
    tree.links.new(normals.outputs['Normal'], tree.nodes.get('Principled BSDF').inputs['Normal'])
