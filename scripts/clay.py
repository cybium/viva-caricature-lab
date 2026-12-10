"""Generate tileable tangent normals and roughness for UV-attached clay tool marks."""

import bpy
import numpy as np
from mesh import coords, transformed


def image(name, rgb):
    size = rgb.shape[0]
    tex = bpy.data.images.new(name, size, size, alpha=False)
    tex.colorspace_settings.name = 'Non-Color'
    pixels = np.concatenate((rgb, np.ones((size, size, 1))), axis=-1)
    tex.pixels.foreach_set(pixels.astype(np.float32).ravel())
    tex.pack()
    return tex


def tool_noise(u, v, cells, seed):
    rng = np.random.default_rng(seed)
    grain = rng.uniform(-1, 1, (cells, cells))
    x, y = u*cells, v*cells
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x-i, y-j
    a, b = a*a*(3-2*a), b*b*(3-2*b)
    return (
        grain[j % cells, i % cells]*(1-a)*(1-b)
        + grain[j % cells, (i+1) % cells]*a*(1-b)
        + grain[(j+1) % cells, i % cells]*(1-a)*b
        + grain[(j+1) % cells, (i+1) % cells]*a*b
    )


def surface_detail(body, material, creases):
    xyz = transformed(coords(body.data.vertices), body.matrix_world)
    uv_layer = body.data.uv_layers.new(name='Rest-sculpt clay marks')
    u = .5 + np.arctan2(xyz[:, 0], .844-xyz[:, 1])/(2*np.pi)
    v = (xyz[:, 2]-1.00)/.365
    for polygon in body.data.polygons:
        ids = list(polygon.vertices)
        seam = max(u[ids])-min(u[ids]) > .5
        for loop, i in zip(polygon.loop_indices, ids):
            uv_layer.uv[loop].vector = (u[i]+int(seam and u[i] < .5), v[i])
    uv_name = uv_layer.name
    size = 768
    v, u = np.mgrid[0:size, 0:size]/size
    broad = tool_noise(u, v, 102, 73)
    fine = tool_noise(u + .007*broad, v, 178, 144)
    height = .000085*broad + .000048*fine
    z = 1.00 + v*.365
    for level, width, depth in zip(creases, (.120, .103, .083), (.0016, .00135, .00105)):
        ux = (u-.5)/width
        arc = z - level - .009*ux**2 + .003*ux
        height -= depth*np.exp(-(arc/.0022)**2 - ux**6)
    slope_x = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))/(1.18/size)
    slope_y = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0))/(.73/size)
    normal = np.stack((-slope_x, -slope_y, np.ones_like(height)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    roughness = .60 + .034*broad + .027*fine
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
    normals.inputs['Strength'].default_value = .68
    tree.links.new(normal_tex.outputs['Color'], normals.inputs['Color'])
    tree.links.new(normals.outputs['Normal'], shader.inputs['Normal'])
    rough_tex = tree.nodes.new('ShaderNodeTexImage')
    rough_tex.image = image('Clay • surface roughness', rough_rgb)
    tree.links.new(uv.outputs['UV'], rough_tex.inputs['Vector'])
    separate = tree.nodes.new('ShaderNodeSeparateColor')
    tree.links.new(rough_tex.outputs['Color'], separate.inputs['Color'])
    tree.links.new(separate.outputs['Green'], shader.inputs['Roughness'])


def strand_normal(material, uv_name, name, size=512, freq=26, drift=1.4, strength=.75):
    """Fine carved strand grooves running along the loft direction."""
    v, u = np.mgrid[0:size, 0:size]/(size - 1)
    wave = np.sin(2*np.pi*(freq*u + drift*np.sin(2*np.pi*(2*v + .2)) + .012*np.sin(2*np.pi*7*v)))
    height = .62*wave
    height += .30*np.sin(2*np.pi*((freq*2.3)*u - .8*np.sin(2*np.pi*3*v + 1.1)))
    height += .22*np.sin(2*np.pi*(freq*.55*u))*np.sin(2*np.pi*5*v + .4)
    slope = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))*2.2
    normal = np.stack((-slope, np.zeros_like(slope), np.ones_like(slope)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    tex = image(name, normal*.5 + .5)
    tree = material.node_tree
    lookup = tree.nodes.new('ShaderNodeUVMap')
    lookup.uv_map = uv_name
    texture = tree.nodes.new('ShaderNodeTexImage')
    texture.image = tex
    tree.links.new(lookup.outputs['UV'], texture.inputs['Vector'])
    normals = tree.nodes.new('ShaderNodeNormalMap')
    normals.uv_map = uv_name
    normals.inputs['Strength'].default_value = strength
    tree.links.new(texture.outputs['Color'], normals.inputs['Color'])
    tree.links.new(normals.outputs['Normal'], tree.nodes.get('Principled BSDF').inputs['Normal'])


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
