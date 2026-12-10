import math

import bpy
from mathutils import Vector


def portrait_scene():
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.07
    scene.cycles.max_bounces = 5
    scene.cycles.transparent_max_bounces = 6
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'AgX'
    try:
        scene.view_settings.look = 'AgX - Punchy'
    except TypeError:
        scene.view_settings.look = 'None'
    scene.view_settings.exposure = -.50
    scene.use_nodes = False
    world = bpy.data.worlds.new('Neutral grey • studio')
    world.use_nodes = True
    nodes = world.node_tree.nodes
    ambient = nodes.get('Background')
    ambient.inputs['Color'].default_value = (0.50, 0.43, 0.33, 1)
    ambient.inputs['Strength'].default_value = 0.10
    background = nodes.new('ShaderNodeBackground')
    background.inputs['Color'].default_value = (0.17, 0.155, 0.14, 1)
    ray = nodes.new('ShaderNodeLightPath')
    mix = nodes.new('ShaderNodeMixShader')
    links = world.node_tree.links
    links.new(ray.outputs['Is Camera Ray'], mix.inputs[0])
    links.new(ambient.outputs[0], mix.inputs[1])
    links.new(background.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes.get('World Output').inputs['Surface'])
    scene.world = world
    return scene


def lighting(scene, target, scale):
    for name, offset, power, size, color in (
        ('Warm key', (-2.0, -3.6, 2.7), 2700, 1.8, (1.0, 0.72, 0.42)),
        ('Warm fill', (3.3, -2.2, 0.7), 120, 3.0, (1.0, 0.90, 0.80)),
        ('Hair edge', (1.2, 2.6, 2.7), 800, 2.3, (1.0, 0.82, 0.60)),
    ):
        data = bpy.data.lights.new(name, 'AREA')
        data.energy = power * scale ** 2
        data.shape = 'DISK'
        data.size = size * scale
        data.color = color
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = target + Vector(offset) * scale
        obj.rotation_euler = (target - obj.location).to_track_quat('-Z', 'Y').to_euler()


def camera(scene, target, scale, angle):
    if scene.camera is None or scene.camera.name != 'Portrait camera':
        scene.camera = bpy.data.objects.new('Portrait camera', bpy.data.cameras.new('Portrait camera'))
        scene.collection.objects.link(scene.camera)
    cam = scene.camera
    angle = math.radians(angle)
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = scale
    cam.location = target + Vector((4 * math.sin(angle), -4 * math.cos(angle), 0.10)) * scale
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    return cam


def render(scene, path, size, samples):
    scene.cycles.samples = samples
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
