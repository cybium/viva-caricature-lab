"""Sculpt swept waves directly into one watertight mesh fitted to the skull."""

import math

import bpy
import numpy as np
from mathutils import Vector

from mesh import Shells, catmull, coords, material, mesh_object, vertex_color, weight
from sculpt import smooth


# Azimuth is measured from the forehead, polar angle from the crown.
# The center curves run across the scalp; the last five are softer temple/nape waves.
WAVES = (
    ([(46, 41), (27, 34), (6, 38), (-18, 51), (-42, 55), (-58, 55), (-74, 69)], .108, .036),
    ([(55, 31), (38, 21), (11, 23), (-19, 33), (-44, 41), (-62, 40), (-89, 62)], .109, .040),
    ([(65, 23), (45, 13), (8, 8), (-42, 14), (-69, 27), (-86, 37), (-104, 60)], .110, .035),
    ([(81, 18), (125, 15), (170, 14), (220, 24), (242, 38), (238, 67)], .119, .028),
    ([(87, 27), (109, 42), (133, 51), (170, 50), (207, 57), (226, 84)], .124, .022),
    ([(47, 43), (60, 43), (67, 54), (65, 63), (79, 73)], .111, .027),
    ([(63, 32), (78, 39), (86, 49), (84, 56), (93, 65)], .101, .023),
    ([(102, 53), (112, 65), (122, 81), (120, 101)], .129, .019),
    ([(-75, 61), (-88, 62), (-97, 67), (-107, 81)], .112, .020),
    ([(135, 76), (152, 83), (177, 94), (193, 99), (210, 103)], .149, .013),
)

QUIFFS = (
    ([(38, 35), (26, 35), (8, 45), (-18, 49), (-38, 44), (-49, 38)], .0155, .0105),
    ([(47, 26), (30, 23), (12, 28), (-18, 33), (-38, 31), (-54, 25)], .0165, .0115),
    ([(61, 18), (40, 10), (6, 10), (-26, 18), (-54, 22), (-65, 16)], .015, .0115),
    ([(58, 37), (63, 43), (62, 55), (52, 58), (47, 50)], .013, .0095),
    ([(-63, 42), (-81, 47), (-88, 56), (-79, 64), (-72, 56)], .013, .010),
)


def directions(a, p):
    return np.stack((np.sin(a)*np.sin(p), -np.cos(a)*np.sin(p), np.cos(p)), axis=-1)


def sweep_geometry(direction, settings):
    heights, offsets, along = [], [], []
    for controls, width, height in WAVES:
        angles = np.deg2rad(np.array(controls, dtype=float))
        angles[:, 0] = np.unwrap(angles[:, 0])
        path = np.array(catmull([(*p, 0) for p in angles], 6))
        curve = directions(path[:, 0], path[:, 1])
        start, step = curve[:-1], np.diff(curve, axis=0)
        span_sq = np.sum(step*step, axis=1)
        projection = direction @ step.T - np.sum(start*step, axis=1)
        t = np.clip(projection / np.maximum(span_sq, 1e-9), 0, 1)
        distance_sq = 2 - 2*(direction @ start.T) - 2*t*projection + t*t*span_sq
        nearest = np.argmin(distance_sq, axis=1)
        segment_t = t[np.arange(len(direction)), nearest]
        fraction = (nearest+segment_t)/(len(curve)-1)
        hit = start[nearest] + segment_t[:, None]*step[nearest]
        normal = np.cross(hit, step[nearest])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
        chord = np.linalg.norm(direction-hit, axis=1)
        offset = chord*np.sign(np.sum(normal*direction, axis=1))
        taper = .32 + .68*np.sin(np.pi*fraction)**.55
        heights.append(height*taper*np.exp(-.5*(chord/width)**2))
        offsets.append(offset)
        along.append(fraction)
    heights = np.array(heights)
    weights = heights**7
    relief = np.sum(weights, axis=0)**(1/7)
    offset, along = np.array(offsets), np.array(along)
    grain = np.sin(offset*142 + .80*np.sin(8*along)) + .35*np.sin(offset*222 - 2*along)
    groove = np.sum(weights*grain, axis=0)/np.maximum(np.sum(weights, axis=0), 1e-30)
    return settings['lift']*relief, groove


def edge_angle(azimuth):
    angle = np.abs(azimuth)
    front = np.maximum(0, np.cos(azimuth))
    back = np.maximum(0, -np.cos(azimuth))
    recession = np.exp(-((angle-.78)/.22)**2)
    sideburn = np.exp(-((angle-1.10)/.17)**2)
    ear_notch = np.exp(-((angle-1.69)/.27)**2)
    front_sweep = 8*np.exp(-((azimuth+.41)/.31)**2) - 7*np.exp(-((azimuth-.25)/.24)**2)
    return np.deg2rad(83 - 30*front**.65 + 41*back**.74 - 5*recession
                      + 8*sideburn - 17*ear_notch + front_sweep)


def scalp_offset(azimuth, polar, direction, settings):
    taper = smooth((1.013-polar/edge_angle(azimuth))/.084)
    relief, _ = sweep_geometry(direction, settings)
    sides = np.exp(-((np.abs(azimuth)-1.35)/.55)**2)*np.sin(polar)**2
    return (.0055 + .007*sides + relief*.81)*taper - .0011


def fuse_clay(obj, target):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    obj.data.remesh_voxel_size = .00155
    obj.data.remesh_voxel_adaptivity = 0.0
    if bpy.ops.object.voxel_remesh() != {'FINISHED'}:
        raise RuntimeError('Could not fuse the clay hair')
    smooth_mesh = obj.modifiers.new('Polish clay joins', 'SMOOTH')
    smooth_mesh.factor = .72
    smooth_mesh.iterations = 11
    bpy.ops.object.modifier_apply(modifier=smooth_mesh.name)
    obj.data.calc_loop_triangles()
    if len(obj.data.loop_triangles) > target:
        decimate = obj.modifiers.new('Mobile hair mesh', 'DECIMATE')
        decimate.ratio = target/len(obj.data.loop_triangles)
        bpy.ops.object.modifier_apply(modifier=decimate.name)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    neighbors = [[] for _ in obj.data.vertices]
    for edge in obj.data.edges:
        a, b = edge.vertices
        neighbors[a].append(b)
        neighbors[b].append(a)
    pending, visited = [0], {0}
    while pending:
        for other in neighbors[pending.pop()]:
            if other not in visited:
                visited.add(other)
                pending.append(other)
    if len(visited) != len(neighbors):
        raise RuntimeError('The sculpted hair has a detached island')


def sculpted_hair(surface, rig, center, settings):
    cols, rows = 136, 34
    azimuth = np.linspace(-math.pi, math.pi, cols, endpoint=False)
    hairline = edge_angle(azimuth)
    fraction = np.arange(1, rows+1)[:, None]/rows
    polar = fraction*hairline[None, :]
    az = np.broadcast_to(azimuth, polar.shape)
    array = directions(az, polar).reshape((-1, 3))
    lift = scalp_offset(az.ravel(), polar.ravel(), array, settings)
    root = surface.tree.ray_cast(center, Vector((0, 0, 1)))[0]
    verts = [root + Vector((0, 0, .024))]
    for xyz, distance in zip(array, lift):
        direction = Vector(xyz)
        loc = surface.tree.ray_cast(center, direction)[0]
        if loc is None:
            raise RuntimeError(f'Scalp ray missed {tuple(xyz)}')
        verts.append(loc + direction*float(distance))
    verts.append(center)
    inner = len(verts)-1
    faces = []
    for j in range(cols):
        k = (j+1) % cols
        faces.append((0, 1+j, 1+k))
        for row in range(rows-1):
            i = 1+row*cols
            faces.append((i+j, i+cols+j, i+cols+k, i+k))
        last = 1+(rows-1)*cols
        faces.append((last+k, last+j, inner))

    quiff = Shells()
    for controls, width, depth in QUIFFS:
        path = np.array(catmull([(*p, 0) for p in controls], 6))
        az, phi = np.deg2rad(path[:, :2]).T
        phi = np.minimum(phi, .89*edge_angle(az))
        vectors = directions(az, phi)
        relief = scalp_offset(az, phi, vectors, settings)
        t = np.linspace(0, 1, len(vectors))
        taper = .08 + .92*np.sin(np.pi*t)**.65
        points = []
        for xyz, raised, width_fraction in zip(vectors, relief, taper):
            d = Vector(xyz)
            loc = surface.tree.ray_cast(center, d)[0]
            points.append(loc + d*float(raised - .005 + .006*width_fraction))
        quiff.tube(points, width*taper, depth*taper, axis=vectors[len(vectors)//2],
                   sides=18)
    first = len(verts)
    verts.extend(quiff.verts)
    faces.extend(tuple(i+first for i in face) for face in quiff.faces)
    mat, shader = material('Hair • sculpted charcoal and silver', [.046, .039, .036], .61)
    shader.inputs['Specular IOR Level'].default_value = .23
    obj = mesh_object('Hair • continuous swept clay sculpt', verts, faces, [mat])
    fuse_clay(obj, 12_000)
    if not obj.data.materials:
        obj.data.materials.append(mat)
    position = coords(obj.data.vertices) - np.array(center)
    direction = position/np.maximum(np.linalg.norm(position, axis=1, keepdims=True), 1e-7)
    az = np.arctan2(direction[:, 0], -direction[:, 1])
    polar = np.arccos(np.clip(direction[:, 2], -1, 1))
    salt = np.exp(-((np.abs(az)-1.40)/.52)**2)*np.sin(polar)**2
    sweep = 44*polar - 4*az + 3.3*np.sin(az+.30) + 1.55*np.sin(az*2-1.7*polar)
    streak = (.5+.5*np.sin(sweep))**2.6
    pigments = np.array([.023, .016, .013]) + (
        .053*salt + .052*streak*(.48+.52*salt)*settings['silver']
    )[:, None]*np.array([.84, .86, .90])
    vertex_color(obj, mat, pigments)
    obj['sculpted_surface'] = 'One closed scalp mesh with carved waves'
    weight(obj, rig, 'head')
    return obj
