"""Sculpt swept waves directly into one watertight mesh fitted to the skull."""

import math

import numpy as np
from mathutils import Vector

from mesh import catmull, material, mesh_object, vertex_color, weight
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
    return settings['lift']*relief + .00044*groove, groove


def sculpted_hair(surface, rig, center, settings):
    cols, rows = 144, 38
    azimuth = np.linspace(-math.pi, math.pi, cols, endpoint=False)
    angle = np.abs(azimuth)
    front = np.maximum(0, np.cos(azimuth))
    back = np.maximum(0, -np.cos(azimuth))
    recession = np.exp(-((angle-.78)/.22)**2)
    sideburn = np.exp(-((angle-1.10)/.17)**2)
    ear_notch = np.exp(-((angle-1.69)/.27)**2)
    front_sweep = 8*np.exp(-((azimuth+.41)/.31)**2) - 7*np.exp(-((azimuth-.25)/.24)**2)
    hairline = np.deg2rad(83 - 30*front**.65 + 41*back**.74 - 5*recession
                         + 8*sideburn - 17*ear_notch + front_sweep)
    fraction = np.arange(1, rows+1)[:, None]/rows
    polar = fraction*hairline[None, :]
    az = np.broadcast_to(azimuth, polar.shape)
    array = directions(az, polar).reshape((-1, 3))
    relief, grain = sweep_geometry(array, settings)
    edge = np.broadcast_to(fraction, polar.shape).ravel()
    taper = smooth((1.013-edge)/.084)
    sides = (np.exp(-((angle-1.35)/.55)**2)*np.sin(polar)**2).ravel()
    lift = (.006 + .007*sides + relief)*taper - .0013
    verts = []
    root = surface.tree.ray_cast(center, Vector((0, 0, 1)))[0]
    verts.append(root + Vector((0, 0, .025)))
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
    salt = np.exp(-((angle-1.40)/.52)**2)[None, :]*np.sin(polar)**2
    streak = smooth((grain+.05)/1.25)*(.40+.58*salt.ravel())
    pigments = np.array([.016, .012, .010]) + (
        .073*salt.ravel() + .126*streak*settings['silver']
    )[:, None]*np.array([.85, .83, .81])
    pigments *= (.62 + .38*taper[:, None])
    colors = np.vstack(([.030, .023, .019], pigments, [.02, .014, .012]))
    mat, shader = material('Hair • sculpted charcoal and silver', [.046, .039, .036], .61)
    shader.inputs['Specular IOR Level'].default_value = .23
    obj = mesh_object('Hair • continuous swept clay sculpt', verts, faces, [mat])
    vertex_color(obj, mat, colors)
    obj['sculpted_surface'] = 'One closed scalp mesh with carved waves'
    weight(obj, rig, 'head')
    return obj
