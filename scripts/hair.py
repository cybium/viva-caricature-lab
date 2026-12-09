"""Sculpt swept waves directly into one watertight mesh fitted to the skull."""

import math

import numpy as np
from mathutils import Vector

from mesh import catmull, material, mesh_object, vertex_color, weight
from sculpt import smooth


# Azimuth is measured from the forehead, polar angle from the crown.
# The center curves run across the scalp; the last five are softer temple/nape waves.
WAVES = (
    ([(47, 38), (31, 37), (9, 46), (-20, 52), (-53, 62), (-79, 79)], .143, .026),
    ([(56, 33), (38, 29), (10, 31), (-25, 32), (-60, 47), (-94, 73)], .141, .030),
    ([(63, 27), (26, 19), (-8, 14), (-53, 23), (-82, 38), (-109, 68)], .133, .031),
    ([(75, 18), (129, 11), (-141, 13), (-117, 25), (-111, 41), (-117, 73)], .14, .024),
    ([(82, 26), (98, 43), (126, 52), (173, 53), (-149, 58), (-136, 87)], .147, .018),
    ([(48, 42), (58, 49), (73, 58), (81, 66), (85, 78)], .135, .021),
    ([(65, 40), (81, 47), (92, 54), (97, 65), (94, 84)], .135, .019),
    ([(96, 55), (112, 73), (118, 86), (116, 102)], .160, .015),
    ([(-76, 64), (-90, 65), (-104, 75), (-106, 87)], .126, .017),
    ([(135, 76), (152, 83), (177, 94), (193, 99), (210, 103)], .149, .013),
)


def directions(a, p):
    return np.stack((np.sin(a)*np.sin(p), -np.cos(a)*np.sin(p), np.cos(p)), axis=-1)


def sweep_geometry(direction, settings):
    heights, offsets, along = [], [], []
    for controls, width, height in WAVES:
        angles = np.deg2rad(np.array(controls, dtype=float))
        angles[:, 0] = np.unwrap(angles[:, 0])
        path = np.array(catmull([(*p, 0) for p in angles], 4))
        curve = directions(path[:, 0], path[:, 1])
        nearest = np.argmax(direction @ curve.T, axis=1)
        fraction = nearest/(len(curve)-1)
        tangent = curve[np.minimum(nearest+1, len(curve)-1)] - curve[np.maximum(nearest-1, 0)]
        normal = np.cross(curve[nearest], tangent)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
        chord = np.linalg.norm(direction - curve[nearest], axis=1)
        offset = chord*np.sign(np.sum(normal*direction, axis=1))
        taper = .32 + .68*np.sin(np.pi*fraction)**.55
        heights.append(height*taper*np.exp(-.5*(chord/width)**2))
        offsets.append(offset)
        along.append(fraction)
    heights = np.array(heights)
    dominant = heights.argmax(axis=0)
    cells = np.arange(len(direction))
    offset = np.array(offsets)[dominant, cells]
    along = np.array(along)[dominant, cells]
    # Near-equal crests roll into a gentle joint without an interlocking tube seam.
    relief = np.sum(heights**5, axis=0)**.2
    groove = np.sin(offset*152 + 1.7*np.sin(9*along)) + .42*np.sin(offset*253 - 3*along)
    return settings['lift']*relief + .0008*groove, groove


def sculpted_hair(surface, rig, center, settings):
    cols, rows = 144, 38
    azimuth = np.linspace(-math.pi, math.pi, cols, endpoint=False)
    angle = np.abs(azimuth)
    front = np.maximum(0, np.cos(azimuth))
    back = np.maximum(0, -np.cos(azimuth))
    recession = np.exp(-((angle-.90)/.24)**2)
    sideburn = np.exp(-((angle-1.38)/.14)**2)
    hairline = np.deg2rad(82 - 29*front**.66 + 43*back**.74 - 9*recession + 9*sideburn
                         - 3*np.sin(azimuth*2))
    fraction = np.arange(1, rows+1)[:, None]/rows
    polar = fraction*hairline[None, :]
    az = np.broadcast_to(azimuth, polar.shape)
    array = directions(az, polar).reshape((-1, 3))
    relief, grain = sweep_geometry(array, settings)
    edge = np.broadcast_to(fraction, polar.shape).ravel()
    taper = smooth((1.005-edge)/.12)
    sides = (np.exp(-((angle-1.35)/.55)**2)*np.sin(polar)**2).ravel()
    lift = (.0068 + .006*sides + relief)*taper - .0012
    verts = []
    root = surface.tree.ray_cast(center, Vector((0, 0, 1)))[0]
    verts.append(root + Vector((0, 0, .022)))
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
    streak = smooth((grain+.25)/1.45)*(.22+.55*salt.ravel())
    pigments = np.array([.016, .012, .010]) + (
        .10*salt.ravel() + .105*streak*settings['silver']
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
