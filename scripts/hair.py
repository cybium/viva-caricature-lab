"""One solid swept clay hair volume: smooth scalp cap with broad carved waves."""

import math

import bpy
import numpy as np
from mathutils import Vector

from mesh import coords, material, mesh_object, recalculate, vertex_color, weight
from sculpt import smooth


# Hairline measured as polar angle from the crown, azimuth 0 at the forehead.
# The centre dips into a soft widow's peak, the temples recede, the sides stay
# above the ears and the nape reaches the collar.
HAIRLINE = (
    (0.00, 46.5), (0.35, 45.0), (0.65, 43.0), (0.90, 44.0), (1.15, 48.0),
    (1.35, 53.0), (1.50, 56.0), (1.62, 53.0), (1.78, 58.0), (2.05, 70.0),
    (2.35, 88.0), (2.65, 101.0), (2.90, 110.0), (3.1416, 114.0),
)


def directions(a, p):
    return np.stack((np.sin(a)*np.sin(p), -np.cos(a)*np.sin(p), np.cos(p)), axis=-1)


def edge_angle(azimuth):
    angle = np.abs(azimuth)
    table = np.array(HAIRLINE)
    base = np.interp(angle, table[:, 0], table[:, 1])
    part = 3.0*np.exp(-((azimuth + .58)/.24)**2)
    return np.deg2rad(base + part)


def wave_phase(az, polar):
    """2-pi periodic sweep so the crests wrap without a seam at the nape."""
    return (polar/.158 + .60*np.sin(az + .45) + .26*np.sin(2*az - .75)
            + .34*np.sin(3*polar + .4) + .12*np.sin(5*az + 1.9))


def thickness(az, polar, limit, settings):
    t = np.clip(polar/np.maximum(limit, 1e-6), 0, 1)
    crown = 1 - smooth((t - .18)/.82)
    sides = np.exp(-((np.abs(az) - 1.52)/.52)**2)*np.sin(polar)**2
    back = np.exp(-((np.abs(az) - 2.75)/.55)**2)*np.sin(polar)**2
    base = .0042 + .0135*crown + .0060*sides + .0030*back
    phase = wave_phase(az, polar)
    crest = (.5 + .5*np.cos(2*np.pi*phase))**1.55
    relief = .0092*crest*settings['lift']
    # Two broad lobes give the silhouette its swept, hand-shaped volume.
    lobes = .0060*np.exp(-((polar - .30*limit)/.55)**2)*np.exp(-((az + .55)/.55)**2)
    lobes += .0045*np.exp(-((polar - .55*limit)/.55)**2)*np.exp(-((az - 1.15)/.60)**2)
    grooves = .00055*np.sin(26*(az + .8*polar) + 2.2*phase)
    rim = smooth((limit - polar)/.20 + .25)
    return base + (relief + lobes + grooves*crest)*rim - .0008


def filtered_scalp(surface, center, az, polar):
    """Ray-cast the scalp, then remove ear/face spikes with a wrapped median."""
    grid = directions(az, polar)
    rows, cols, _ = grid.shape
    offsets = np.empty_like(grid)
    for r in range(rows):
        for c in range(cols):
            hit = surface.tree.ray_cast(center, Vector(grid[r, c]))[0]
            if hit is None:
                raise RuntimeError(f'Scalp ray missed {tuple(grid[r, c])}')
            offsets[r, c] = np.array(hit) - np.array(center)
    radius = np.linalg.norm(offsets, axis=2)
    for r in range(rows):
        row = radius[r]
        padded = np.concatenate((row[-13:], row, row[:13]))
        median = np.array([np.median(padded[i:i + 27]) for i in range(cols)])
        spike = np.abs(row - median) > .006
        radius[r] = np.where(spike, median, row)
    unit = offsets/np.maximum(np.linalg.norm(offsets, axis=2, keepdims=True), 1e-9)
    return unit*radius[:, :, None]


def sculpted_hair(surface, rig, center, settings):
    cols, rows = 168, 42
    azimuth = np.linspace(-math.pi, math.pi, cols, endpoint=False)
    limit = edge_angle(azimuth)
    fraction = np.arange(1, rows + 1)[:, None]/rows
    polar = fraction*limit[None, :]
    az = np.broadcast_to(azimuth, polar.shape)
    scalp = filtered_scalp(surface, center, az, polar)
    lift = thickness(az, polar, np.broadcast_to(limit, polar.shape), settings)
    unit = scalp/np.maximum(np.linalg.norm(scalp, axis=2, keepdims=True), 1e-9)
    outer = np.array(center) + scalp + unit*lift[:, :, None]
    top = outer[0].mean(axis=0)
    top += (top - np.array(center))/np.linalg.norm(top - np.array(center))*.006
    verts = [top]
    verts += [tuple(p) for p in outer.reshape((-1, 3))]
    inner = np.array(center) + np.array((0, 0, .004))
    verts.append(tuple(inner))
    faces = []
    for j in range(cols):
        k = (j + 1) % cols
        faces.append((0, 1 + j, 1 + k))
        for row in range(rows - 1):
            i = 1 + row*cols
            faces.append((i + j, i + cols + j, i + cols + k, i + k))
        last = 1 + (rows - 1)*cols
        faces.append((last + k, last + j, len(verts) - 1))
    mat, shader = material('Hair • salt-and-pepper clay', [.020, .017, .015], .63)
    shader.inputs['Specular IOR Level'].default_value = .22
    obj = mesh_object('Hair • continuous swept clay sculpt', verts, faces, [mat])
    recalculate(obj)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    position = coords(obj.data.vertices) - np.array(center)
    direction = position/np.maximum(np.linalg.norm(position, axis=1, keepdims=True), 1e-7)
    az_v = np.arctan2(direction[:, 0], -direction[:, 1])
    polar_v = np.arccos(np.clip(direction[:, 2], -1, 1))
    phase = wave_phase(az_v, polar_v)
    crest = .5 + .5*np.cos(2*np.pi*phase)
    blotch = (.5 + .5*np.sin(3.1*az_v + 2.2*polar_v + 1.1))
    blotch *= (.5 + .5*np.sin(1.7*az_v - 3.3*polar_v + .3))
    temples = np.exp(-((np.abs(az_v) - 1.42)/.46)**2)*np.sin(polar_v)**1.5
    streak = crest**2.4
    silver = settings['silver']*(.34*streak + .50*blotch**1.4 + .55*temples)
    silver += .10*np.sin(63*az_v + 41*polar_v)**2
    silver = np.clip(silver, 0, 1.05)
    pigments = np.array([.021, .017, .014]) + silver[:, None]*np.array([.150, .151, .156])
    vertex_color(obj, mat, pigments)
    weight(obj, rig, 'head')
    obj['sculpted_surface'] = 'One solid scalp cap with swept carved waves'
    return obj
