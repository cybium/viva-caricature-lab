"""One solid swept clay hair volume: smooth scalp cap with broad carved waves."""

import math

import bpy
import numpy as np
from mathutils import Vector

from mesh import coords, material, mesh_object, recalculate, vertex_color, weight
from sculpt import smooth
from clay import strand_normal


# Hairline measured as polar angle from the crown, azimuth 0 at the forehead.
# The centre dips into a soft widow's peak, the temples recede, the sides stay
# above the ears and the nape reaches the collar.
HAIRLINE = (
    (0.00, 49.0), (0.35, 47.0), (0.65, 42.5), (0.90, 43.5), (1.15, 46.5),
    (1.35, 51.0), (1.50, 52.0), (1.62, 50.0), (1.78, 55.0), (2.05, 68.0),
    (2.35, 88.0), (2.65, 101.0), (2.90, 110.0), (3.1416, 114.0),
)


def directions(a, p):
    return np.stack((np.sin(a)*np.sin(p), -np.cos(a)*np.sin(p), np.cos(p)), axis=-1)


def edge_angle(azimuth):
    angle = np.abs(azimuth)
    table = np.array(HAIRLINE)
    base = np.interp(angle, table[:, 0], table[:, 1])
    base += (4.2*np.sin(4.5*azimuth + .3) + 2.4*np.sin(9.1*azimuth - .8))*np.exp(-(angle/1.30)**4)
    base += 4.2*np.exp(-((azimuth + .32)/.42)**2) - 1.6*np.exp(-((azimuth - .55)/.40)**2)
    part = 3.0*np.exp(-((azimuth + .58)/.24)**2)
    return np.deg2rad(base + part)


def wave_phase(az, polar):
    """Six integer locks around the head, tilted and wobbled by hand."""
    return (6.0*az/(2*math.pi) + .46*polar + .34*np.sin(3*az + 1.0)
            + .19*np.sin(5*az - .4) + .12*np.sin(2*az + 4.1*polar))


def thickness(az, polar, limit, settings):
    t = np.clip(polar/np.maximum(limit, 1e-6), 0, 1)
    crown = 1 - smooth((t - .20)/.80)
    sides = np.exp(-((np.abs(az) - 1.50)/.52)**2)*np.sin(polar)**2
    back = np.exp(-((np.abs(az) - 2.80)/.52)**2)*np.sin(polar)**2
    base = .0024 + .0140*crown + .0105*sides + .0022*back
    phase = wave_phase(az, polar)
    crest = (.5 + .5*np.cos(2*np.pi*phase))
    relief = .0195*settings['lift']*crest**1.15
    valley = np.exp(-(crest/.16)**2)
    part = .0060*np.exp(-((az + .63)/.105)**2)*np.exp(-((polar - .42*limit)/.55)**2)
    lobes = .0090*np.exp(-((polar - .30*limit)/.42)**2)*np.exp(-((az + .30)/.50)**2)
    lobes += .0065*np.exp(-((polar - .55*limit)/.50)**2)*np.exp(-((az - 1.10)/.55)**2)
    lobes += .0045*np.exp(-((polar - .60*limit)/.48)**2)*np.exp(-((az - 2.55)/.55)**2)
    lobes += .0140*np.exp(-((polar - .72*limit)/.34)**2)*np.exp(-((az + .28)/.34)**2)
    lobes += .0090*np.exp(-((polar - .78*limit)/.32)**2)*np.exp(-((az - .22)/.30)**2)
    lobes += .0070*np.exp(-((polar - .55*limit)/.40)**2)*np.exp(-((az + 1.25)/.42)**2)
    lobes += .0120*np.exp(-((polar - .62*limit)/.36)**2)*np.exp(-((np.abs(az) - 1.52)/.30)**2)
    rim = smooth((limit - polar)/.16 + .16)
    return np.maximum(base + (relief - .0055*valley - part + lobes)*rim - .0008, .0014)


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
    mat, shader = material('Hair • salt-and-pepper clay', [.020, .017, .015], .74)
    shader.inputs['Specular IOR Level'].default_value = .11
    obj = mesh_object('Hair • continuous swept clay sculpt', verts, faces, [mat])
    recalculate(obj)
    uv = obj.data.uv_layers.new(name='Hair strands')
    position = coords(obj.data.vertices) - np.array(center)
    direction = position/np.maximum(np.linalg.norm(position, axis=1, keepdims=True), 1e-7)
    az_map = np.arctan2(direction[:, 0], -direction[:, 1])
    polar_map = np.arccos(np.clip(direction[:, 2], -1, 1))
    u = (az_map + math.pi)/(2*math.pi)
    v = polar_map/math.pi
    for polygon in obj.data.polygons:
        ids = list(polygon.vertices)
        seam = max(u[ids]) - min(u[ids]) > .5
        for loop, i in zip(polygon.loop_indices, ids):
            uv.uv[loop].vector = (u[i] + int(seam and u[i] < .5), v[i])
    strand_normal(mat, 'Hair strands', 'Hair • carved strand normals', 512, freq=30, drift=1.0, strength=.45)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    position = coords(obj.data.vertices) - np.array(center)
    direction = position/np.maximum(np.linalg.norm(position, axis=1, keepdims=True), 1e-7)
    az_v = np.arctan2(direction[:, 0], -direction[:, 1])
    polar_v = np.arccos(np.clip(direction[:, 2], -1, 1))
    phase = wave_phase(az_v, polar_v)
    crest = .5 + .5*np.cos(2*np.pi*phase)
    blotch = (.5 + .5*np.sin(2.2*az_v + 1.7*polar_v + 1.1))*(.5 + .5*np.sin(3.1*az_v - 2.3*polar_v + .3))
    temples = np.exp(-((np.abs(az_v) - 1.38)/.44)**2)*np.sin(polar_v)**1.4
    streak = .5 + .5*np.sin(2*np.pi*phase*2.6 + 1.3*np.sin(2.7*az_v + .5) + 1.7*polar_v)
    silver = settings['silver']*(.62*blotch**1.10 + .62*temples + .46*streak*(.38 + .62*blotch))
    silver = np.clip(silver, 0, 1.08)
    valleys = np.exp(-(crest/0.13)**2)
    pigments = np.array([.022, .0175, .014]) + silver[:, None]*np.array([.170, .172, .178])
    pigments *= (1 - .58*valleys)[:, None]
    roots = smooth((np.clip(polar_v/np.maximum(1e-6, np.interp(np.abs(az_v), np.array(HAIRLINE)[:, 0], np.deg2rad(np.array(HAIRLINE)[:, 1]))), 0, 1) - .55)/.45)
    pigments *= (1 - .22*roots)[:, None]
    vertex_color(obj, mat, pigments)
    weight(obj, rig, 'head')
    obj['sculpted_surface'] = 'One solid scalp cap with swept carved waves'
    return obj
