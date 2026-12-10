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
    base += (3.8*np.sin(4.5*azimuth + .3) + 2.1*np.sin(9.1*azimuth - .8))*np.exp(-(angle/1.30)**4)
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
    base = .0024 + .0150*crown + .0105*sides + .0022*back
    phase = wave_phase(az, polar)
    crest = (.5 + .5*np.cos(2*np.pi*phase))
    relief = .0165*settings['lift']*crest**1.2
    valley = np.exp(-(crest/.16)**2)
    part = .0060*np.exp(-((az + .63)/.105)**2)*np.exp(-((polar - .42*limit)/.55)**2)
    lobes = .0120*np.exp(-((polar - .30*limit)/.42)**2)*np.exp(-((az + .30)/.50)**2)
    lobes += .0075*np.exp(-((polar - .55*limit)/.50)**2)*np.exp(-((az - 1.10)/.55)**2)
    lobes += .0055*np.exp(-((polar - .60*limit)/.48)**2)*np.exp(-((az - 2.55)/.55)**2)
    lobes += .0170*np.exp(-((polar - .72*limit)/.34)**2)*np.exp(-((az + .28)/.34)**2)
    lobes += .0110*np.exp(-((polar - .78*limit)/.32)**2)*np.exp(-((az - .22)/.30)**2)
    lobes += .0090*np.exp(-((polar - .55*limit)/.40)**2)*np.exp(-((az + 1.25)/.42)**2)
    lobes += .0130*np.exp(-((polar - .62*limit)/.36)**2)*np.exp(-((np.abs(az) - 1.52)/.30)**2)
    rim = smooth((limit - polar)/.16 + .16)
    return np.maximum(base + (relief - .0035*valley - part + lobes)*rim - .0008, .0014)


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


LOCKS = (
    ([(-52, .97), (-40, .70), (-14, .40), (14, .30), (48, .48), (78, .80)], .046),
    ([(-30, 1.0), (-16, .68), (4, .42), (34, .44), (66, .70), (92, .95)], .048),
    ([(-8, 1.0), (8, .70), (32, .50), (62, .58), (88, .85)], .042),
    ([(18, 1.0), (40, .72), (66, .55), (94, .70)], .040),
    ([(45, 1.0), (66, .74), (90, .62), (115, .80)], .037),
    ([(75, .95), (92, .68), (112, .52), (132, .68), (150, .92)], .034),
    ([(120, 1.0), (135, .72), (152, .58), (172, .70), (186, .90)], .031),
)


def lock_ribbons(surface, center, settings, limit_function):
    verts, faces = [], []
    for controls, width in LOCKS:
        path = []
        for i in range(len(controls) - 1):
            a, b = controls[i], controls[i + 1]
            for step in range(7):
                t = step/7
                az = math.radians(a[0] + (b[0] - a[0])*t)
                polar = (a[1] + (b[1] - a[1])*t)*limit_function(az)
                path.append((az, polar))
        last = controls[-1]
        path.append((math.radians(last[0]), last[1]*limit_function(math.radians(last[0]))))
        points = []
        for i, (az, polar) in enumerate(path):
            vector = Vector(directions(np.array([az]), np.array([polar]))[0])
            hit = surface.tree.ray_cast(center, vector)[0]
            if hit is None:
                continue
            cap = float(thickness(np.array([az]), np.array([polar]),
                                  np.array([limit_function(az)]), settings)[0])
            points.append(np.array(hit) + np.array(vector)*(cap + .0055))
        if len(points) < 3:
            continue
        count = len(points)
        start = len(verts)
        sides = 9
        for i, point in enumerate(points):
            before, after = points[max(i - 1, 0)], points[min(i + 1, count - 1)]
            tangent = after - before
            tangent /= max(np.linalg.norm(tangent), 1e-9)
            radial = np.array(Vector(directions(np.array([path[i][0]]), np.array([path[i][1]]))[0]))
            across = np.cross(radial, tangent)
            across /= max(np.linalg.norm(across), 1e-9)
            s = i/(count - 1)
            taper = math.sin(math.pi*s)**.5
            w = width*.5*taper + .0012
            d = .0105*taper + .0015
            for k in range(sides):
                theta = math.tau*k/sides
                verts.append(tuple(point + across*(w*math.cos(theta)) + radial*(d*math.sin(theta))))
        for i in range(count - 1):
            a = start + i*sides
            for k in range(sides):
                nxt = (k + 1) % sides
                faces.append((a + k, a + nxt, a + sides + nxt, a + sides + k))
        faces.append(tuple(start + k for k in range(sides - 1, -1, -1)))
        end = start + (count - 1)*sides
        faces.append(tuple(end + k for k in range(sides)))
    return verts, faces


def fuse_clay(obj, target, material):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    obj.data.remesh_voxel_size = .0016
    obj.data.remesh_voxel_adaptivity = 0.0
    if bpy.ops.object.voxel_remesh() != {'FINISHED'}:
        raise RuntimeError('Could not fuse the clay hair')
    smooth_mesh = obj.modifiers.new('Polish clay joins', 'SMOOTH')
    smooth_mesh.factor = .42
    smooth_mesh.iterations = 4
    bpy.ops.object.modifier_apply(modifier=smooth_mesh.name)
    obj.data.calc_loop_triangles()
    if len(obj.data.loop_triangles) > target:
        decimate = obj.modifiers.new('Mobile hair mesh', 'DECIMATE')
        decimate.ratio = target/len(obj.data.loop_triangles)
        bpy.ops.object.modifier_apply(modifier=decimate.name)
    if not obj.data.materials:
        obj.data.materials.append(material)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True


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
    lock_verts, lock_faces = lock_ribbons(surface, center, settings,
                                          lambda a: float(edge_angle(np.array([a]))[0]))
    offset = len(verts)
    verts += lock_verts
    faces += [tuple(i + offset for i in face) for face in lock_faces]
    obj = mesh_object('Hair • continuous swept clay sculpt', verts, faces, [mat])
    fuse_clay(obj, 16_000, mat)
    uv = obj.data.uv_layers.new(name='Hair strands')
    position = coords(obj.data.vertices) - np.array(center)
    direction = position/np.maximum(np.linalg.norm(position, axis=1, keepdims=True), 1e-7)
    az_map = np.arctan2(direction[:, 0], -direction[:, 1])
    polar_map = np.arccos(np.clip(direction[:, 2], -1, 1))
    u = np.mod(wave_phase(az_map, polar_map), 1.0)
    v = polar_map/math.pi
    for polygon in obj.data.polygons:
        ids = list(polygon.vertices)
        for loop, i in zip(polygon.loop_indices, ids):
            uv.uv[loop].vector = (u[i], v[i])
    strand_normal(mat, 'Hair strands', 'Hair • carved strand normals', 512, freq=46, drift=1.5, strength=.72)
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
    pigments = np.array([.026, .021, .0175]) + silver[:, None]*np.array([.180, .182, .188])
    pigments *= (1 - .58*valleys)[:, None]
    roots = smooth((np.clip(polar_v/np.maximum(1e-6, np.interp(np.abs(az_v), np.array(HAIRLINE)[:, 0], np.deg2rad(np.array(HAIRLINE)[:, 1]))), 0, 1) - .55)/.45)
    pigments *= (1 - .22*roots)[:, None]
    vertex_color(obj, mat, pigments)
    weight(obj, rig, 'head')
    obj['sculpted_surface'] = 'One solid scalp cap with swept carved waves'
    return obj
