"""Opaque, skinned accessory meshes fitted to the sculpted face."""

import math

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from clay import hair_grooves
from mesh import Shells, catmull, coords, material, mesh_object, set_coords, transformed, vertex_color, weight
from sculpt import smooth


class Surface:
    def __init__(self, obj):
        self.obj = obj
        self.points = transformed(coords(obj.data.vertices), obj.matrix_world)
        obj.data.calc_loop_triangles()
        self.triangles = [tuple(t.vertices) for t in obj.data.loop_triangles]
        self.tree = BVHTree.FromPolygons(self.points, self.triangles, all_triangles=True)

    def front(self, x, z):
        location, _, index, _ = self.tree.ray_cast(Vector((x, -1, z)), Vector((0, 1, 0)))
        if location is None:
            raise ValueError(f'Surface attachment missed x={x:.4f}, z={z:.4f}')
        return self.attachment(location, index)

    def nearest(self, point):
        location, _, index, _ = self.tree.find_nearest(point)
        return self.attachment(location, index)

    def attachment(self, location, index):
        a, b, c = self.points[list(self.triangles[index])]
        ab, ac = b - a, c - a
        d = np.array(location) - a
        cross = np.cross(ab, ac)
        area_sq = np.dot(cross, cross)
        if area_sq < 1e-24:
            return location, self.triangles[index], (1/3, 1/3, 1/3)
        inv = 1 / area_sq
        v = np.dot(np.cross(d, ac), cross) * inv
        w = np.dot(np.cross(ab, d), cross) * inv
        return location, self.triangles[index], (1 - v - w, v, w)

    def anchor_keys(self, obj, anchors, choose, project_on=None):
        body_keys = self.obj.data.shape_keys
        body_world = self.obj.matrix_world
        face_rest = coords(body_keys.reference_key.data)
        attachments = np.array([anchor[0] for anchor in anchors])
        barycentric = np.array([anchor[1] for anchor in anchors])
        rest = coords(obj.data.vertices)
        if project_on is not None:
            clearance = np.array([point[1] - project_on.front(point[0], point[2])[0].y for point in rest])
            target_keys = project_on.obj.data.shape_keys.key_blocks
        obj.shape_key_add(name='Basis', from_mix=False)
        for source in body_keys.key_blocks:
            if not choose(source.name):
                continue
            delta = (coords(source.data) - face_rest) @ np.array(body_world)[:3, :3].T
            velocity = np.einsum('ijk,ij->ik', delta[attachments], barycentric)
            if np.max(np.abs(velocity)) < 1e-7:
                continue
            key = obj.shape_key_add(name=source.name, from_mix=False)
            posed = rest + velocity
            if project_on is not None and source.name in target_keys:
                target = transformed(coords(target_keys[source.name].data), project_on.obj.matrix_world)
                tree = BVHTree.FromPolygons(target, project_on.triangles, all_triangles=True)
                for i, (x, _, z) in enumerate(posed):
                    hit = tree.ray_cast(Vector((x, -1, z)), Vector((0, 1, 0)))[0]
                    if hit:
                        posed[i, 1] = hit.y + clearance[i]
            set_coords(key.data, posed)
            key.slider_max = 2.0
            key.value = 0.0


def hair_patch(shell, anchors, pigments, skin, driver, sections, peak, is_brow):
    """Continuous face-conforming front sheet with a closed, buried underside."""
    rows = 7
    cols = len(sections)
    first = len(shell.verts)
    count = rows*cols
    for behind in (False, True):
        for i, (x, center, half_height) in enumerate(sections):
            t = i/(cols-1)
            for j in range(rows):
                v = j/(rows-1)
                z = center + (2*v-1)*half_height
                location, ids, fractions = skin.front(x, z)
                rim = math.sin(math.pi*v)**.64
                end = math.sin(math.pi*t)**.6
                if is_brow:
                    _, ids, fractions = driver.nearest(location + Vector((0, 0, -.010)))
                relief = peak*rim*(.15+.85*end)
                striation = .00028*rim*math.sin(t*126 + v*8)
                location.y += .0008 if behind else -(.00065 + relief + striation)
                shell.tube_uv[len(shell.verts)] = (.48*v + .41*t, t)
                shell.verts.append(location)
                anchors.append((ids, fractions))
                salt = .5+.5*math.sin(115*t + 18*v + 2*math.sin(28*t))
                dose = (.54 if not is_brow else .17)*salt + .25*abs(2*t-1)
                pigments.append(np.array([.016, .010, .007]) + dose*np.array([.047, .040, .035]))
    for i in range(cols-1):
        for j in range(rows-1):
            p = first + i*rows+j
            face = (p, p+rows, p+rows+1, p+1)
            shell.face(face)
            shell.face(tuple(k+count for k in reversed(face)))
    boundary = ([first+j for j in range(rows)] +
                [first+i*rows+rows-1 for i in range(1, cols)] +
                [first+(cols-1)*rows+j for j in range(rows-2, -1, -1)] +
                [first+i*rows for i in range(cols-2, 0, -1)])
    for a, b in zip(boundary, boundary[1:] + boundary[:1]):
        shell.face((a, b, b+count, a+count))


def face_hair(surface, brow_proxy, rig, eye, lip_z, settings):
    moustache, anchor, colors = Shells(), [], []
    sections = []
    for t in np.linspace(-1, 1, 53):
        a = abs(t)
        center = settings['moustache_center'] + .004*math.exp(-((a-.32)/.29)**2) - .014*a**2.4
        height = settings['moustache_height']*(.8+.2*math.sin(math.pi*a))
        height *= 1-float(smooth((a-.61)/.42))
        grain = .00045*math.sin(94*t) + .00022*math.cos(149*t)
        sections.append((t*settings['moustache_span'], lip_z + center + grain, height+.00042))
    hair_patch(moustache, anchor, colors, surface, surface, sections, .0055, False)
    m = painted_hair(moustache, 'Moustache', colors)
    surface.anchor_keys(m, anchor,
                        lambda n: n.startswith(('fu_mouth', 'fu_noseSneer', 'fu_cheek', 'fu_jaw', 'viseme_')))
    weight(m, rig, 'head')
    yield m

    brows, anchor, colors = Shells(), [], []
    for sign in (-1, 1):
        controls = [(0.014, .018), (.026, .026), (.039, .028), (.054, .024), (.073, .014)]
        path = catmull([(sign*x, 0, eye.z+z) for x, z in controls], 7)
        sections = []
        for i, p in enumerate(path):
            t = i/(len(path)-1)
            height = settings['brow_height']*math.sin(math.pi*(.10 + .90*t))**.65
            sections.append((p.x, p.z + sign*.0008 + .00048*math.sin(49*t), height+.0003))
        if sign < 0:
            sections.reverse()
        hair_patch(brows, anchor, colors, surface, brow_proxy, sections, .0037, True)
    b = painted_hair(brows, 'Eyebrows', colors)
    brow_proxy.anchor_keys(b, anchor,
                           lambda n: n.startswith(('fu_brow', 'fu_eyeWide', 'fu_eyeSquint')),
                           project_on=surface)
    weight(b, rig, 'head')
    yield b


def glasses(surface, rig, eye, ear):
    rim = material('Spectacles • dark bronze', (0.040, 0.024, 0.017), 0.27, 0.68)[0]
    hardware = material('Spectacles • bronze hinges', (0.19, 0.105, 0.050), 0.26, 0.78)[0]
    shell = Shells()
    # Shape is traced clockwise in front elevation; y curves back at the temples.
    outline = [(-1, .72), (-.83, .98), (.79, .98), (1, .68), (.94, -.55),
               (.74, -.94), (-.72, -.96), (-.94, -.65)]
    half_width, half_height = eye.x * 0.76, 0.0105
    center_z = eye.z - 0.022
    inside_x = eye.x - half_width
    bridge_z = center_z + half_height*0.73
    bridge_y = surface.front(0, bridge_z)[0].y - 0.0045
    inside_y = min(bridge_y + 0.005, surface.front(inside_x, bridge_z)[0].y - 0.006)
    outer_x = eye.x + half_width
    outer_y = min(inside_y + 0.016, surface.front(outer_x, center_z)[0].y - 0.006)

    def ring_point(x, z, sign=1):
        y = inside_y + (outer_y - inside_y) * (x + 1) / 2 - 0.0009*z
        return (sign*(eye.x + x*half_width), y, center_z + z*half_height + x*0.002)

    nodes = [ring_point(x, z) for x, z in outline]
    samples = catmull(nodes[-1:] + nodes + nodes[:2], 4)[4:(len(nodes)+1)*4]
    shift = max(0, max(p.y - surface.front(p.x, p.z)[0].y + .0043 for p in samples))
    inside_y -= shift
    outer_y -= shift
    bridge_y = min(bridge_y, inside_y - .0015)
    for sign in (-1, 1):
        nodes = [ring_point(x, z, sign) for x, z in outline]
        ring = catmull(nodes[-1:] + nodes + nodes[:2], 4)[4:(len(nodes)+1)*4]
        shell.tube(ring, [0.00112]*len(ring), [0.001]*len(ring), sides=8, closed=True)
        hinge_start = Vector(ring_point(0.97, 0.66, sign))
        hinge_end = hinge_start + Vector((sign*0.0055, 0.0055, 0.0005))
        shell.tube([hinge_start, hinge_end], [0.00175, 0.00150], sides=8, material=1)
        e = Vector((sign*ear.x*1.00, ear.y + 0.008, ear.z + 0.018))
        arm = catmull([hinge_end, (sign*(outer_x + 0.011), outer_y + 0.028, hinge_end.z),
                       e, e + Vector((0, 0.015, -0.009))], 5)
        for pos in arm[3:-3]:
            temple = surface.tree.ray_cast(Vector((sign, pos.y, pos.z)), Vector((-sign, 0, 0)))[0]
            if temple:
                pos.x = sign*max(abs(pos.x), abs(temple.x) + .0021)
        shell.tube(arm, [0.0012]*len(arm), sides=7)
    bridge = catmull([(-inside_x*1.10, inside_y, bridge_z - 0.001),
                      (-inside_x*0.55, bridge_y, bridge_z + 0.001),
                      (inside_x*0.55, bridge_y, bridge_z + 0.001),
                      (inside_x*1.10, inside_y, bridge_z - 0.001)], 4)
    shell.tube(bridge, [0.0013]*len(bridge), sides=8)
    obj = shell.object('Low rectangular spectacles', [rim, hardware])
    weight(obj, rig, 'head')
    return obj


def painted_hair(shell, name, colors):
    mat, shader = material(name, (.033, .023, .016), .60)
    shader.inputs['Specular IOR Level'].default_value = .15
    obj = mesh_object(name, shell.verts, shell.faces, [mat])
    vertex_color(obj, mat, np.array(colors))
    hair_grooves(shell, obj, mat)
    return obj
