"""Opaque, skinned accessory meshes fitted to the sculpted face."""

import math

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from clay import strand_normal
from mesh import Shells, catmull, coords, material, mesh_object, recalculate, set_coords, transformed, vertex_color, weight
from sculpt import smooth


class Surface:
    def __init__(self, obj):
        self.obj = obj
        self.points = transformed(coords(obj.data.vertices), obj.matrix_world)
        obj.data.calc_loop_triangles()
        self.triangles = [tuple(t.vertices) for t in obj.data.loop_triangles]
        self.tree = BVHTree.FromPolygons(self.points, self.triangles, all_triangles=True)

    def front(self, x, z):
        for dx, dz in ((0, 0), (0, .0015), (0, -.0015), (.0015, 0), (-.0015, 0)):
            location, _, index, _ = self.tree.ray_cast(Vector((x + dx, -1, z + dz)), Vector((0, 1, 0)))
            if location is not None:
                return self.attachment(location, index)
        location, _, index, _ = self.tree.find_nearest(Vector((x, -.77, z)))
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


def hair_mass(shell, anchors, pigments, sampler, sections, sides, palette, seed=0, push=0.0):
    """One solid lofted clay mass whose round back is buried in the skin."""
    base = len(shell.verts)
    for i, (x, center, half_height, depth, t) in enumerate(sections):
        location, ids, fractions = sampler(x, center)
        location = Vector(location) - Vector((0, push, 0))
        for k in range(sides):
            theta = math.tau*k/sides
            dz = half_height*math.sin(theta)
            dy = -depth*((.5 + .5*math.cos(theta))**.60) + .0014
            shell.verts.append(location + Vector((0, dy, dz)))
            shell.tube_uv[len(shell.verts) - 1] = ((k + .5)/sides, (t + 1)/2)
            anchors.append((ids, fractions))
            grain = .5 + .5*math.sin(6.2*t + 2.4*math.sin(2.7*t) + 1.8*math.sin(math.tau*k/sides + .9))
            silver = palette['base'] + palette['silver']*grain*(.30 + .70*abs(2*t - 1))
            pigments.append(silver)
    for i in range(len(sections) - 1):
        a = base + i*sides
        for k in range(sides):
            nxt = (k + 1) % sides
            shell.face((a + k, a + nxt, a + sides + nxt, a + sides + k))
    for ring, invert in ((0, True), (len(sections) - 1, False)):
        start = base + ring*sides
        center = sum(shell.verts[start:start + sides], Vector((0, 0, 0)))/sides
        index = len(shell.verts)
        shell.verts.append(center - Vector((0, .002, 0)))
        anchors.append(anchors[start])
        pigments.append(pigments[start])
        for k in range(sides):
            nxt = (k + 1) % sides
            if invert:
                shell.face((index, start + nxt, start + k))
            else:
                shell.face((index, start + k, start + nxt))


def painted_hair(shell, name, colors, palette, hair_name):
    mat, shader = material(name, tuple(palette['base']), .62)
    shader.inputs['Specular IOR Level'].default_value = .18
    obj = mesh_object(hair_name, shell.verts, shell.faces, [mat])
    recalculate(obj)
    uv = obj.data.uv_layers.new(name='Strand direction')
    for polygon in obj.data.polygons:
        coords_uv = [shell.tube_uv.get(i, (0, 0)) for i in polygon.vertices]
        seam = max(c for c, _ in coords_uv) - min(c for c, _ in coords_uv) > .5
        for loop, (c, d) in zip(polygon.loop_indices, coords_uv):
            uv.uv[loop].vector = (c + int(seam and c < .5), d)
    strand_normal(mat, 'Strand direction', 'Facial hair • carved strands', 256,
                  freq=11 if hair_name == 'Moustache' else 9, drift=.9, strength=.55)
    vertex_color(obj, mat, np.array(colors))
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    return obj


def face_hair(surface, brow_proxy, rig, eye, lip, nose, mouth, settings):
    # ---- one continuous walrus moustache, wider than the mouth ----
    half = abs(mouth.x)*1.16
    top = nose.z - .0010
    bottom = lip.z + .0015
    sections, anchors, colors = [], [], []
    count = 49
    for i in range(count):
        t = -1 + 2*i/(count - 1)
        s = abs(t)
        taper = 1 - float(smooth((s - .60)/.40))
        center = (top + bottom)/2 - .0055*s**1.9
        height = (top - bottom)/2*taper + .00035
        depth = .0180*(.64 + .36*math.cos(math.pi*min(s, 1)))
        sections.append((t*half, center, height, depth, t))
    palette = {'base': np.array([.0155, .0125, .0105]), 'silver': np.array([.050, .048, .046])}
    shell = Shells()
    anchors, colors = [], []
    hair_mass(shell, anchors, colors, surface.front, sections, 16, palette, seed=3, push=.0018)
    m = painted_hair(shell, 'Moustache', colors, palette, 'Moustache')
    surface.anchor_keys(m, anchors,
                        lambda n: n.startswith(('fu_mouth', 'fu_noseSneer', 'fu_cheek', 'fu_jaw', 'viseme_')))
    weight(m, rig, 'head')
    yield m

    # ---- thick bushy brows sitting on the brow ridge ----
    shell, anchors, colors = Shells(), [], []
    palette = {'base': np.array([.024, .020, .017]), 'silver': np.array([.070, .068, .066])}
    for side in (-1, 1):
        sections = []
        count = 33
        for i in range(count):
            t = i/(count - 1)
            x = side*(.0115 + t*.0625)
            arch = math.sin(math.pi*min(1, t*1.03))**0.62
            tail = float(smooth((t - .72)/.28))
            center = eye.z + .0078 + .0125*arch - .0028*tail + .0004*math.sin(43*t)
            height = .0100*(.66 + .34*math.sin(math.pi*t)**.45)*(1 - .45*tail) + .0004
            depth = .0100*(.70 + .30*math.sin(math.pi*t)**.4)
            sections.append((x, center, height, depth, t))

        def brow_sampler(x, z, target=brow_proxy):
            location, ids, fractions = surface.front(x, z)
            _, ids, fractions = target.nearest(location + Vector((0, 0, -.011)))
            return location, ids, fractions
        hair_mass(shell, anchors, colors, brow_sampler, sections, 16, palette, seed=5 + side, push=.0012)
    b = painted_hair(shell, 'Eyebrows', colors, palette, 'Eyebrows')
    brow_proxy.anchor_keys(b, anchors,
                           lambda n: n.startswith(('fu_brow', 'fu_eyeWide', 'fu_eyeSquint')),
                           project_on=surface)
    weight(b, rig, 'head')
    yield b


def glasses(surface, rig, eye, ear):
    rim = material('Spectacles • dark bronze', (0.052, 0.030, 0.018), 0.32, 0.55)[0]
    hardware = material('Spectacles • bronze hinges', (0.17, 0.090, 0.042), 0.28, 0.75)[0]
    shell = Shells()
    outline = [(-1, .70), (-.86, .96), (.84, .96), (1, .68), (.96, -.52),
               (.76, -.92), (-.72, -.94), (-.94, -.60)]
    half_width, half_height = .0290, .0175
    center_z = eye.z - .0020
    inside_x = eye.x - half_width
    bridge_z = center_z + half_height*.72
    bridge_y = surface.front(0, bridge_z)[0].y - .0048
    inside_y = min(bridge_y + .0045, surface.front(inside_x, bridge_z)[0].y - .0060)
    outer_x = eye.x + half_width
    outer_y = min(inside_y + .0150, surface.front(outer_x, center_z)[0].y - .0065)

    def ring_point(x, z, sign=1):
        y = inside_y + (outer_y - inside_y)*(x + 1)/2 - .0009*z
        return (sign*(eye.x + x*half_width), y, center_z + z*half_height + x*.0015)

    for sign in (-1, 1):
        nodes = [ring_point(x, z, sign) for x, z in outline]
        ring = catmull(nodes[-1:] + nodes + nodes[:2], 4)[4:(len(nodes) + 1)*4]
        # keep the whole frame in front of the cheek and the nose bridge
        shift = max(0, max(p.y - surface.front(p.x, p.z)[0].y + .0048 for p in ring))
        ring = [p - Vector((0, shift, 0)) for p in ring]
        shell.tube(ring, [.00215]*len(ring), [.00175]*len(ring), sides=8, closed=True)
        hinge_start = Vector(ring_point(.97, .63, sign))
        hinge_start.y -= shift
        hinge_end = hinge_start + Vector((sign*.0050, .0050, .0004))
        shell.tube([hinge_start, hinge_end], [.0019, .0016], sides=8, material=1)
        e = Vector((sign*ear.x*.97, ear.y + .010, ear.z + .016))
        arm = catmull([hinge_end, (sign*(outer_x + .010), outer_y - shift + .030, hinge_end.z),
                       e, e + Vector((0, .015, -.009))], 5)
        for pos in arm[1:-2]:
            temple = surface.tree.ray_cast(Vector((sign, pos.y, pos.z)), Vector((-sign, 0, 0)))[0]
            if temple:
                pos.x = sign*max(abs(pos.x), abs(temple.x) + .0035)
        shell.tube(arm, [.00135]*len(arm), sides=7)
    bridge = catmull([(-inside_x*1.10, inside_y - .004, bridge_z - .001),
                      (-inside_x*.55, bridge_y, bridge_z + .001),
                      (inside_x*.55, bridge_y, bridge_z + .001),
                      (inside_x*1.10, inside_y - .004, bridge_z - .001)], 4)
    shell.tube(bridge, [.0015]*len(bridge), sides=8)
    obj = shell.object('Low rectangular spectacles', [rim, hardware])
    weight(obj, rig, 'head')
    return obj
