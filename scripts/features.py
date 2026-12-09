"""Opaque, skinned accessory meshes fitted to the sculpted face."""

import math
import random

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from mesh import Shells, catmull, coords, material, set_coords, transformed, weight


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

    def anchor_keys(self, obj, anchors, choose):
        body_keys = self.obj.data.shape_keys
        body_world = self.obj.matrix_world
        face_rest = coords(body_keys.reference_key.data)
        attachments = np.array([anchor[0] for anchor in anchors])
        barycentric = np.array([anchor[1] for anchor in anchors])
        rest = coords(obj.data.vertices)
        obj.shape_key_add(name='Basis', from_mix=False)
        for source in body_keys.key_blocks:
            if not choose(source.name):
                continue
            delta = (coords(source.data) - face_rest) @ np.array(body_world)[:3, :3].T
            velocity = np.einsum('ijk,ij->ik', delta[attachments], barycentric)
            if np.max(np.abs(velocity)) < 1e-7:
                continue
            key = obj.shape_key_add(name=source.name, from_mix=False)
            set_coords(key.data, rest + velocity)
            key.slider_max = 2.0


def face_hair(surface, brow_proxy, rig, eye, lip_z, settings):
    dark = material('Face hair • charcoal', (0.028, 0.019, 0.015), 0.55)[0]
    brown = material('Face hair • warm strands', (0.055, 0.040, 0.033), 0.52)[0]
    ash = material('Face hair • pepper strands', (0.079, 0.066, 0.059), 0.56)[0]
    for feature in ('Moustache', 'Eyebrows'):
        shell, anchors = Shells(), []
        for sign in (-1, 1):
            if feature == 'Moustache':
                shape = [(0.021, 0.60), (0.23, 0.94), (0.53, 0.92), (0.77, 0.69), (1.0, 0.36)]
                profile = [0.36, 1.0, 1.03, 0.86, 0.23]
                coords_xz = [(sign*x*settings['moustache_span'], lip_z + z*0.0165 + settings['lip_clearance'])
                             for x, z in shape]
                width = 0.0083 * settings['moustache_mass']
                depth, inset = 0.0031, 0.0018
            else:
                shape = [(-0.58, 0.014), (-0.24, 0.021), (0.11, 0.023),
                         (0.47, 0.021), (0.75, 0.013)]
                profile = [0.53, 0.98, 1.07, 0.75, 0.11]
                coords_xz = [(sign*(eye.x + x*eye.x), eye.z + z) for x, z in shape]
                width = 0.0051 * settings['brow_mass']
                depth, inset = 0.0030, 0.00085
            steps = 4
            path = catmull([(x, 0, z) for x, z in coords_xz], steps)
            taper = [p.x for p in catmull([(v, 0, 0) for v in profile], steps)]
            spine = []
            for pos in path:
                on_face, ids, fractions = surface.front(pos.x, pos.z)
                on_face.y -= inset
                spine.append(on_face)
                if feature == 'Eyebrows':
                    # The original proxy was already bound to the correct brow topology.
                    _, ids, fractions = brow_proxy.nearest(on_face + Vector((0, 0, -0.012)))
                anchors.extend([(ids, fractions)] * 12)
            # Reversing the loft direction mirrors which half of the cross-section faces out.
            stripes = [0, 0, 1, 0, 2, 0, 0, 0, 1, 0, 1, 0]
            shell.tube(spine, [v*width for v in taper], [v*depth for v in taper],
                       sides=12, flutes=4, stripes=stripes)
        obj = shell.object(feature, [dark, brown, ash] if feature == 'Moustache' else [dark, brown, dark])
        if feature == 'Moustache':
            keep = lambda n: n.startswith(('fu_mouth', 'fu_noseSneer', 'fu_cheek', 'fu_jaw', 'viseme_'))
            surface.anchor_keys(obj, anchors, keep)
        else:
            keep = lambda n: n.startswith(('fu_brow', 'fu_eyeWide', 'fu_eyeSquint', 'fu_noseSneer'))
            brow_proxy.anchor_keys(obj, anchors, keep)
        weight(obj, rig, 'head')
        yield obj


def glasses(surface, rig, eye, ear):
    rim = material('Spectacles • dark bronze', (0.040, 0.024, 0.017), 0.27, 0.68)[0]
    hardware = material('Spectacles • bronze hinges', (0.19, 0.105, 0.050), 0.26, 0.78)[0]
    shell = Shells()
    # Shape is traced clockwise in front elevation; y curves back at the temples.
    outline = [(-1, .72), (-.83, .98), (.79, .98), (1, .68), (.94, -.55),
               (.74, -.94), (-.72, -.96), (-.94, -.65)]
    half_width, half_height = eye.x * 0.76, 0.0105
    center_z = eye.z - 0.0128
    inside_x = eye.x - half_width
    bridge_z = center_z + half_height*0.73
    bridge_y = surface.front(0, bridge_z)[0].y - 0.0035
    inside_y = min(bridge_y + 0.0055, surface.front(inside_x, bridge_z)[0].y - 0.005)
    outer_x = eye.x + half_width
    outer_y = min(inside_y + 0.013, surface.front(outer_x, center_z)[0].y - 0.005)
    for sign in (-1, 1):
        def ring_point(x, z):
            y = inside_y + (outer_y - inside_y) * (x + 1) / 2 - 0.0009*z
            return (sign*(eye.x + x*half_width), y, center_z + z*half_height + x*0.002)

        nodes = [ring_point(x, z) for x, z in outline]
        ring = catmull(nodes[-1:] + nodes + nodes[:2], 4)[4:(len(nodes)+1)*4]
        shell.tube(ring, [0.00112]*len(ring), [0.001]*len(ring), sides=8, closed=True)
        hinge_start = Vector(ring_point(0.97, 0.66))
        hinge_end = hinge_start + Vector((sign*0.0055, 0.0055, 0.0005))
        shell.tube([hinge_start, hinge_end], [0.00175, 0.00150], sides=8, material=1)
        e = Vector((sign*ear.x*0.94, ear.y + 0.008, ear.z + 0.014))
        arm = catmull([hinge_end, (sign*(outer_x + 0.011), outer_y + 0.028, hinge_end.z),
                       e, e + Vector((0, 0.015, -0.009))], 5)
        shell.tube(arm, [0.0012]*len(arm), sides=7)
    bridge = catmull([(-inside_x*1.10, inside_y, bridge_z - 0.001),
                      (-inside_x*0.55, bridge_y, bridge_z + 0.001),
                      (inside_x*0.55, bridge_y, bridge_z + 0.001),
                      (inside_x*1.10, inside_y, bridge_z - 0.001)], 4)
    shell.tube(bridge, [0.0013]*len(bridge), sides=8)
    obj = shell.object('Low rectangular spectacles', [rim, hardware])
    weight(obj, rig, 'head')
    return obj


def swept_hair(surface, rig, center, settings):
    """Build a fitted undercut and opaque, fluted locks swept across the parting."""
    tint = settings['silver']
    palette = [
        ('Roots', (0.024, 0.018, 0.015)),
        ('Charcoal', (0.046, 0.035, 0.031)),
        ('Graphite', (0.080, 0.067, 0.062)),
        ('Salt', (0.145*tint, 0.131*tint, 0.125*tint)),
        ('Silver', (0.235*tint, 0.220*tint, 0.210*tint)),
    ]
    mats = [material(f'Hair • {n}', rgb, 0.39 + i*0.018)[0] for i, (n, rgb) in enumerate(palette)]
    shell = Shells()
    rng = random.Random(32)

    def scalp(azimuth, polar):
        a, b = map(math.radians, (azimuth, polar))
        direction = Vector((math.sin(a)*math.sin(b), -math.cos(a)*math.sin(b), math.cos(b)))
        hit = surface.tree.ray_cast(center, direction)[0]
        if hit is None:
            raise ValueError(f'Scalp fit missed ({azimuth}, {polar})')
        return hit, direction

    def hairline(azimuth):
        front = max(0, math.cos(math.radians(azimuth)))
        back = max(0, -math.cos(math.radians(azimuth)))
        return 79 - 34*front**0.75 + 54*back**0.8 + 3*math.sin(math.radians(3*azimuth))

    cap_cols, cap_rows = 42, 12
    cap_top = scalp(0, 0)[0]
    shell.verts.append(cap_top + Vector((0, 0, 0.004)))
    for row in range(1, cap_rows + 1):
        for j in range(cap_cols):
            theta = j*360/cap_cols
            p, normal = scalp(theta, hairline(theta)*row/cap_rows)
            offset = (0.0028 + 0.0030*math.sin(math.pi*row/cap_rows)) if row < cap_rows else -0.0011
            shell.verts.append(p + normal*offset)
    for j in range(cap_cols):
        k = (j + 1) % cap_cols
        shell.face((0, 1+j, 1+k), 1)
        for row in range(cap_rows - 1):
            p = 1 + row*cap_cols
            shell.face((p+j, p+cap_cols+j, p+cap_cols+k, p+k), 1 if row < 8 else 0)

    # Each line is (azimuth, polar angle, lift in mm); unequal curves form the leftward front sweep.
    locks = [
        ([(40, 44, 2), (37, 31, 10), (14, 26, 19), (-27, 31, 16),
          (-48, 48, 10), (-57, 59, 2)], 17, 1),
        ([(21, 47, 1), (15, 42, 8), (-10, 41, 10), (-34, 49, 9),
          (-57, 61, 8), (-73, 71, 2)], 13, 2),
        ([(59, 49, 2), (55, 28, 10), (46, 13, 19), (-19, 13, 16),
          (-53, 34, 15), (-81, 51, 7)], 15, 0),
        ([(48, 17, 7), (90, 16, 16), (106, 28, 15), (96, 43, 12),
          (85, 55, 8), (80, 73, 1)], 15, 1),
        ([(42, 42, 3), (55, 45, 12), (64, 55, 11), (74, 68, 7), (80, 84, 2)], 12, 2),
        ([(-24, 16, 6), (-79, 19, 15), (-99, 35, 16), (-93, 48, 11),
          (-87, 67, 9), (-82, 85, 1)], 15, 1),
        ([(-53, 50, 3), (-73, 51, 10), (-88, 64, 13), (-99, 76, 9), (-109, 91, 2)], 13, 2),
        ([(77, 36, 5), (99, 47, 13), (101, 62, 14), (108, 77, 9), (109, 98, 2)], 14, 1),
        ([(111, 35, 4), (133, 51, 12), (130, 74, 13), (126, 94, 11), (124, 109, 2)], 14, 0),
        ([(-98, 47, 2), (-116, 58, 12), (-118, 77, 12), (-122, 92, 8), (-132, 108, 1)], 15, 2),
        ([(103, 10, 5), (136, 23, 14), (155, 48, 12), (144, 77, 12), (149, 116, 3)], 16, 1),
        ([(165, 11, 6), (171, 36, 13), (178, 58, 13), (172, 84, 10), (171, 128, 1)], 16, 0),
        ([(-145, 13, 6), (-148, 35, 13), (-151, 61, 12), (-160, 81, 9), (-153, 122, 1)], 16, 1),
        ([(-112, 17, 5), (-112, 35, 9), (-123, 54, 11), (-130, 75, 11), (-137, 108, 2)], 14, 0),
    ]
    for controls, width, silver in locks:
        points, depths, widths = [], [], []
        angular = catmull(controls, 4)
        for j, (theta, phi, lift) in enumerate(angular):
            skin, normal = scalp(theta, phi)
            points.append(skin + normal*(lift*0.001*settings['lift']))
            taper = 0.08 + 0.92*math.sin(math.pi*j/(len(angular)-1))**0.47
            widths.append(width*0.001*taper)
            depths.append(width*0.00056*taper)
        axis = (points[len(points)//2] - center).normalized()
        strands = [rng.choices([1, 2, 3, 4], weights=[10-3*silver, 6, 1+3*silver, silver], k=1)[0]
                   for _ in range(16)]
        shell.tube(points, widths, depths, axis=axis, sides=16, material=1, flutes=5, stripes=strands)
    obj = shell.object('Swept curls • solid strand clumps', mats)
    weight(obj, rig, 'head')
    return obj
