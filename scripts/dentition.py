"""Rounded tooth crowns with rigid lower-row motion sampled from the face rig."""

import math

import numpy as np
from mathutils import Vector

from mesh import Shells, coords, set_coords, transformed, weight


def new_teeth(source, rig, lip, material):
    shell = Shells()
    key_blocks = source.data.shape_keys.key_blocks
    positions = transformed(coords(source.data.vertices), source.matrix_world)
    basis = coords(key_blocks['Basis'].data)
    to_world = np.array(source.matrix_world)[:3, :3].T
    jaw_delta = (coords(key_blocks['fu_jawOpen'].data)-basis) @ to_world
    lower_ids = np.flatnonzero(np.linalg.norm(jaw_delta, axis=1) > .014)
    anchors = []

    for lower in (False, True):
        for side in (-1, 1):
            for tooth, (x, width, length) in enumerate((
                (.0036, .00745, .0102), (.0108, .00745, .0097), (.0179, .0074, .0091),
                (.0247, .0076, .0082), (.0313, .0083, .0076), (.0375, .0088, .0072),
            )):
                radius = width*.52
                front_to_back = (.0036 if tooth < 3 else .0043)
                z = lip.z + (-.0045 if lower else .0005)
                center = Vector((side*x*(.94 if lower else 1),
                                 lip.y+(.0255 if lower else .0168)+.026*(x/.038)**1.8, z))
                first = len(shell.verts)
                sides = 14
                span = length*(.84 if lower else 1)
                for height, cross in ((-.50, .52), (-.42, .83), (-.26, .99), (.24, 1), (.43, .87), (.50, .57)):
                    for j in range(sides):
                        angle = math.tau*j/sides
                        a, b = math.cos(angle), math.sin(angle)
                        a, b = math.copysign(abs(a)**.52, a), math.copysign(abs(b)**.60, b)
                        shell.verts.append(center + Vector((
                            cross*radius*a, cross*front_to_back*b + side*tooth*.00042*a,
                            span*height,
                        )))
                for j in range(sides):
                    k = (j+1) % sides
                    for row in range(5):
                        a, b = first+row*sides, first+(row+1)*sides
                        shell.face((a+j, a+k, b+k, b+j))
                shell.face(range(first+sides-1, first-1, -1))
                shell.face(range(first+5*sides, first+6*sides))
                if lower:
                    distance = np.sum((positions[lower_ids]-np.array(center))**2, axis=1)
                    near = np.argpartition(distance, 14)[:14]
                    influence = 1/(distance[near] + .000025)
                    anchors.append((slice(first, len(shell.verts)), lower_ids[near], influence/influence.sum()))
    obj = shell.object('Professor dental arches', [material])
    base = coords(obj.data.vertices)
    obj.shape_key_add(name='Basis', from_mix=False)
    for block in key_blocks:
        if block == key_blocks['Basis']:
            continue
        displacement = (coords(block.data)-basis) @ to_world
        motion = base.copy()
        for section, indices, influence in anchors:
            delta = np.sum(displacement[indices]*influence[:, None], axis=0)
            # The lip surface already follows the jaw; keep the incisal edge
            # fractionally behind it during wide combined laugh and viseme keys.
            if block.name in ('fu_jawOpen', 'viseme_aa'):
                delta[1] *= .84
                delta[2] *= .93
            motion[section] += delta
        if np.max(np.abs(motion-base)) > 1e-7:
            key = obj.shape_key_add(name=block.name, from_mix=False)
            set_coords(key.data, motion)
            key.slider_max = 2
            key.value = 0
    weight(obj, rig, 'head')
    return obj
