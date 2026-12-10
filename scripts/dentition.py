"""Rounded tooth crowns with rigid lower-row motion sampled from the face rig."""

import math

import numpy as np
from mathutils import Vector

from mesh import Shells, coords, recalculate, set_coords, transformed, weight


def upper_band(shell, lip, material=0):
    """A single curved upper arch that stays proud of the inner lip wall, so it
    reads as teeth whenever the mouth opens."""
    cols, rows = 29, 7
    half = .0325
    first = len(shell.verts)
    for i in range(cols):
        x = -half + 2*half*i/(cols - 1)
        arch = .020*(abs(x)/.0365)**1.8
        bulge = .00055*math.cos(2*math.pi*x/.0086)
        for j in range(rows):
            v = j/(rows - 1)
            z = lip.z - .0010 + (v - .5)*.0180
            shell.verts.append(Vector((x, lip.y + .0120 + arch + bulge, z)))
    for i in range(cols - 1):
        for j in range(rows - 1):
            a = first + i*rows + j
            shell.face((a, a + rows, a + rows + 1, a + 1))
    for i in range(cols - 1):
        shell.face((first + i*rows, first + (i + 1)*rows,
                    first + (i + 1)*rows + rows - 1, first + i*rows + rows - 1))
    shell.face(range(first + rows - 1, first - 1, -1))
    shell.face(range(first + (cols - 1)*rows, first + cols*rows))
    shell.face([first + i*rows for i in range(cols)])


def new_teeth(source, rig, lip, nose_tip, mouth, material):
    shell = Shells()
    upper_band(shell, lip)
    key_blocks = source.data.shape_keys.key_blocks
    positions = transformed(coords(source.data.vertices), source.matrix_world)
    basis = coords(key_blocks['Basis'].data)
    to_world = np.array(source.matrix_world)[:3, :3].T
    jaw_delta = (coords(key_blocks['fu_jawOpen'].data) - basis) @ to_world
    lower_ids = np.flatnonzero(np.linalg.norm(jaw_delta, axis=1) > .014)
    anchors = []
    half = min(abs(mouth.x), .040)*.92
    spacing = half/4
    sides = 12

    for side in (-1, 1):
        for tooth in range(4):
            x = (tooth + .5)*spacing
            width = spacing*1.03*(1.10 - .04*tooth)
            height = .0084 - .0005*tooth
            depth = .0040
            z = lip.z - .0170
            y = lip.y + .0140 + .020*(x/.036)**1.8
            center = Vector((side*x*.96, y, z))
            first = len(shell.verts)
            span = height*.5
            for level, cross in ((-.50, .50), (-.44, .86), (-.26, 1.0), (.26, 1.0), (.44, .86), (.50, .50)):
                for j in range(sides):
                    angle = math.tau*j/sides
                    a, b = math.cos(angle), math.sin(angle)
                    a, b = math.copysign(abs(a)**.54, a), math.copysign(abs(b)**.62, b)
                    shell.verts.append(center + Vector((
                        cross*width*.5*a, cross*depth*b + side*tooth*.00040*a, span*level,
                    )))
            for j in range(sides):
                k = (j + 1) % sides
                for row in range(5):
                    a, b = first + row*sides, first + (row + 1)*sides
                    shell.face((a + j, a + k, b + k, b + j))
            shell.face(range(first + sides - 1, first - 1, -1))
            shell.face(range(first + 5*sides, first + 6*sides))
            distance = np.sum((positions[lower_ids] - np.array(center))**2, axis=1)
            near = np.argpartition(distance, 14)[:14]
            influence = 1/(distance[near] + .000025)
            anchors.append((slice(first, len(shell.verts)), lower_ids[near], influence/influence.sum()))
    obj = shell.object('Professor dental arches', [material])
    recalculate(obj)
    base = coords(obj.data.vertices)
    obj.shape_key_add(name='Basis', from_mix=False)
    for block in key_blocks:
        if block == key_blocks['Basis']:
            continue
        displacement = (coords(block.data) - basis) @ to_world
        motion = base.copy()
        for section, indices, influence in anchors:
            delta = np.sum(displacement[indices]*influence[:, None], axis=0)
            if block.name in ('fu_jawOpen', 'viseme_aa'):
                delta[1] *= .86
                delta[2] *= .94
            motion[section] += delta
        if np.max(np.abs(motion - base)) > 1e-7:
            key = obj.shape_key_add(name=block.name, from_mix=False)
            set_coords(key.data, motion)
            key.slider_max = 2
            key.value = 0
    weight(obj, rig, 'head')
    return obj
