"""Measured source landmarks and topology-preserving analytic sculpt, in metres."""

import numpy as np


EYE = np.array([0.0295, 0.7878, 1.1332])
NOSE = np.array([0.0, 0.753, 1.101])
EAR = np.array([0.072, 0.842, 1.114])
LIPS = np.array([0.0, 0.757, 1.0763])
SCALP_CENTER = np.array([0.0, 0.855, 1.131])
HEAD_PIVOT = np.array([0.0, 0.858, 1.085])


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3 - 2*t)


def field(points, center, radius):
    diff = (points - center) / radius
    return np.exp(-np.sum(diff*diff, axis=1))


def face_warp(p, settings, eyes=False, oral=False):
    x, y, z = p.T
    q = p.copy()
    side = np.sign(x)
    mirror = p.copy()
    mirror[:, 0] = np.abs(x)
    if not oral:
        e = field(mirror, EYE, [0.027, 0.034, 0.023])
        if eyes:
            e = np.ones(len(p))
        eye_scales = np.array([1.15, 0.82, 1.42])
        eye_move = (mirror - EYE) * (settings['eye_size'] * eye_scales)
        eye_move[:, 0] *= side
        q += e[:, None] * eye_move
    if not eyes and not oral:
        n = field(p, NOSE, [0.025, 0.028, 0.020])
        q += (p - [0, 0.785, 1.106]) * settings['nose_bulb'] * n[:, None]
        q[:, 1] -= settings.get('nose_projection', 0.006)*n
        q[:, 2] -= settings['nose_droop']*n
        ear = field(mirror, EAR, [0.023, 0.031, 0.032]) * smooth((np.abs(x) - 0.054)/0.016)
        ear_move = (mirror - EAR) * settings['ear_scale']
        ear_move[:, 0] = side*(ear_move[:, 0] + settings['ear_flare'])
        q += ear[:, None] * ear_move
        cheek = field(mirror, [0.047, 0.784, 1.105], [0.030, 0.041, 0.033])
        q[:, 1] -= settings['cheek_volume']*cheek
        q[:, 0] += 0.006*cheek*side*smooth(np.abs(x)/0.024)
        jowl = field(mirror, [0.044, 0.794, 1.063], [0.034, 0.057, 0.035])
        q[:, 1] -= settings['jowl_volume']*jowl*0.43
        q[:, 0] += side*settings['jowl_volume']*jowl*smooth(np.abs(x)/0.03)
        q[:, 2] -= 0.003*jowl
        ridge = field(mirror, [0.030, 0.770, 1.153], [0.033, 0.036, 0.015])
        q[:, 1] -= settings['brow_ridge']*ridge
        q[:, 0] += x*settings['jaw_width']*field(p, [0, .804, 1.073], [.081, .064, .035])
        q[:, 2] += settings['chin_height']*field(p, [0, .779, 1.050], [.053, .039, .025])
        # Three shallow, arcing forehead folds terminate before the temples.
        forehead = np.exp(-(x/.051)**4 - ((y-.772)/.036)**2)
        for height, length, amount in ((1.175, 1.0, 0.00054), (1.184, .88, .00043), (1.193, .72, .00030)):
            d = z - height - 0.006*(x/(.05*length))**2
            q[:, 1] += settings.get('forehead_lines', 1.0)*amount*np.exp(-(d/.0019)**2)*forehead*length
    # Same map on Basis and every target, with a graded head-to-neck transition.
    neck = smooth((z - 1.008) / 0.062)
    q += (p - HEAD_PIVOT) * (np.array(settings['head_scale']) - 1) * neck[:, None]
    if oral:
        q[:, 1] -= 0.002*field(p, [0, .784, 1.072], [.041, .042, .039])
    return q
