"""Measured source landmarks and topology-preserving analytic sculpt, in metres."""

import numpy as np


# Coordinates are from the evaluated authoring neutral, after the source's
# age/proportion settings but before the armature and facial performance.
EYE = np.array([0.0302, 0.7829, 1.1808])
NOSE = np.array([0.0, 0.748, 1.141])
EAR = np.array([0.073, 0.844, 1.164])
LIPS = np.array([0.0, 0.755, 1.115])
SCALP_CENTER = np.array([0.0, 0.852, 1.179])
HEAD_PIVOT = np.array([0.0, 0.858, 1.129])


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3 - 2*t)


def field(points, center, radius):
    diff = (points - center) / radius
    return np.exp(-np.sum(diff*diff, axis=1))


def protect_glabella(name, resting, delta):
    if name.startswith('fu_browDown'):
        # The source's paired brow-down shapes pinch the bridge into a sharp seam
        # at dialogue intensities. Preserve the outer action and relax the midline.
        center = field(resting, [0, .765, 1.191], [.014, .032, .030])
        return delta * (1 - .84*center[:, None])
    return delta


def face_warp(p, settings, eyes=False, oral=False):
    x, y, z = p.T
    q = p.copy()
    side = np.sign(x)
    mirror = p.copy()
    mirror[:, 0] = np.abs(x)
    if not oral:
        dx, dy, dz = (mirror - EYE).T
        eye_field = field(mirror, EYE, [.033, .041, .028])
        # Smooth, monotone lid opening carries the blink closure through the same warp.
        aperture = .84+.27*smooth((dz+.003)/.009)
        expand = np.tanh(dz/.005)*settings['eye_opening']*aperture*np.exp(-(dx/.018)**4)
        q[:, 2] += .17*dz if eyes else (.18*dz + expand)*eye_field
        q[:, 0] += side*.0027*(1 if eyes else eye_field)
        q[:, 1] += settings['eye_socket_depth']*(1 if eyes else eye_field)
        if eyes:
            q[:, 1] -= .0018
    if not eyes and not oral:
        abs_x = np.abs(x)
        ala = field(mirror, [.015, .754, 1.136], [.012, .020, .009])
        q[:, 0] += side*.0028*ala*smooth(abs_x/.012)
        tip = field(p, NOSE, [.014, .019, .012])
        q[:, 2] += .14*(z - NOSE[2])*tip
        q[:, 1] -= .0025*tip
        ear = field(mirror, EAR, [.029, .035, .044]) * smooth((abs_x-.059)/.011)
        ear_move = (mirror - EAR)*settings['ear_scale']
        radius_x, radius_y = abs_x-.068, y-.850
        turn = np.deg2rad(32)
        ear_move[:, 0] += (np.cos(turn)-1)*radius_x + np.sin(turn)*radius_y
        ear_move[:, 1] += -np.sin(turn)*radius_x + (np.cos(turn)-1)*radius_y
        ear_move[:, 0] = side*(ear_move[:, 0] + settings['ear_flare'])
        ear_move[:, 1] -= .014 + .38*(abs_x - EAR[0])
        q += ear[:, None] * ear_move
        cheek = field(mirror, [.052, .785, 1.140], [.038, .047, .038])
        q[:, 1] -= settings['cheek_volume']*cheek
        q[:, 0] += .006*cheek*side*smooth(abs_x/.029)
        jowl = field(mirror, [.051, .807, 1.104], [.032, .057, .035])
        q[:, 1] -= settings['jowl_volume']*jowl*.40
        q[:, 0] += side*settings['jowl_volume']*jowl*smooth(abs_x/.035)
        q[:, 2] -= .004*jowl
        ridge = field(mirror, [.030, .767, 1.204], [.034, .032, .012])
        q[:, 1] -= settings['brow_ridge']*ridge
        lid_x = (abs_x - EYE[0])/.020
        lid_fade = np.exp(-lid_x**4 - ((y-.772)/.026)**2)
        arch = z - (1.1915 + .0042*(1 - np.clip(lid_x**2, 0, 1)))
        q[:, 1] += .0027*np.exp(-(arch/.0025)**2)*lid_fade
        q[:, 1] -= .0028*np.exp(-((arch+.0035)/.0028)**2)*lid_fade
        under = z - (1.1660 - .0030*(1 - np.clip(lid_x**2, 0, 1)))
        q[:, 1] -= .0045*np.exp(-(under/.0050)**2)*lid_fade
        q[:, 1] += .0016*np.exp(-((under+.006)/.0025)**2)*lid_fade
        # The nasal fold slopes around the fuller cheek, ending beside the lip corner.
        travel = (1.137-z)/.030
        fold_x = abs_x - (.016 + .021*smooth(travel))
        fold_end = smooth((travel+.06)/.20)*smooth((1.15-travel)/.32)
        q[:, 1] += .0028*fold_end*np.exp(-(fold_x/.0036)**2 - ((y-.762)/.024)**2)
        q[:, 0] += x*settings['jaw_width']*field(p, [0, .804, 1.112], [.083, .062, .035])
        chin = field(p, [0, .780, 1.085], [.050, .042, .023])
        q[:, 1] -= .006*chin
        q[:, 2] -= .010*chin
        lips = field(p, LIPS, [.025, .018, .011])
        q[:, 1] -= .0022*lips
        q[:, 2] += .13*(z-LIPS[2])*lips
        q[:, 2] += .0022*field(mirror, [.024, .758, 1.115], [.013, .019, .008])
        forehead = np.exp(-(x/.050)**4 - ((y-.767)/.032)**2)
        for height, length in ((1.222, 1.0), (1.232, .91), (1.242, .77)):
            d = z - height - .006*(x/(.051*length))**2 + .022*x
            q[:, 1] += settings['forehead_lines']*length*np.exp(-(d/.0028)**2)*forehead
    neck = smooth((z - 1.038) / 0.070)
    q += (p - HEAD_PIVOT) * (np.array(settings['head_scale']) - 1) * neck[:, None]
    q[:, 2] += settings['neck_lift']*(1-smooth((z-1.023)/.055))
    q[:, 0] *= .94 + .06*neck
    skull = smooth((z - 1.212)/.072)
    q[:, 0] += x*.10*skull
    q[:, 2] += .009*skull
    if oral:
        q[:, 1] -= 0.002*field(p, [0, .781, 1.113], [.041, .042, .039])
    return q
