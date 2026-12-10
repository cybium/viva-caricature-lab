"""Measured source landmarks and topology-preserving analytic sculpt, in metres."""

import numpy as np


# Coordinates are from the evaluated authoring neutral, after the source's
# age/proportion settings but before the armature and facial performance.
EYE = np.array([0.0302, 0.7829, 1.1808])
NOSE = np.array([0.0, 0.748, 1.141])
NOSE_BASE = np.array([0.0, 0.752, 1.129])
EAR = np.array([0.073, 0.844, 1.164])
LIPS = np.array([0.0, 0.755, 1.115])
MOUTH = np.array([0.0295, 0.760, 1.1155])
SCALP_CENTER = np.array([0.0, 0.852, 1.179])
HEAD_PIVOT = np.array([0.0, 0.858, 1.129])


def smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3 - 2*t)


def field(points, center, radius):
    diff = (points - center) / radius
    return np.exp(-np.sum(diff*diff, axis=1))


def segment(points, a, b, width):
    """Gaussian tube around a 3D line segment, for folds and creases."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    nearest = a + t[:, None]*ab
    return np.exp(-np.sum(((points - nearest)/width)**2, axis=1)), t


def protect_glabella(name, resting, delta):
    if name.startswith('fu_browDown'):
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
        # ---- orbit, lids, open ageing eye ----
        dx, dz = mirror[:, 0] - EYE[0], z - EYE[2]
        socket = field(mirror, EYE, [.032, .042, .030])
        q[:, 1] += settings['eye_socket_depth']*socket*(1 if eyes else 1)
        if eyes:
            q[:, 1] -= .0038
            q[:, 2] += .03*dz
            q[:, 0] += side*.0025
            q[:, 0] *= 1.01
        else:
            upper = np.tanh(np.maximum(dz, 0)/.0052)*settings['eye_opening']
            lower = np.tanh(np.minimum(dz, 0)/.0052)*settings['eye_opening']*.86
            expand = (upper + lower)*np.exp(-(dx/.017)**4)
            q[:, 2] += .185*dz*socket + expand*socket
            # Slight outward flare of the outer corner and a higher outer lid.
            corner = np.exp(-((mirror[:, 0] - (EYE[0] + .013))/.008)**2)
            q[:, 0] += side*.0016*corner*np.exp(-(dz/.009)**2)
            hood = np.exp(-((mirror[:, 0] - (EYE[0] + .009))/.011)**2) * np.exp(-((dz - .0065)/.004)**2)
            q[:, 2] -= .0016*hood
            # Crease above the lid with a fuller fold over it.
            lid_x = (mirror[:, 0] - EYE[0])/.021
            lid_fade = np.exp(-lid_x**4 - ((y - .774)/.028)**2)
            crease = z - (EYE[2] + .0095 + .0018*(1 - np.clip(lid_x**2, 0, 1)))
            q[:, 1] += .0036*np.exp(-(crease/.0020)**2)*lid_fade
            q[:, 1] -= .0016*np.exp(-((crease + .0038)/.0030)**2)*lid_fade
            # Soft under-eye bag and its lower groove.
            margin = np.exp(-((z - (EYE[2] + .0072))/.0026)**2)*lid_fade
            q[:, 1] -= .0018*margin
            bag = z - (EYE[2] - .0095 - .0012*(1 - np.clip(lid_x**2, 0, 1)))
            q[:, 1] -= .0024*np.exp(-(bag/.0042)**2)*lid_fade
            q[:, 1] += .0020*np.exp(-((bag + .0060)/.0026)**2)*lid_fade
            q[:, 2] += .0012*np.exp(-((mirror[:, 0] - EYE[0])/.013)**2 - ((z - EYE[2] + .016)/.010)**2)
            # Crow's feet, three grooves fanning from the outer corner.
            for angle, length in ((.10, .010), (.38, .009), (.66, .007)):
                end = [EYE[0] + .012 + np.cos(angle)*length, .775, EYE[2] + np.sin(angle)*length]
                groove, _ = segment(p, [EYE[0] + .012, .775, EYE[2] + .001], end, [.0016, .006, .0016])
                q[:, 1] += .0014*groove

    if not eyes and not oral:
        # ---- brow ridge, glabella and forehead ----
        ridge = field(mirror, [.031, .765, 1.197], [.040, .030, .015])
        q[:, 1] -= settings['brow_ridge']*ridge
        orbit = field(mirror, [.043, .775, 1.170], [.030, .028, .013])
        q[:, 1] -= .0026*orbit
        glabella = field(p, [0, .767, 1.192], [.017, .024, .016])
        q[:, 1] -= .0035*glabella
        for sign in (-1, 1):
            frown, _ = segment(p, [sign*.0040, .762, 1.188], [sign*.0048, .766, 1.207], [.0016, .007, .006])
            q[:, 1] += .0016*frown
        forehead = np.exp(-(x/.055)**4 - ((y - .765)/.030)**2)
        for height, length in ((1.221, 1.0), (1.232, .93), (1.243, .80)):
            d = z - height - .006*(x/(.052*length))**2 + .018*x
            q[:, 1] += settings['forehead_lines']*length*np.exp(-(d/.0026)**2)*forehead
        temple = field(mirror, [.068, .795, 1.212], [.022, .030, .026])
        q[:, 1] += .0018*temple
        q[:, 0] -= side*.0035*temple

        # ---- nose: wider alar base, rounded ball tip, normal projection ----
        bridge, _ = segment(p, [0, .759, 1.199], [0, .752, 1.150], [.0095, .015, .002])
        q[:, 1] -= .0044*bridge
        nasion = field(p, [0, .757, 1.198], [.011, .016, .014])
        nose_side = field(mirror, [.0165, .757, 1.158], [.0075, .017, .030])
        q[:, 1] += .0018*nose_side
        q[:, 1] += .0028*nasion
        q[:, 0] += side*.0012*bridge*smooth((1.198 - z)/.050)
        tip = field(p, [0, .7455, 1.139], [.0170, .0215, .0140])
        q[:, 1] -= settings['nose_tip']*tip
        q[:, 2] += .16*(z - 1.139)*tip
        ball = field(p, [0, .7485, 1.1432], [.0145, .0180, .0105])
        q[:, 1] -= .0038*ball
        tip_ball = field(p, [0, .7460, 1.1405], [.0110, .0130, .0100])
        q[:, 1] -= .0042*tip_ball
        q[:, 2] += .0008*tip_ball
        q[:, 2] -= .0014*ball
        for sign in (-1, 1):
            ala = field(mirror, [.0190, .751, 1.131], [.0160, .020, .012])
            q[:, 0] += sign*settings['ala_width']*ala*smooth(mirror[:, 0]/.010)
            q[:, 1] -= .0022*ala
            q[:, 2] -= .0014*ala
            sulcus = field(mirror, [.026, .754, 1.130], [.008, .012, .008])
            q[:, 1] += .0026*sulcus
            ala_ball = field(mirror, [.0190, .7500, 1.132], [.0105, .013, .0105])
            q[:, 1] -= .0038*ala_ball
            q[:, 2] -= .0010*ala_ball
            q[:, 0] += sign*.0012*ala_ball
            nostril = field(mirror, [.0118, .7555, 1.1280], [.0058, .010, .0058])
            q[:, 1] += .0018*nostril
            q[:, 2] -= .0006*nostril
        columella = field(p, [0, .754, 1.127], [.005, .012, .006])
        q[:, 2] -= .0015*columella
        q[:, 1] -= .0008*columella

        # ---- midface and cheeks: heavy, low, sagging ----
        cheek_high = field(mirror, [.052, .782, 1.158], [.032, .040, .024])
        q[:, 1] -= .0060*cheek_high
        q[:, 0] += side*.0022*cheek_high
        hollow = field(mirror, [.058, .792, 1.160], [.026, .030, .017])
        q[:, 1] += .0026*hollow
        q[:, 0] -= side*.0016*hollow
        cheek = field(mirror, [.055, .790, 1.126], [.036, .045, .030])
        q[:, 1] -= settings['cheek_volume']*cheek
        spread = smooth((mirror[:, 0] - .038)/.022)
        q[:, 0] += side*.0060*cheek*spread
        jowl = field(mirror, [.058, .800, 1.100], [.034, .052, .034])
        q[:, 1] -= settings['jowl_volume']*jowl*.42
        q[:, 0] += side*(settings['jowl_volume']*jowl + .0045*jowl)*spread
        q[:, 2] -= .0065*jowl
        jowl_ridge = field(mirror, [.070, .800, 1.092], [.020, .034, .022])
        q[:, 0] += side*.0035*jowl_ridge
        q[:, 2] -= .0020*jowl_ridge
        # Nasolabial fold, then the marionette line into the jowl.
        fold, travel = segment(p, [.0225, .761, 1.137], [.0300, .763, 1.112], [.0040, .014, .0034])
        q[:, 1] += settings['nasolabial']*fold
        q[:, 1] -= .0012*field(mirror, [.042, .770, 1.122], [.010, .018, .016])
        marionette, _ = segment(p, [.0300, .766, 1.110], [.0450, .786, 1.074], [.0040, .014, .0040])
        q[:, 1] += .0030*marionette
        q[:, 1] -= .0010*field(mirror, [.048, .792, 1.096], [.012, .020, .014])

        # ---- mouth, philtrum, chin and double chin ----
        upper = field(p, [0, .7565, 1.1225], [.027, .014, .0085])
        q[:, 1] -= .0024*upper
        q[:, 2] += .14*(z - 1.1225)*upper
        lower = field(p, [0, .7575, 1.1075], [.025, .015, .0085])
        q[:, 1] -= settings['lip_fullness']*lower
        q[:, 2] += .10*(z - 1.1075)*lower
        line = np.exp(-((z - 1.1155)/.0016)**2)*np.exp(-(x/.031)**4)
        q[:, 1] += .0011*line
        for sign in (-1, 1):
            corner = field(mirror, [.0295, .762, 1.1145], [.0075, .015, .007])
            q[:, 1] += .0014*corner
            q[:, 2] -= .0012*corner
            philtrum_ridge = field(mirror, [.0045, .757, 1.134], [.0028, .010, .009])
            q[:, 1] -= .0009*philtrum_ridge
        philtrum = field(p, [0, .7575, 1.1335], [.0032, .012, .0095])
        q[:, 1] += .0008*philtrum
        chin = field(p, [0, .770, 1.064], [.034, .032, .028])
        q[:, 1] -= .0082*chin
        q[:, 2] -= settings['chin_drop']*chin
        chin_front = field(p, [0, .768, 1.046], [.024, .028, .020])
        q[:, 1] -= .0060*chin_front
        cleft = field(p, [0, .768, 1.050], [.004, .012, .010])
        q[:, 1] += .0013*cleft
        mentolabial, _ = segment(p, [-.019, .759, 1.096], [.019, .759, 1.096], [.0060, .016, .0028])
        q[:, 1] += .0014*mentolabial
        submental = field(p, [0, .792, 1.048], [.052, .054, .026])
        q[:, 2] -= .0060*submental
        q[:, 1] -= .0012*submental
        roll, _ = segment(p, [-.035, .775, 1.064], [.035, .775, 1.064], [.006, .020, .0035])
        q[:, 1] += .0028*roll
        chin_roll, _ = segment(p, [-.040, .780, 1.036], [.040, .780, 1.036], [.007, .022, .0040])
        q[:, 1] += .0032*chin_roll
        for sign in (-1, 1):
            jowl_line, _ = segment(p, [sign*.036, .783, 1.038], [sign*.048, .794, 1.078],
                                   [.0030, .014, .0030])
            q[:, 1] += .0022*jowl_line

        # ---- jaw, ears ----
        q[:, 0] += x*settings['jaw_width']*field(p, [0, .804, 1.105], [.085, .064, .038])*spread
        q[:, 2] -= .0030*field(mirror, [.062, .818, 1.088], [.026, .042, .020])
        ear = field(mirror, EAR, [.030, .036, .046])*smooth((mirror[:, 0] - .057)/.012)
        ear_move = (mirror - EAR)*settings['ear_scale']
        radius_x, radius_y = mirror[:, 0] - .068, y - .850
        turn = np.deg2rad(52)
        ear_move[:, 0] += (np.cos(turn) - 1)*radius_x + np.sin(turn)*radius_y
        ear_move[:, 1] += -np.sin(turn)*radius_x + (np.cos(turn) - 1)*radius_y
        ear_move[:, 0] = side*(ear_move[:, 0] + settings['ear_flare'])
        ear_move[:, 1] -= .012 + .34*(mirror[:, 0] - EAR[0])
        q += ear[:, None]*ear_move
        lobe = field(mirror, [.082, .862, 1.141], [.013, .018, .022])
        q[:, 2] -= .0055*lobe*smooth((mirror[:, 0] - .070)/.008)
        q[:, 1] -= .0015*lobe

    if not eyes:
        # Lengthen the lower face: the mouth and chin ride down while the nose stays.
        drop = 1 - smooth((z - 1.098)/.050)
        drop *= np.exp(-(x/.075)**4)*smooth((.835 - y)/.035)
        q[:, 2] -= settings['mouth_drop']*drop
    neck = smooth((z - 1.030)/0.075)
    q += (p - HEAD_PIVOT)*(np.array(settings['head_scale']) - 1)*neck[:, None]
    q[:, 2] += settings['neck_lift']*(1 - smooth((z - 1.023)/.055))
    q[:, 0] *= .94 + .06*neck
    skull = smooth((z - 1.205)/.075)
    q[:, 0] += x*settings.get('skull_widen', .09)*skull
    q[:, 2] += .008*skull
    if eyes:
        # Keep each eyeball spherical under the taller head; only its centre moved.
        sign = np.sign(p[:, 0])[:, None]
        local_eye = EYE[None, :]*np.concatenate((sign, np.ones_like(sign), np.ones_like(sign)), axis=1)
        centre = HEAD_PIVOT[None, :] + (local_eye - HEAD_PIVOT[None, :])*np.array(settings['head_scale'])
        radius = (q - centre)/np.array(settings['head_scale'])
        q = centre + radius*np.array([1.14, 1.08, 1.14])
    if oral:
        q[:, 1] -= 0.002*field(p, [0, .781, 1.113], [.041, .042, .039])
    return q
