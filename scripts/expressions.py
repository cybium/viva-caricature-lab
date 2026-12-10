"""Portrait poses use the same named morphs as the exported rig."""

EXPRESSIONS = {
    'neutral_listening': ('NEUTRAL LISTENING', {}, (0, 0, 0)),
    'skeptical': ('SKEPTICAL', {
        'fu_browOuterUpLeft': 1.65, 'fu_browDownRight': 1.15, 'fu_eyeSquintRight': 0.65,
        'fu_eyeWideLeft': 0.45, 'fu_mouthPressLeft': 0.45, 'fu_mouthLeft': 0.32,
    }, (2, -3, 4)),
    'stern': ('STERN', {
        'fu_browDownLeft': 1.30, 'fu_browDownRight': .70, 'fu_browOuterUpRight': .68,
        'fu_eyeSquintLeft': .39, 'fu_eyeWideRight': .43, 'fu_mouthPressLeft': .52,
        'fu_mouthPressRight': .27, 'fu_mouthFrownLeft': .26, 'fu_mouthFrownRight': .21,
        'fu_jawForward': .13,
    }, (5, -2, 8)),
    'amused_smirk': ('AMUSED SMIRK', {
        'fu_mouthSmileLeft': 1.22, 'fu_cheekSquintLeft': 0.65, 'fu_eyeSquintLeft': 0.52,
        'fu_eyeSquintRight': 0.22, 'fu_browOuterUpRight': 0.6, 'fu_mouthDimpleLeft': 0.36,
    }, (-2, 3, -4)),
    'laugh': ('LAUGH', {
        'fu_jawOpen': 1.30, 'fu_mouthSmileLeft': 1.50, 'fu_mouthSmileRight': 1.50,
        'fu_mouthUpperUpLeft': .46, 'fu_mouthUpperUpRight': .46,
        'fu_mouthStretchLeft': .30, 'fu_mouthStretchRight': .30,
        'fu_cheekSquintLeft': 0.85, 'fu_cheekSquintRight': 0.85, 'fu_eyeSquintLeft': 0.70,
        'fu_eyeSquintRight': 0.70, 'fu_eyeBlinkLeft': 0.06, 'fu_eyeBlinkRight': 0.06,
        'fu_browInnerUp': .30, 'fu_tongueOut': .22,
    }, (-11, 4, 8)),
    'shocked': ('SHOCKED', {
        'fu_browInnerUp': 1.13, 'fu_browOuterUpLeft': 1.03, 'fu_browOuterUpRight': 1.03,
        'fu_eyeWideLeft': 1.03, 'fu_eyeWideRight': 1.03, 'fu_jawOpen': 0.84, 'fu_mouthFunnel': 0.45,
    }, (-3, 0, 0)),
    'contempt': ('CONTEMPT', {
        'fu_noseSneerLeft': 1.0, 'fu_mouthUpperUpLeft': 0.95, 'fu_mouthSmileLeft': 0.34,
        'fu_browDownLeft': 1.1, 'fu_eyeSquintLeft': 0.53, 'fu_mouthPressRight': 0.63,
        'fu_mouthLowerDownLeft': 0.26,
    }, (2, -3, -3)),
    'exasperated': ('EXASPERATED', {
        'fu_eyeLookUpLeft': 0.52, 'fu_eyeLookUpRight': 0.52, 'fu_browInnerUp': 1.22,
        'fu_eyeWideLeft': 0.25, 'fu_eyeWideRight': 0.25,
        'fu_mouthFrownLeft': 0.59, 'fu_mouthFrownRight': 0.59, 'fu_mouthShrugUpper': 0.35,
        'fu_mouthShrugLower': 0.30,
    }, (-4, 2, 4)),
}

VIEWS = {'front': 0, 'three_quarter': 38, 'profile': 90}

RIG_CHECKS = {
    'viseme_aa': ('AA / OPEN VOWEL', {'viseme_aa': 1.0}, (0, 0, 0)),
    'viseme_pp': ('PP / CLOSED LIPS', {'viseme_PP': 1.0}, (0, 0, 0)),
    'viseme_ff': ('FF / TEETH ON LOWER LIP', {'viseme_FF': 1.0}, (0, 0, 0)),
    'blink': ('FULL BLINK', {'fu_eyeBlinkLeft': 1.0, 'fu_eyeBlinkRight': 1.0}, (0, 0, 0)),
}
