# Dr. Mehta caricature lab

All Blender work runs on GitHub-hosted Actions. The public source scene is copied from `cybium/viva-render-farm` (blob `731bcc3faf5c015c410ff22cc9958497364472a2`). It uses MakeHuman CC0 system assets, community faceunits01 and visemes02 targets (Mika Suominen, CC0), and Poly Haven CC0 props. Owner-provided style frames are reference only and are excluded from the public repository.

## Repeatable build

Dispatch the `Caricature lab` workflow with `v4_clay_hybrid`. A `full` run builds the asset, renders three 1024 px portraits and eight 1024 px expressions in parallel, and assembles the labelled expression sheet. `preview` gives a smaller set of faster render checks; `probe` measures and renders the original template; `rig_check` renders three visemes and a full blink. Run `scripts/review_compare.py <workspace> <downloaded-run-folder>` locally to pair the render PNGs with the private reference frames.

`variants/*.json` supplies the sculpt and grooming settings. The bake rebuilds the visible bust topology, copies UVs and skin weights, and runs the same sculpt over the neutral mesh and each selected morph. The moustache samples barycentric points on the moving upper-lip skin, and the brows sample the moving brow zone. The eight eye-look channels are independent rotations on the two eyeballs. Channel counts are across the relevant meshes: a consumer should apply matching names on each skinned mesh, rather than assume every shape is on `Professor_Body`. The generated GLB checks its actual morph names, bind joints, jaw-open movement and triangle count.

## Run log

- [48421809093](https://github.com/cybium/viva-caricature-lab/actions/runs/48421809093): measured template landmarks and rendered front/profile references. Source eye gaze shapes on the eye mesh had no movement; the build synthesises the eight independent gaze channels.
- [48422991460](https://github.com/cybium/viva-caricature-lab/actions/runs/48422991460): first V1 build exposed static brow attachments in the export gate. The sculpted brows initially sampled the inactive forehead above the source brow morphs.
- [48423202082](https://github.com/cybium/viva-caricature-lab/actions/runs/48423202082): the lower skin sample still missed the brow actions. Switched the new mesh to the original eyebrow proxy, whose five expression shapes are populated.
- [48423524223](https://github.com/cybium/viva-caricature-lab/actions/runs/48423524223): GLB passed at 32,428 triangles, but the five renders failed review. Accessories landed below their landmarks, the skull obscured the hair, and the nose/mouth warped where the sculpt mistook the lip for the nose.
- [48423944845](https://github.com/cybium/viva-caricature-lab/actions/runs/48423944845): rendered and measured the modifier-free authoring neutral. The enabled authoring morphs put the actual eyes ~47 mm above the raw mesh coordinates. The build now samples neutral and each target through the dependency graph and sculpts against the measured authoring-neutral landmarks.
- 48424430233 / 48424436643: fitting improved, but the rendered neutral revealed that the exporter's new morphs all had weight 1. Added explicit zero defaults and a GLB assertion.
- 48425090665 / 48425097625 and 48425632636 / 48425638805: full proofs for both variants; improved frame clearance, curl volume and grain, eye aperture and warm-brown skin. The full proofs also exposed a seam in the paired brow-down expression; corrected its central deltas without losing motion at the outside of the brows.
- Initial review assets: [V1 rounded, 48426060213](https://github.com/cybium/viva-caricature-lab/actions/runs/48426060213) and [V4 clay hybrid, 48426075478](https://github.com/cybium/viva-caricature-lab/actions/runs/48426075478). Both passed the export gate; lead review rejected V4 on likeness, apparent age, skin tone, hair, moustache and laugh. V1 is archived in this run and retired from dispatch.
- [48426523420](https://github.com/cybium/viva-caricature-lab/actions/runs/48426523420): inspected V4's AA, PP, FF and full blink at 1024 px. The eyelids close and all three lip shapes stay visible beneath the moustache. FF still reads mainly as a thin line of teeth.

## V4 likeness revision

The source scene already has age and proportion authoring keys. The checked-in `Production/ThirdParty` assets expose faceunits, visemes and proxy meshes; they do not include separate compatible macro target files to fit this face. The revision uses measured landmark displacements across the neutral and expression meshes. Hair ridges are sculpted into one closed radial surface fitted to the head; the moustache is a single fitted surface driven by the upper lip and cheek triangles.

- [48429062418](https://github.com/cybium/viva-caricature-lab/actions/runs/48429062418): first resculpt corrected the skin hue and exposed the upper tooth row. The comparison rejected the block-like hairline and brow clipping in surprise.
- [48430289325](https://github.com/cybium/viva-caricature-lab/actions/runs/48430289325): reprojected the moving brows onto the face and opened the ear notch. The comparison still showed a cap-like top, excessive periodic skin shading and tooth proxy penetration in the wide laugh.

## Round 2 — likeness, age, hair and mouth

The scene still contains MakeHuman's authoring shapes (`age_old`, `face_nose_width_incr`, `face_chin_incr`, `face_lips_incr`, `face_mouth_width_incr`, `face_cheekbones_incr`, `face_ear_size_incr`, `face_forehead_incr`, `face_jaw_width_decr`) even though `ThirdParty` ships no separate macro files. `probe` now writes `authoring_deltas.npz`, a 0–1 delta for every authoring key; the variant sets the chosen values under `"authoring"` and the build applies them to `Professor_Body` before the bake. This is the only route to move the skeleton, mouth and nose without hand-guessing fields.

The sculpt now lengthens the head (z 1.31), widens and lowers the jowls, drops the lower face, builds an alar base with separate tip and wing balls, adds orbital rims, cheek hollows, nasolabial/marionette folds, crow's feet, a soft chin roll and a double-chin fold. Lateral face fields are masked away from the mouth so the lips keep their width. Ears turn 52° and flare 26 mm so they read from the front.

Skin is a warm umber vertex tint with warmer cheeks/nose, vermilion (not purple) lips, nostril, lash-line, fold and stubble shadows; SSS is 0.025. The render uses a warmer key and a 0.09 ambient.

Hair is one closed radial cap with six swept locks, an asymmetric part, a scalloped fringe and fuller sides, salt-and-pepper vertex colour and a 512² tangent strand map whose U follows the lock phase. The experimental voxel-fused ribbon groom was tried and rejected: the remesh produced a melted, shredded surface. Moustache and brows are each one 16-sided lofted clay mass anchored to the moving upper lip and to the brow proxy, with their own carved-strand normal maps. The moustache bottom sits at the mouth line, so the upper arch is visible in the laugh.

Eyes needed three separate fixes: the per-side spherical correction was using the +X eye centre for both eyes; the iris now has an explicit domed disc built onto the eyeball and the disc copies the eyeball's own skin weights; the iris paint and disc are placed inside the aperture. The glasses were too low (the eyes sat above the lenses); they now cover the eye, with a taller lens and thicker bronze frame, and the arm is clamped outside the temple for every point except the hinge and ear tip.

- [48433910119](https://github.com/cybium/viva-caricature-lab/actions/runs/48433910119): probe dump of the authoring deltas.
- [48436822753](https://github.com/cybium/viva-caricature-lab/actions/runs/48436822753): build failed because two brow objects were exported; a face-index bug had left one brow unbuilt.
- [48437056817](https://github.com/cybium/viva-caricature-lab/actions/runs/48437056817), [48438295897](https://github.com/cybium/viva-caricature-lab/actions/runs/48438295897): first full resculpt; the mirrored eyeball correction and brow indexing were fixed. Still read young/East Asian because the nose and lower face were under-modelled.
- [48439368988](https://github.com/cybium/viva-caricature-lab/actions/runs/48439368988) … [48441938260](https://github.com/cybium/viva-caricature-lab/actions/runs/48441938260): authoring deltas, stronger folds, alar/tip balls, larger eyes, thicker features; the hair was still a periodic corduroy cap.
- [48442441078](https://github.com/cybium/viva-caricature-lab/actions/runs/48442441078) … [48445695197](https://github.com/cybium/viva-caricature-lab/actions/runs/48445695197): strand normal maps, a fused ribbon groom (rejected after [48444458976](https://github.com/cybium/viva-caricature-lab/actions/runs/48444458976)), explicit iris discs, taller glasses, grey moustache.
- [48446192152](https://github.com/cybium/viva-caricature-lab/actions/runs/48446192152) … [48453965655](https://github.com/cybium/viva-caricature-lab/actions/runs/48453965655): upper tooth arch in the lip opening, glasses arms outside the temple, eye size and laugh tuning.
- [48454470045](https://github.com/cybium/viva-caricature-lab/actions/runs/48454470045): first full proof with the final teeth and eye discs. The wide laugh showed two small dark cheek marks from the tilted head crossing the spectacle arm.
- [48455613166](https://github.com/cybium/viva-caricature-lab/actions/runs/48455613166): a front-facing laugh clears those cheek marks; the upper arch stays visible.
- [48456023664](https://github.com/cybium/viva-caricature-lab/actions/runs/48456023664): final full proof, 34,848 tris, 52 faceunits, 15 visemes, 54 joints, jaw-open delta present. Round-2 deliverables in `scratchpad/caricature/round2`.

Honest remaining limits: the groom is a sculpted swept cap rather than the reference's loose S-curls; the skin is smoother than the reference clay; the laugh shows the upper arch but its eyes are nearly shut and the expression is less open than the reference; ear detail and the exact nose silhouette are stylised rather than matched.
