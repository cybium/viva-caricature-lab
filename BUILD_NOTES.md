# Dr. Mehta caricature lab

All Blender work runs on GitHub-hosted Actions. The public source scene is copied from `cybium/viva-render-farm` (blob `731bcc3faf5c015c410ff22cc9958497364472a2`). It uses MakeHuman CC0 system assets, community faceunits01 and visemes02 targets (Mika Suominen, CC0), and Poly Haven CC0 props. Owner-provided style frames are reference only and are excluded from the public repository.

## Repeatable build

Dispatch the `Caricature lab` workflow with `v1_rounded` or `v4_clay_hybrid`. A `full` run builds the asset, renders three 1024 px portraits and eight 1024 px expressions in parallel, and assembles the labelled expression sheet. `preview` gives a smaller set of faster render checks; `probe` measures and renders the original template; `rig_check` renders three visemes and a full blink.

`variants/*.json` supplies the sculpt and grooming settings. The bake rebuilds the visible bust topology, copies UVs and skin weights, and runs the same sculpt over the neutral mesh and each selected morph. The moustache samples barycentric points on the moving upper-lip skin, and the brows sample the moving brow zone. The eight eye-look channels are independent rotations on the two eyeballs. Channel counts are across the relevant meshes: a consumer should apply matching names on each skinned mesh, rather than assume every shape is on `Professor_Body`. The generated GLB checks its actual morph names, bind joints, jaw-open movement and triangle count.

## Run log

- [48421809093](https://github.com/cybium/viva-caricature-lab/actions/runs/48421809093): measured template landmarks and rendered front/profile references. Source eye gaze shapes on the eye mesh had no movement; the build synthesises the eight independent gaze channels.
- [48422991460](https://github.com/cybium/viva-caricature-lab/actions/runs/48422991460): first V1 build exposed static brow attachments in the export gate. The sculpted brows initially sampled the inactive forehead above the source brow morphs.
- [48423202082](https://github.com/cybium/viva-caricature-lab/actions/runs/48423202082): the lower skin sample still missed the brow actions. Switched the new mesh to the original eyebrow proxy, whose five expression shapes are populated.
- [48423524223](https://github.com/cybium/viva-caricature-lab/actions/runs/48423524223): GLB passed at 32,428 triangles, but the five renders failed review. Accessories landed below their landmarks, the skull obscured the hair, and the nose/mouth warped where the sculpt mistook the lip for the nose.
- [48423944845](https://github.com/cybium/viva-caricature-lab/actions/runs/48423944845): rendered and measured the modifier-free authoring neutral. The enabled authoring morphs put the actual eyes ~47 mm above the raw mesh coordinates. The build now samples neutral and each target through the dependency graph and sculpts against the measured authoring-neutral landmarks.
- 48424430233 / 48424436643: fitting improved, but the rendered neutral revealed that the exporter's new morphs all had weight 1. Added explicit zero defaults and a GLB assertion.
- 48425090665 / 48425097625 and 48425632636 / 48425638805: full proofs for both variants; improved frame clearance, curl volume and grain, eye aperture and warm-brown skin. The full proofs also exposed a seam in the paired brow-down expression; corrected its central deltas without losing motion at the outside of the brows.
- Final review assets: [V1 rounded, 48426060213](https://github.com/cybium/viva-caricature-lab/actions/runs/48426060213) and [V4 clay hybrid, 48426075478](https://github.com/cybium/viva-caricature-lab/actions/runs/48426075478). Each GLB has 37,345 triangles, 16 material primitives, 53 joints, 52 facial channels across the skinned meshes, and 15 visemes. Both ship with neutral morph weights. V4 keeps the template nose proportions and packs UV-attached skin normal and roughness textures.
- [48426523420](https://github.com/cybium/viva-caricature-lab/actions/runs/48426523420): inspected V4's AA, PP, FF and full blink at 1024 px. The eyelids close and all three lip shapes stay visible beneath the moustache. FF still reads mainly as a thin line of teeth.

The reference has softer curl transitions and stronger forehead folds than these busts. The profile still exposes a patch of smooth hair backing and a hard neck shading transition; the neutral eyelids read a little stern. The bust is already close to the proposed full-character triangle budget. Unity import, timed dialogue, and Android performance remain to be tested.
