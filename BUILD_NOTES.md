# Dr. Mehta caricature lab

All Blender work runs on GitHub-hosted Actions. The public source scene is copied from `cybium/viva-render-farm` (blob `731bcc3faf5c015c410ff22cc9958497364472a2`). It uses MakeHuman CC0 system assets, community faceunits01 and visemes02 targets (Mika Suominen, CC0), and Poly Haven CC0 props. Owner-provided style frames are reference only and are excluded from the public repository.

## Repeatable build

Dispatch the `Caricature lab` workflow with `v1_rounded` or `v4_clay_hybrid`. A `full` run builds the asset, renders three 1024 px portraits and eight 1024 px expressions in parallel, and assembles the labelled expression sheet. `preview` gives a smaller set of faster render checks; `probe` measures and renders the original template.

`variants/*.json` supplies the sculpt and grooming settings. The bake rebuilds the visible bust topology, copies UVs and skin weights, and runs the same sculpt over the neutral mesh and each selected morph. The moustache samples barycentric points on the moving upper-lip skin, and the brows sample the moving brow zone. The eight eye-look channels are independent rotations on the two eyeballs. Channel counts are across the relevant meshes: a consumer should apply matching names on each skinned mesh, rather than assume every shape is on `Professor_Body`. The generated GLB checks its actual morph names, bind joints, jaw-open movement and triangle count.

## Run log

- [48421809093](https://github.com/cybium/viva-caricature-lab/actions/runs/48421809093): measured template landmarks and rendered front/profile references. Source eye gaze shapes on the eye mesh had no movement; the build synthesises the eight independent gaze channels.
- [48422991460](https://github.com/cybium/viva-caricature-lab/actions/runs/48422991460): first V1 build exposed static brow attachments in the export gate. The sculpted brows initially sampled the inactive forehead above the source brow morphs.
- [48423202082](https://github.com/cybium/viva-caricature-lab/actions/runs/48423202082): the lower skin sample still missed the brow actions. Switched the new mesh to the original eyebrow proxy, whose five expression shapes are populated.
