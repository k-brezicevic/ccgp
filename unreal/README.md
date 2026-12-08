# CCGPTools (UE 5.8 plugin)

- `CCGPTools` (runtime): `FAnimNode_CCGPBodySex`, the **CCGP Body Joints** anim node. It adds weight x offset to
  the listed bones' local translations, with weight = the skeletal mesh component's value for its morph target
  (`MorphTarget`; may be negative). It makes the skeleton of `SKM_CCGP_Base` follow `Body_Sex` (male -> female
  joints) and `Body_Height` (the longer / shorter bones), one node each.
  `FAnimNode_CCGPFaceGuard`, the **CCGP Face Guard** anim node: rewrites the ARKit expression curves on the pose
  (tongueOut in two stages with the jaw opened for it, mouthClose capped by jawOpen, funnel + pucker capped) so the
  morph targets never push the face through itself.
  `UCCGPFunctionLibrary`: **CCGP Set Expression** / **CCGP Set Expressions** (set an expression morph target and the
  same-named Head material parameter that weights the wrinkle maps), **CCGP Head Material** and **CCGP Set Hair**
  (a groom component's style, colours and Body Sex: `UCCGPHairSet` / `DA_CCGP_Hair`, the `ECCGPHairStyle`,
  `ECCGPHairColor` and `ECCGPLockColor` menus, `HairLength` through the groom's Hair Length Scale, and `BodySex`:
  the style's female groom from 0.5, or the experimental hair deformer's blend), and `UCCGPGroomComponent` (a groom component that keeps `HairLength` and
  `BodySex` and applies them again when UE resets them: a new groom asset, a new deformer instance).
- `CCGPToolsEditor`: the **CCGP** tab of the Blueprint editor (in a blueprint with variables in the `CCGP` / `CCGP|...`
  categories, such as `BP_ThirdPersonCharacter`, those class defaults get their own tab next to Details and Details
  no longer shows them; the tab opens by itself, also from Window), the **CCGP** tab of the level editor (the same for
  the selected CCGP characters in the level, next to the level Details), **CCGP Screenshot** (Ctrl+Shift+F12 in any
  editor window, Tools > CCGP Screenshot, or the console command `CCGP.Screenshot [all]`: saves the active editor
  window, viewports included, as `<project>/Saved/CCGPScreenshots/CCGP_<date>_<time>.png`), the anim graph nodes and the `CCGPSetup` (meshes, skin, eye, brow, lash, hair and mouth textures and materials, expression
  wrinkle maps driven by Material curves, post-process anim blueprint, face test animation, hair grooms) and `CCGPCharacter` (character blueprint) commandlets (see the main README).

Install into a C++ project by linking (or copying) this folder to `<project>/Plugins/CCGPTools`, then build the
editor target with the editor closed, e.g.

```
mklink /J <project>\Plugins\CCGPTools <repo>\unreal\CCGPTools
"<UE>\Engine\Build\BatchFiles\Build.bat" <Project>Editor Win64 Development -Project=<project>.uproject -WaitMutex
```

With UE 5.8 from the launcher, a project that enables the `VisualStudioTools` plugin fails to build from the command
line (its module rules are missing from the installed engine): add `-DisablePlugin=VisualStudioTools` to the build.
The plugin enables UE's `HairStrands`, `AlembicHairImporter` and `DeformerGraph` plugins (the grooms, the experimental
hair deformers).
Animation blueprints using the node need the plugin in the project (a packaged game only needs the runtime module).
