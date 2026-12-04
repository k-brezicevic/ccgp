# CCGPTools (UE 5.8 plugin)

- `CCGPTools` (runtime): `FAnimNode_CCGPBodySex`, the **CCGP Body Sex** anim node. It adds weight x offset to the
  listed bones' local translations, with weight = the skeletal mesh component's `Body_Sex` morph target value. It
  makes the skeleton of `SKM_CCGP_Base` follow the `Body_Sex` morph target (male -> female joints).
- `CCGPToolsEditor`: the anim graph node and the `CCGPSetup` (meshes, skin, eye, brow, lash and hair textures and materials, post-process anim
  blueprint) and `CCGPCharacter` (character blueprint) commandlets (see the main README).

Install into a C++ project by linking (or copying) this folder to `<project>/Plugins/CCGPTools`, then build the
editor target with the editor closed, e.g.

```
mklink /J <project>\Plugins\CCGPTools <repo>\unreal\CCGPTools
"<UE>\Engine\Build\BatchFiles\Build.bat" <Project>Editor Win64 Development -Project=<project>.uproject -WaitMutex
```

With UE 5.8 from the launcher, a project that enables the `VisualStudioTools` plugin fails to build from the command
line (its module rules are missing from the installed engine): add `-DisablePlugin=VisualStudioTools` to the build.
Animation blueprints using the node need the plugin in the project (a packaged game only needs the runtime module).
