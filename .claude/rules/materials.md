---
paths:
  - "nwo/shaders/**"
  - "nwo/viewer/**"
  - "nwo/pipeline/**"
  - "nwo/games/**"
  - "nwo/export/**"
  - "nwo/formats/texture.py"
  - "nwo/formats/material*.py"
---

# Materials and shading

Equations, slot meanings and graph families are in [shading](../../docs/shading.md); these are the traps.

## R&C 2016 only

- Texture colourspace follows the native DXGI format, not the filename; normals are always Non-Color; alpha is linear data.
- `_c` alpha is a self-lit mask, never transparency. `_n` is a DirectX tangent normal at strength 1.0 without a green flip.
- Opaque surfaces use the game's deferred BRDF (`nwo/pipeline/game_shader.py`, the viewer's `nwo/viewer/shading.py`) with metallic 0. Never tune shading by eye: every term must trace to decoded data or be labelled as a preview.
- Blend and cull come from the `.material` flags word (`nwo/pipeline/render_state.py`). Glass, energy and VFX forward materials only have the specific decoded rules in the docs.
- New viewer material rules must be mirrored in the Blender front-end (`materials.viewer_graph_rule`, `game_shader.apply_viewer_graph_rule`) and checked by `nwo/shaders/validation.py`.

## Rift Apart, PS3 and PS2

- Rift Apart materials come from their own translated programs ([docs](../../docs/rift-apart.md#material-graph-shaders)), never from per-material hand decoding; engine inputs a material does not own are bound in one labelled profile (`nwo/games/rcra/shaders.py`). Never apply 2016 material rules, graph translations, slot meanings or the 2016 BRDF to Rift Apart.
- PS3 materials that carry their own RSX fragment programs (shader class 0x13, new engine) are drawn with them, translated (`nwo/games/luna/programs.py`, engine inputs in one labelled profile in `nwo/viewer/luna_glsl.py`). Tools of Destruction's mobys and ties are drawn with the programs of its decrypted `EBOOT.elf`, when present (`nwo/games/luna/executable.py`, inputs in `nwo/viewer/luna_tod.py`); their exports carry the same programs split into surface terms (`nwo/games/luna/recipe.py`, [docs](../../docs/ps3.md#in-exports)). Every other PS3 material stays the labelled albedo and normal preview until the programs in the games' executables are translated; never apply 2016 or Rift Apart rules to them. The same holds for the PS2 texture preview.
