# NWO Asset Browser — agent guide

A Windows desktop tool, made for New Wiki Order (NWO) wiki renders, that reads game files directly (Ratchet & Clank games now; more games later): an asset browser with an interactive 3D model, level and Flash UI viewer, plus exporters (glTF/GLB/OBJ, FBX/USD/.blend through Blender, and a validated research Blender pipeline). The code is the Python package `nwo/`.

It reads fourteen games. The folder or disc image picked as the source decides which one (`nwo/games/`, [docs](docs/rift-apart.md#how-the-browser-picks-the-game)):

- **Ratchet & Clank: Rift Apart (active):** the PS5 game, read from its Steam PC install (`toc`, `dag`, `d/`). Models, textures, skeletal animation and model export. The viewer and Blender exports draw the game's own translated material programs ([docs](docs/rift-apart.md#in-the-viewer)), with a labelled preview where a program does not translate; everything else is greyed out ([docs](docs/rift-apart.md)).
- **Ratchet & Clank (PS4, 2016) (maintained, no active work):** the extracted `CUSA01073` archive. It has every feature, including levels, Flash UI, animation and the research pipeline. Its game-file tests run against the local archive through `RC2016_RESEARCH` (see Testing). Do not start new 2016 decode, capture or shader work unless asked.
- **Ratchet & Clank Future: Tools of Destruction, Quest for Booty, A Crack in Time, All 4 One, Full Frontal Assault and Into the Nexus (PS3, new):** an RPCS3 title folder (`dev_hdd0/game/NPUA80965`, `NPUA80145`, `NPUA80966`, `NPUA80695`, `NPUA80642`, `NPUA80908`) or a disc copy's `PS3_GAME`, read in place; one `Game` record per title (`rcf_tod`, `rcf_qfb`, `rcf_acit`, `rcf_a4o`, `rcf_ffa`, `rcf_itn`) on one reader, which handles both the old engine (ToD, QfB) and the new (ACiT, A4O, FFA, ItN). Models, textures, skeletal animation and model export; materials are a labelled albedo and normal preview, except the later games' materials that carry their own fragment programs, which the viewer draws translated ([docs](docs/ps3.md#materials-with-their-own-programs)), and Tools of Destruction's mobys and ties, drawn with the programs of its decrypted executable ([docs](docs/ps3.md#tools-of-destructions-shaders)). The reader (`nwo/games/luna/`) is a port of ReLunacy (GPL-3.0): every module ported from it names ReLunacy and the files it follows, and docs/ps3.md credits its researchers. Full Frontal Assault is checked on its trial (`NPUA80642`), the only copy on the development machine.
- **Ratchet & Clank, Going Commando, Up Your Arsenal and Deadlocked (PS2, new):** a disc image, read in place; one `Game` record per title (`ps2_rac1` to `ps2_rac4`) on one reader (`nwo/games/ps2/`), written from Wrench (GPL-3.0-or-later) and OpenRAC's notes (MIT): every module names what it follows. Models, textures, skeletal animation, export and levels in the level viewer (the games' own vertex light); model materials are a labelled texture preview ([docs](docs/ps2.md)).
- **Size Matters (PS2, PSP) and Secret Agent Clank (PSP) (new):** a disc image, read in place; one `Game` record per disc (`sm_ps2`, `sm_psp`, `sac_psp`) on one reader (`nwo/games/hig/`), written from the PS2 executable's named functions. Models, textures, export with skeletons and levels in the level viewer (the games' own vertex light); no clips. Model materials are a labelled texture preview ([docs](docs/hig.md)). Secret Agent Clank on PS2 has other files and is not read.

 Its history and evidence live in the local-only `Research/` folder inside this checkout; it is gitignored and never committed (index and sorting rules: [Research/research.md](Research/research.md)).

## Layout

| Path | Contents |
| --- | --- |
| `nwo/app/` | Entry point, main window, batch runners, theme and settings, browser UI, background workers, saved-result catalog |
| `nwo/viewer/` | OpenGL viewport, GLSL shading, textures and per-graph material rules, animation playback, model loader |
| `nwo/levels/` | `.level`/`.zone` decoders and the level viewer |
| `nwo/research/` | Read-only corpus structural hypotheses and [research reports](docs/research.md) |
| `nwo/flash/` | Scaleform GFX renderer, Flash UI tab, planet-map export |
| `nwo/export/` | Portable model export and the Blender conversion script |
| `nwo/formats/` | Archive, index, model, skeleton, texture, material and animation decoders |
| `nwo/games/` | The game seam: folder detection, per-game capabilities and hooks, the R&C 2016 adapter, the Rift Apart PC reader (`rcra/`, [docs](docs/rift-apart.md)) the PS3 reader (`luna/`, a ReLunacy port, [docs](docs/ps3.md)), the PS2 reader (`ps2/`, [docs](docs/ps2.md)) and the High Impact Games reader (`hig/`, [docs](docs/hig.md)) |
| `nwo/shaders/` | Materialgraph shader analysis: GCN decoder, translation, families, Blender node emission and validation; the DXBC reader and SM5 translator for Rift Apart programs (`dxbc.py`, `sm5.py`) |
| `nwo/pipeline/` | Research Blender pipeline (`run.py` CLI, `builder.py` in Blender), deferred BRDF (`game_shader.py`), scene defaults, lighting, profiles, weapon profile data (`weapons/`) |
| `assets/` | Shared review lighting (JSON + CC0 HDRI) and the captured game-view tables |
| `third_party/` | ALERT `dat1lib` (GPL-3.0, weapon config links) and opengnm `gcn_types.h` (MIT) |

Before changing a subsystem, read the section of its doc that covers the code you are touching: [viewer](docs/viewer.md), [levels](docs/levels.md), [pipeline](docs/pipeline.md), [animation](docs/animation.md), [shading](docs/shading.md), [Rift Apart](docs/rift-apart.md), [PS3](docs/ps3.md), [PS2](docs/ps2.md), [Size Matters](docs/hig.md). The code is the source of truth when a doc and the code disagree; fix the doc.

## Working rules

- Diagnose a failure from its log before retrying; prefer targeted inspection and deterministic checks over long trial loops, and reuse validated mappings and scripts.
- Never add game data to the repository: no extracted assets, `.model`/`.texture`/`.material` files, DDS or PNG exports, renders, `.blend` outputs, reports or logs. It holds code, small configuration/profile data, docs and the CC0 HDRI.
- Nothing writes into the tracked repository or the source folders. Runtime output goes to the user's output root, caches to `.cache/` (ignored), settings to `%APPDATA%/NWO Asset Browser/`. Scripts, smoke tests and manual runs must pass an explicit `--output-root` (or `APPDATA`), never the default: a folder under `Research/<category>/<YYYY-MM-DD>_<topic>/` (categories in [Research/research.md](Research/research.md)); Rift Apart research goes under `Research/rift-apart/<category>/<YYYY-MM-DD>_<topic>/`, PS2 research under `Research/ps2/<category>/<YYYY-MM-DD>_<topic>/` (reference projects in `Research/ps2/tooling/`), PS3 research under `Research/ps3/<category>/<YYYY-MM-DD>_<topic>/` (the pinned ReLunacy reference copy is in `Research/ps3/tooling/`). The session scratchpad is too long a path for `run.py`.
- Paths such as `Research/.../`, `decodes/...` or `*_DECODE.md` in code comments and evidence strings cite notes in the local `Research/` folder. They are provenance, not files in git; do not link them from tracked docs.
- Never present an inferred shader or lighting value as decoded game data. Keep unknown parameters, runtime tints, time-driven terms and VFX as visible limitations.
- Many tracked files are CRLF. Keep each file's line endings (check and write with Python, never `sed`); `git diff --stat` must show only the lines you meant to change. Count `b'\r\n'` against lone `b'\n'` in bytes (`grep -c` is unreliable here), open files for writing with `newline=''` or in binary mode, and write patch scripts with the Write tool rather than Bash heredocs (backslashes get mangled).
- For GUI checks never screenshot the desktop (`ImageGrab`); check Tk widget geometry or use the viewer's GL `capture_png`.

## Shading and textures (R&C 2016 only)

Equations, slot meanings and graph families are in [shading](docs/shading.md); these are the traps. They apply to the 2016 game only; Rift Apart has its own rule below.

- Texture colourspace follows the native DXGI format, not the filename; normals are always Non-Color; alpha is linear data.
- `_c` alpha is a self-lit mask, never transparency. `_n` is a DirectX tangent normal at strength 1.0 without a green flip.
- Opaque surfaces use the game's deferred BRDF (`nwo/pipeline/game_shader.py`, the viewer's `nwo/viewer/shading.py`) with metallic 0. Never tune shading by eye: every term must trace to decoded data or be labelled as a preview.
- Blend and cull come from the `.material` flags word (`nwo/pipeline/render_state.py`). Glass, energy and VFX forward materials only have the specific decoded rules in the docs.
- Rift Apart materials come from their own translated programs ([docs](docs/rift-apart.md#material-graph-shaders)), never from per-material hand decoding; engine inputs a material does not own are bound in one labelled profile (`nwo/games/rcra/shaders.py`). Never apply 2016 material rules, graph translations, slot meanings or the 2016 BRDF to Rift Apart.
- PS3 materials that carry their own RSX fragment programs (shader class 0x13, new engine) are drawn with them, translated (`nwo/games/luna/programs.py`, engine inputs in one labelled profile in `nwo/viewer/luna_glsl.py`). Tools of Destruction's mobys and ties are drawn with the programs of its decrypted `EBOOT.elf`, when present (`nwo/games/luna/executable.py`, inputs in `nwo/viewer/luna_tod.py`); their exports carry the same programs split into surface terms (`nwo/games/luna/recipe.py`, [docs](docs/ps3.md#in-exports)). Every other PS3 material stays the labelled albedo and normal preview until the programs in the games' executables are translated; never apply 2016 or Rift Apart rules to them. The same holds for the PS2 texture preview.
- New viewer material rules must be mirrored in the Blender front-end (`materials.viewer_graph_rule`, `game_shader.apply_viewer_graph_rule`) and checked by `nwo/shaders/validation.py`.

## Pipeline

Details and CLI options are in [pipeline](docs/pipeline.md); these are the traps.

- Keep native Y-up values for numerical checks; apply the presentation basis to displayed objects only.
- Build a candidate `.blend`, reopen and validate it in a separate Blender process, then promote atomically. One failed model must not discard the other results.
- Lighting defaults are review lighting, not game lighting; the captured Veldin look is opt-in. Missing Cycles or HDRI must fail loudly; never edit global Blender preferences.
- Any code change invalidates cached builds (`run.py` fingerprints the package); that is intended.

## Testing

Run from the repository root (`python -m pip install ruff` once). Scale the checks to the change:

- **Default:** ruff, the tests for the code you touched (its own test module plus any that exercise the same functions), and one real-archive check of the affected asset (viewer render, export, or a pipeline build with reopen validation). This is enough to commit and push.
- **Full suite** (the unittest command below): only when the change touches shared code broadly, such as archive/format decoders, the shared BRDF or lighting, the viewport or shading plumbing used by every material, the pipeline driver, or a refactor across modules. A new or changed per-graph rule is not broad.
- Don't rerun a check that already passed on the same code, and don't hold a commit for a failure in another session's uncommitted changes; name it in the report.

```bash
python -m unittest discover -s tests -t .
python -m ruff check nwo tests
```

- Headless GUI smoke tests (Tkinter, background workers) run under a timeout, must not set the `'source'` setting (it starts a scan that can stall the run), and use a temporary `APPDATA`.
- Tests that need game files read `RC2016_RESEARCH` (the R&C 2016 archive folder, `CUSA01073`) `RCRA_GAME` (the Rift Apart install folder) or `RCF_TOD_GAME` / `RCF_QFB_GAME` / `RCF_ACIT_GAME` / `RCF_A4O_GAME` / `RCF_ITN_GAME` (the title folders of Tools of Destruction, Quest for Booty, A Crack in Time, All 4 One and Into the Nexus) or `RAC1_ISO` / `RAC2_ISO` / `RAC3_ISO` / `RAC4_ISO` (the PS2 disc images) or `RACSM_PS2_ISO` / `RACSM_PSP_ISO` / `SAC_PSP_ISO` (Size Matters and Secret Agent Clank) and skip without them; tests that need saved evidence read `Research/` and skip when it is absent.
- **The R&C 2016 archive is available locally again.** Set `RC2016_RESEARCH` to its `CUSA01073` folder and run the 2016 real-archive checks (the one-asset check, the scan, the pipeline build) like any other. `Research/rc2016-pending-tests.txt` lists checks logged while it was gone; run them when the work touches that code. The `source` setting may still point at an old path.
- Changes to the archive, index or model-listing code also need a scan (`python nwo/pipeline/run.py --extracted-root <game> --output-root <folder> --blender <blender.exe> --list-models-json <file>`). Changes to the Rift Apart reader need `python -m nwo.games.rcra.inspect --game <install> --output-root <folder> --summary --verify`, and changes to the PS3 reader `python -m nwo.games.luna.inspect --game <title folder> --output-root <folder> --summary --verify`, and changes to the PS2 reader `python -m nwo.games.ps2.inspect --game <disc image> --output-root <folder> --summary --verify`, and changes to the High Impact Games reader the same with `nwo.games.hig.inspect`.
- Changes to shared code reached through the game seam (`viewer/loader.py`, `export/models.py`, `app/window.py`) need the tests for every game (`tests/test_games.py`, the `test_rcra_*` and `test_luna_*` modules the `test_ps2_*` modules and `tests/test_hig_game.py`). Blender-side modules (`builder.py`, `game_shader.py`, weapon merges) only import inside Blender.

## Git and GitHub

- Remote: `https://github.com/tvh92/nwo-asset-browser` (public), branch `main`. The user leaves git management to agents. No force-pushes or history rewrites.
- Check `git status` at the start of a task. Several sessions can share this checkout, so staged and modified files are often not yours: commit only your own paths (`git commit -o <paths>`, or a temporary `GIT_INDEX_FILE` when a file mixes your hunks with another session's), never a plain `git commit -a`. After a change passes its tests, commit it as a focused commit with a clear message and push.
- `.gitattributes` stores files byte for byte (`* -text`); keep it, because `run.py` hashes its own sources.
- Keep docs in step with behaviour: reference style, no dated change logs, no personal paths or machine-specific locations.
