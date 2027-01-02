# NWO Asset Browser

A Windows desktop tool for browsing, viewing, rendering and exporting game assets, made by New Wiki Order (NWO) for wiki renders. It reads **Ratchet & Clank (PS4, 2016)** straight from the game's own archive, **Ratchet & Clank: Rift Apart** (the PS5 game, from its PC release) for models, textures, animation and model export, and **Ratchet & Clank Future: Tools of Destruction**, **Quest for Booty**, **A Crack in Time**, **All 4 One**, **Full Frontal Assault** and **Into the Nexus** (PS3, from an RPCS3 install or disc copy) for models, textures, animation and model export. It also reads the four PS2 games, **Ratchet & Clank**, **Going Commando**, **Up Your Arsenal** and **Deadlocked**, from disc images, for models, textures, animation and model export, and **Size Matters** (PS2, PSP) and **Secret Agent Clank** (PSP) for models, textures, animation and model export. See [Rift Apart](#rift-apart), [PS3 games](#ps3-games) [PS2 games](#ps2-games) and [Size Matters and Secret Agent Clank](#size-matters-and-secret-agent-clank).

The features below are for R&C 2016, which is now in maintenance only; active development is on Rift Apart.

- **Models:** a searchable tree of all ~7,000 models with an interactive 3D view (Shaded, Textured, Solid, Wireframe), looks/LODs, skeletal animation playback and model details: the viewer shading rule of each material, and which levels and zones place the model. Light it with a viewer rig or the shared review HDRI, which predicts the Blender review render. A Shading filter lists models whose material graphs have no decoded rule.
- **Grid view:** the model list as a thumbnail grid of a folder or search result (rendered by a separate process and cached in the app's `.cache` folder); click a tile to open the model.
- **Layout:** every viewer can be arranged with the viewport beside its controls (Vertical) or above them (Horizontal); the dividers are draggable.
- **Textures:** every texture a model uses, or all ~19,000 in the archive, with channel preview, the models that use it, and export to the original `.texture`, DDS or PNG.
- **Levels:** loads a `.level` and shows its zones' model instances in a 3D level view; click a model to identify it and open it in the model view. F12 saves a numbered 4K screenshot in the output folder. It also runs as a standalone level viewer.
- **Flash UI:** renders the game's Scaleform menus and in-game planet maps, and exports them as PNG.
- **Export:** glTF/GLB (skeleton and clips included) and OBJ with no extra software. FBX, USD and `.blend` need Blender. An optional research pipeline builds validated Blender scenes using the game's deferred BRDF.

**No game data is included.** You need your own copy of the game:

- **R&C 2016:** a dump of the game (CUSA01073 or another region), extracted so that the archive folder (`Image0`, with `toc`, `layout.csv` and the archive files) is on disk.
- **Rift Apart:** the Steam PC install, the folder that holds `toc`, `dag` and `d\`. It is read in place, and nothing is written to it. Its GDeflate archives are decompressed with the install's own `dstoragecore.dll`.
- **Tools of Destruction, Quest for Booty, A Crack in Time, All 4 One, Full Frontal Assault, Into the Nexus (PS3):** the game's title folder in an RPCS3 install (`dev_hdd0\game\NPUA80965`, `NPUA80145`, `NPUA80966`, `NPUA80695`, `NPUA80642` and `NPUA80908`, or your region's), or a disc copy's `PS3_GAME`. It is read in place, and nothing is written to it.
- **Ratchet & Clank, Going Commando, Up Your Arsenal, Deadlocked (PS2):** a disc image (`.iso`). It is read in place, and nothing is written to it.
- **Size Matters, Secret Agent Clank (PS2 or PSP):** a disc image, the same way.
- **Jak and Daxter: The Precursor Legacy:** its data folder in an [OpenGOAL](https://opengoal.dev/) install (`active\jak1\data`), and **Jak II** in the same way (`active\jak2\data`). It is read in place, and nothing is written to it.

## Rift Apart

Pick the Rift Apart install as **Source** and the browser switches to that game; the window title names the game in use. Supported: the model tree and 3D view, skeletal animation (the model's animset clips and cutscene shots, played in the 3D view), the Textures tab, and model export to GLB, glTF and OBJ (FBX and USD through Blender) with skin weights and animation clips. The 3D view and the `.blend` export draw the game's own translated material programs; a material whose program does not translate shows a labelled preview from its base colour and normal map. Levels, Flash UI and the research pipeline are not available for Rift Apart yet. Details: [docs/rift-apart.md](docs/rift-apart.md).

## PS3 games

Pick a PS3 title folder as **Source**. Tools of Destruction, Quest for Booty, A Crack in Time, All 4 One, Full Frontal Assault and Into the Nexus are supported: every moby and tie of their levels (one entry per model, however many levels hold it), the 3D view with each character's own animation clips, the Textures tab, and model export to GLB, glTF and OBJ (FBX, USD and `.blend` through Blender) with skeletons, skin weights and clips. A character's bangles (armour sets, heads and other parts the game swaps) are its looks. The shading is a labelled preview from each material's albedo and normal map; in the later games, materials that carry their own shader are drawn with it in the 3D view. Tools of Destruction's characters, objects and scenery are too, once `EBOOT.BIN` is decrypted in RPCS3 (**Utilities**, **Decrypt PS3 Binaries**), which writes `EBOOT.elf` beside it. Its exports then carry them too: as node materials in a `.blend`, baked into the textures in the other formats. All but Tools of Destruction name their models, materials and textures themselves. Partial clips (arms, upper body, face) play alone or over a full clip you pick; levels are not available yet. The reader is a port of [ReLunacy](https://github.com/VELD-Dev/ReLunacy)'s. Details: [docs/ps3.md](docs/ps3.md).

## PS2 games

Click **Disc image…** and pick the `.iso`. The first open indexes the disc, which takes up to half a minute. Supported: characters, enemies, weapons, armours, level pieces and scenery in the 3D view with each character's own animation clips, the Textures tab, and model export to GLB, glTF and OBJ (FBX, USD and `.blend` through Blender) with skeletons, skin weights and clips. The 3D view lights a model as its level does, with its chrome and glass layers; exports carry the textures only. The level viewer shows whole levels with the terrain, scenery and placed objects in the game's own vertex light and fog, with moving skies, characters and plants; for Ratchet & Clank also the water, particles, point lights and objects the running level makes, and for Going Commando its open seas, rain and snow. Details: [docs/ps2.md](docs/ps2.md).

## Size Matters and Secret Agent Clank

Click **Disc image…** and pick the `.iso` of Size Matters or Secret Agent Clank, each on PS2 or PSP. Supported: characters, weapons, skins, level pieces, level ground and skies in the 3D view, their animation clips, the Textures tab, model export with skeletons, skin weights and clips, and whole levels in the level viewer with the games' own vertex light. See-through, additive and glowing materials are drawn as the games draw them (Secret Agent Clank on PS2: in levels only); the light on a single model is the viewer's. Details: [docs/hig.md](docs/hig.md).

## Jak and Daxter

Install the game in OpenGOAL, then pick `<install>\active\jak1\data` as **Source**. Supported so far: characters and objects at rest in the 3D view, the Textures tab, and the levels' terrain, scenery, foliage, sky, sea, pools and particles in the level viewer, lit as at noon in the game, with the objects, characters and patrolling enemies the levels place. `levels/whole-world` shows all levels as one connected world. The shading is a labelled preview: the game's textures and vertex colours under the viewer's light. Animation, export, and the levels' other objects are not available yet. Of Jak II (`<install>\active\jak2\data`) the models and textures are shown, not the levels. Details: [docs/jak.md](docs/jak.md).

## Requirements

- Windows 10/11 with an OpenGL-capable GPU.
- Python 3.11 or later from python.org, with Tkinter (tested on 3.14).
- Python package `numpy` (required: the app does not start without it).
- Optional Python packages: `pillow` (Textures tab and PNG export), `lz4` (faster archive decompression).
- Jak and Daxter on Python 3.11 to 3.13 also needs `backports.zstd` (`py -m pip install backports.zstd`); Python 3.14 has zstd built in.
- Optional: Blender 5.0 for FBX/USD/`.blend` export and the research pipeline.

```bash
py -m pip install pillow numpy lz4
```

## Getting the code

```bash
git clone https://github.com/tvh92/nwo-asset-browser.git C:/nwo-asset-browser
```

Clone into a short path. Some file names are 64-character hashes, so a deep folder can exceed Windows' 260-character path limit.

## Running

From the repository folder:

```bash
py -m nwo
```

1. Set **Source** to the extracted R&C 2016 game folder, the Rift Apart install, a PS3 title folder or a PS2 or PSP disc image, and **Output** to an empty folder for exports and the asset index. The folder decides the game, and each game remembers its own Source and Output. **Saved games** lists every game opened before with its last location; pick one to switch to it.
2. Click **Scan**. The first scan indexes the archive, which takes a few seconds. Later scans are reused while nothing changes.
3. Pick an asset type (Model, Level or Flash UI) and select an item to view it.
4. **Extract selected** exports the selected models. Formats and Blender's path are under **Options…**.

Viewer controls: left-drag orbits, right-drag pans, the mouse wheel zooms, and double-click resets the view.

Other entry points:

```bash
py -m nwo.levels.viewer
```

```bash
py -m nwo.flash.planet_maps "<extracted game folder>" "<output folder>"
```

```bash
py nwo/pipeline/run.py --help
```

Use `pyw` instead of `py` to launch the windows without a console. Settings are saved in `%APPDATA%\NWO Asset Browser`.

## Repository layout

| Path | Contents |
| --- | --- |
| `nwo/app/` | Main window, browser UI, scan and export batch runners |
| `nwo/viewer/` | 3D viewport, GLSL shading, textures and material rules, animation playback |
| `nwo/levels/` | Level viewer and the `.level`/`.zone` decoders |
| `nwo/flash/` | Flash UI renderer and planet-map export |
| `nwo/export/` | glTF/GLB/OBJ export and Blender conversion |
| `nwo/formats/` | Decoders for the archive, asset index, models, skeletons, textures, materials and animation |
| `nwo/games/` | Game detection and per-game support, including the Rift Apart reader (`rcra/`), the PS3 reader (`luna/`), the PS2 reader (`ps2/`), the Size Matters and Secret Agent Clank reader (`hig/`) and the Jak and Daxter reader (`jak/`) |
| `nwo/shaders/` | Materialgraph shader analysis (GCN decoding, translation, shader families) |
| `nwo/pipeline/` | Research Blender pipeline, the game's deferred BRDF for Blender, scene defaults, per-weapon assemblies |
| `assets/` | Shared review lighting (settings and HDRI) and the captured game-view tables |
| `docs/` | Reference documentation |
| `tests/` | Unit tests |
| `third_party/` | Third-party code (see below) |
| `packaging/`, `scripts/` | PyInstaller spec and the PowerShell pipeline wrapper |

Documentation:

- [Viewer and browser](docs/viewer.md)
- [Levels](docs/levels.md)
- [Research pipeline](docs/pipeline.md)
- [Animation format](docs/animation.md)
- [Shading and lighting](docs/shading.md)
- [Rift Apart](docs/rift-apart.md)
- [PS3 games](docs/ps3.md)
- [PS2 games](docs/ps2.md)
- [Size Matters and Secret Agent Clank](docs/hig.md)
- [Jak and Daxter](docs/jak.md)

## Tests

```bash
py -m unittest discover -s tests -t .
```

Tests that need game files skip unless `RC2016_RESEARCH` points at the R&C 2016 archive folder, `RCRA_GAME` at the Rift Apart install, `RCF_TOD_GAME` at the Tools of Destruction title folder, or `RCF_QFB_GAME` / `RCF_ACIT_GAME` / `RCF_A4O_GAME` / `RCF_ITN_GAME` at the other PS3 games', or `RAC1_ISO` / `RAC2_ISO` / `RAC3_ISO` / `RAC4_ISO` at the PS2 disc images, or `RACSM_PS2_ISO` / `RACSM_PSP_ISO` / `SAC_PSP_ISO` / `SAC_PS2_ISO` at those of Size Matters and Secret Agent Clank, or `JAK1_OPENGOAL` at the data folder of Jak and Daxter in an OpenGOAL install, or `JAK2_OPENGOAL` at that of Jak II.

## Packaging

`packaging/asset_browser.spec` builds a single-file exe with PyInstaller (`pyinstaller --noconfirm --clean packaging/asset_browser.spec`, run from the repository root). The exe runs the pipeline from the repository checkout it sits in.

## License

This project is licensed under the GNU General Public License v3.0; see [`LICENSE`](LICENSE). It is GPL because it includes and runs ALERT's GPL-3.0 `dat1lib`.

## Third-party code and assets

- `third_party/ALERT/` (the `dat1lib` package only): [ALERT](https://github.com/Tkachov/ALERT) by Tkachov, GPL-3.0. See its `LICENSE.txt`. Used to read weapon config files for the research pipeline's V1/V5 weapon assemblies, and by `nwo/research/` for section-reader cross-checks and CRC hashing.
- Rift Apart layouts follow ALERT's `dat1lib` and [RCRA-Forge](https://github.com/ROStudios25/RCRA-Forge) (GPL-3.0), as credited in [docs/rift-apart.md](docs/rift-apart.md); no RCRA-Forge code is included.
- `nwo/games/luna/` (the PS3 reader) is a Python port of the reading code of [ReLunacy](https://github.com/VELD-Dev/ReLunacy) by NefariousTechSupport, VELD-Dev and contributors, GPL-3.0, and `nwo/games/luna/data/tod.classes` and `qfb.classes` are ReLunacy's class-name tables. The format research it rests on is credited in [docs/ps3.md](docs/ps3.md#credits).
- `nwo/games/ps2/` (the PS2 reader) is written from [Wrench](https://github.com/chaoticgd/wrench) (GPL-3.0-or-later) and [OpenRAC](https://github.com/OpenRAC/OpenRAC)'s notes (MIT); its liquids, rain, glows and created objects follow [Lombyte](https://github.com/lombyte-project/Lombyte) (GPL-3.0), its packed animation frames [ratchet3-pc-remaster](https://github.com/sneid1/ratchet3-pc-remaster) (GPL-3.0). Its name tables come from Wrench and [Replanetizer](https://github.com/RatchetModding/Replanetizer) (GPL-3.0). See [docs/ps2.md](docs/ps2.md#credits).
- `nwo/games/jak/` (the Jak and Daxter reader) follows the source of [OpenGOAL](https://github.com/open-goal/jak-project), ISC; its notice is in `nwo/games/jak/__init__.py`.
- `third_party/opengnm/gcn_types.h`: opengnm, MIT. See its `LICENSE`. Provides the GCN opcode tables for the shader decoder.
- `assets/lighting/golden_gate_hills_1k.exr`: a downscaled copy of *Golden Gate Hills* from [Poly Haven](https://polyhaven.com/a/golden_gate_hills), CC0.

Ratchet & Clank is a trademark of Sony Interactive Entertainment. This is an unofficial fan tool for studying and preserving the game's assets, and it is not affiliated with Insomniac Games or Sony.
