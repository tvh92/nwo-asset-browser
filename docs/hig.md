# Size Matters and Secret Agent Clank

The browser reads disc images of the games High Impact Games made, in place: Size Matters on PS2 (`sm_ps2`) and PSP (`sm_psp`), and Secret Agent Clank on PSP (`sac_psp`). It offers models, textures, skeletal animation, model export, and levels in the level viewer.

Secret Agent Clank on PS2 is recognised but not read: its levels are other files (`.san.cooked`), not those of the PSP game.

The reader is `nwo/games/hig/`; `nwo/games/hig_game.py` registers one `Game` record per disc. Textures, texture export and the exported material maps share the [PS2 reader's](ps2.md) hooks.

## Picking a disc

**Disc image…** picks an `.iso`, `.bin` or `.img` file with 2048-byte sectors. A folder works too when it holds exactly one supported image. The boot executable (PS2) or `PARAM.SFO` (PSP) says which game it is. The first open unpacks every file in worker processes, which takes about ten seconds, and stores the index under `.cache/hig_<game>/`.

Checked discs: Size Matters `SCUS_976.15`, `UCUS98633` and a December 2006 build (`UCJP00083`), and Secret Agent Clank `UCUS98697`.

## What is listed

The files keep the studio's paths, so names are the games' own.

| Folder | Contents |
| --- | --- |
| `characters/` | Characters, enemies, weapons, pickups, vehicles and moving objects, with the multiplayer and unlockable skins |
| `levels/<level>/` | A level's own geometry and its sky, each as one model |
| `levels/<level>/TIES/`, `SHRUBS/` | Level pieces and small scenery |
| `textures/` | Every picture, by the same paths; `textures/packs/` holds the menus' pictures, which have no name |

A level carries its own copy of what it uses. Copies with the same bytes are one entry; one that differs gets `@<level>`.

A material can list several textures, such as the team colours of a multiplayer skin. The first is drawn, and the model's notes name the others.

The PS2 disc's skins are in `ART/HEROSKIN.PAK`, which stores no names. `source.SKIN_MODELS` and `SKIN_PICTURES` name its files: the names come from equal pictures elsewhere on the disc or on the PSP disc, and from the material names.

## Clips

A character's clips are in the `.mb.anim` file beside its model. They keep the games' names, which the files cut at 8 characters (`CAMERA_D`, `IDLE_BRE`). Two clips of one file with the same cut name get a number (`Landing0_2`).

| Model | Its clips |
| --- | --- |
| With a file of its own name | That file's |
| Another look in the same folder, with the same bones | The folder's file (`NightGuardMaster` plays `WatchmanMaster`'s) |
| Another look elsewhere, with exactly the same skeleton and rest pose | The other character's file |
| The hero skins (112 bones), and in Secret Agent Clank those with Clank's 58 bones | Ratchet's 100 or 112 clips, Clank's 171 |

The last three rows are the reader's rules (`clips.py`). The first row is how the games name their files.

Secret Agent Clank has level files (`.anim.<level>`) that list every clip and hold the data of some. The reader joins them; a clip that differs between levels is listed again as `<name>@<level>`. The clips of the `DummySkin` characters are listed after the character's own as `<name>@DummySkin…`.

**Timing.** A key's time is in 1/256 seconds, and nearly all keys lie on thirtieths. The games sample at any moment; the reader samples at 30 frames a second, which is its choice, not a value in the files. The file's header holds 15.0, which the sampler does not read. A looping clip runs from its last key back to its first; which clips loop is a flag. Some clips carry that flag and still jump (a weapon's `EXPAND`).

**Joints a clip leaves out** keep the skeleton's rest pose, as in the games. Some clips move the character through the scene; that motion is in the joints.

Not decoded: what starts a clip, blending between clips, and the events a clip carries for sounds and effects. These files have no model to play them: `ClankForShipAnimation`, and `HoloKnuckleAkimbo` in Secret Agent Clank. A few models have no clips; `inspect --summary` lists them.

## Formats

- **WAD** (`wad.py`): a `HIG!` header, an LZ stream with a checksum, and lists of assets. An asset is found by the CRC-32 of its path below the `ART` folder. An alias (type 20 in Size Matters, 21 in Secret Agent Clank) stands for an asset with the same bytes.
- **Pictures** (`gim.py`): Sony's GIM on both consoles, 16 and 32-bit or 4 and 8-bit indexed, in rows or in blocks of 16 bytes by 8 rows.
- **Models** (`gde.py`): materials, texture hashes, a skeleton and one of five mesh kinds: level, skin, shrub, tie and deform. PSP batches are the console's own graphics commands over a vertex array; PS2 batches are VIF unpacks, one strip per GIF tag. Lengths come out in metres.
- **Transparent triangles**: levels and ties keep these apart, unindexed and with a table of centres, because the game sorts them.
- **Texture coordinates**: level geometry, ties and shrubs each have a scale of their own (`gde.STORED_UV`). It is measured, not read: the same meshes agree between the consoles, and neighbouring batches differ by whole repeats.
- **Detail levels**: a skin has six slots. Slots that repeat another mesh or hold a placeholder box are left out.
- **Vertex colours**: level geometry and ties have them. The PS2 stores bytes with 0x80 as 1. The PSP file's vertex type names a format the game overrides when it draws: 4444, but 5551 for level materials with an alpha test; level geometry is drawn with the colour doubled.
- **Skeleton**: inverse bind matrices in the vertices' stored units, and the rest pose as a rotation, scale and translation per bone. The files name no bone. A hero skin has smaller skeletons (108 bones) for its lower levels of detail, each with a table from the main bones to its own. The six slots are two sets of three levels, and each uses the skeleton of its place in the set; that rule was found by which bones the vertices lie at.
- **Clips** (`anim.py`): a table of clips, each with tracks per level of detail. A track holds one bone's keys: a rotation of four 10-bit values, a translation of three 16-bit values and a scale of three 10-bit values, each only where the track has it. Secret Agent Clank adds a translation of three 32-bit values, for its ship's fly-bys. The units come from the sampler in the games' level modules and from `ANIM_CreateOutputMatrices`. A stored rotation is up to half a percent off unit length; the reader normalises it, the PS2 code does not.

## Materials

The model view is a labelled preview: the first texture, lit by the viewer. How a material is blended, and its glow, follow the games in both viewers (`nwo/viewer/hig_effects.py`). The fields come from `MATERIAL_Activate` in the PS2 executable and from the PSP module that builds a material's graphics commands:

| Field | Meaning |
| --- | --- |
| Flag 4 | Glows |
| Flag 8 | Unlit |
| Flag 0x20 | Colour set by the game's code |
| Flag 0x40 | The object's code moves the texture (waterfalls, pumps); it is not a reflection |
| Alpha test | 0 is open (on PSP: above 8/255), 1 passes from half on, others have no test |
| Blend | 0 alpha, 1 additive, 2 subtractive. No material on the three discs is subtractive |
| Byte 0xA7, bit 0x10 | PSP only: a sphere map. The texture coordinates are where the point faces, seen from the camera; the byte before it is its share |

**Blending.** A pixel's alpha is the texel's times the vertex's, and colours blend as displayed. Every material blends, except that the PSP turns blending off for a material tested at half. All write depth but the triangles of the sorted tables (alpha test 18, on ties and levels), which are drawn from far to near.

The viewers draw what is opaque first, then the rest: materials with an alpha test, those without, the sorted triangles, each group from far to near. The three groups are the game's; the order of the objects inside a group is the viewer's. The PS2 lets texels of zero alpha write depth, the viewer leaves them out.

**Reflections.** Only two models have a sphere map, `ClankPickupShield` and `ShieldSphere` (not drawn), and only on PSP; the PS2 reads the stored coordinates.

**Glow.** Only the pixels of glowing materials, where nothing covers them, are copied to a small buffer, blurred and added to the picture.

| | PS2 (`RENDEREFFECT_Bloom`) | PSP |
| --- | --- | --- |
| Buffer | 256 x 208, from a frame of 512 x 416 | 64 x 64, from 480 x 272 |
| Copy | The colour, up to twice as bright with its alpha | The colour |
| Blur | Three times: half the size and brightness, then each pixel plus 0.33 of the four beside it, across and down | The buffer drawn over itself 1 to 4 pixels to either side at 28, 21, 14 and 7%, across and down |
| Added | The copy plus 0.375 of the three | Once |

All these numbers are in the games' code or data. Two things are approximated: the games blur a buffer in place, so a later tap can read what an earlier one wrote, and the smaller copy is averaged from the window's pixels. The buffers keep their size against the height of the picture.

The PS2's glow comes out very strong: a bright surface turns white. It follows from the numbers above but has not been compared with a running console. **Glow** in the level viewer's lighting options and **Visual effects** in the model view turn it off; thumbnails have none.

In the model view, vertex colours are drawn on blended, unlit and glowing materials only. The light, and the light background, are the viewer's: what a material adds shows less than in the game. Scrolling textures stand still. The PS2 levels store no normals; they are derived from the triangles.

**Exports.** glTF gets `BLEND` for what the game blends, `KHR_materials_unlit`, and the vertex colours of blended, unlit and glowing materials as `COLOR_0`. It has no additive mode, so `nwo_blend`, `nwo_unlit`, `nwo_glow` and `nwo_sphere_map` are in the material's `extras`. The `.blend` is built from those (`nwo/export/hig_blender.py`): additive materials add, and unlit ones emit. Blender blends light and not displayed colours, so half see-through surfaces differ a little. The glow is not exported.

## Levels

The Level type lists every level by the name of its folder and loads it as a scene (`scene.py`, drawn by `nwo/viewer/hig_effects.py` with the light of `nwo/levels/vertex_lit.py`). Its zones are `terrain`, `ties`, `shrubs` and `mobys` (characters and objects). Secret Agent Clank holds its `HIGTreehouse` five times; it is listed once.

**Placements** come from the level's gameplay file (BOG, `bog.py`): matrices for row vectors, in metres and Y-up. Versions 58 (PSP) and 60 (PS2) differ in the length of a moby class only.

| Section | Contents |
| --- | --- |
| Header | The ambient light of moving objects |
| 0, 1 | Point lights and directional lights |
| 2, 3, 4 | The models a moby class can show, the classes, the mobys. A moby names which of its class's models it shows; one without the flag 1 is room for objects the level creates and is left out |
| 5, 6, 7 | Volumes and paths (volumes give the fog its region; otherwise not drawn) |
| 8 to 11 | Ties and shrubs: per model its instances, each with an ambient colour and up to three lights of its own |

Models are named by the hash of their path, looked up in the level's file, then the global ones, then the rest of the disc. Classes are named by a hash too; the viewer shows the folder on the disc that has it.

**Game vertex light** follows the PS2 vertex programs (`tie_vu_renderer`, `shrub_vu_renderer_fast`) and `LIGHT_SetupLightsNearPoint`: ambient plus the lights a vertex faces, times its vertex colour. Ties and shrubs use their stored lights; mobys the level's directional lights and the point lights within five radii, the strongest three. Level geometry shows its vertex colours alone.

**Fog** is the level's `FogMoby`, whose property list the level modules spell out. The PS2 doubles the distances and lets the fog grow with 1 / depth, to 62% at the far distance; the PSP's grows evenly to full. A level seen whole from outside can therefore be one flat colour; **Haze** turns the fog off. **Sky** models are drawn around the camera, solid materials first. The colour behind them is black, as the PS2 game sets it.

What is inferred or missing:

- The light on PSP shrubs and mobys uses the PS2 programs' rule and limit; the PSP's own setup was only read for level geometry. PSP ties stop at full brightness because their colours have that range.
- The viewer has one fog. A level with several shows that of its largest region; the change of colour across a `FogMoby` is not drawn.
- Nothing the level's code does runs: characters stand in their bind pose, moving objects at their start, and an object the code repeats is there once (the sea of `level01` is one tile).
- What is see-through is drawn object by object from far to near; the games go through the parts of the level.
- A class without a model (triggers, sounds, controllers) is counted as unresolved. A few placed models are on no disc; the viewer names their hashes.

## Limits

- `characters/ShieldSphere`, the only deformable mesh, is listed but not drawn.
- A few materials name a texture that is not on the disc and are drawn grey.

## Checking

```bash
python -m nwo.games.hig.inspect --game <disc image> --output-root <folder> --summary --verify
```

`--verify` loads every level too, and counts what is placed, drawn, left out, sheared, and outside the ground's box. `tests/test_hig_game.py` and `tests/test_hig_anim.py` read some characters, and `tests/test_hig_levels.py` one level, of each disc named by `RACSM_PS2_ISO`, `RACSM_PSP_ISO` and `SAC_PSP_ISO`.
