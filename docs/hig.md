# Size Matters and Secret Agent Clank

The browser reads disc images of the games High Impact Games made, in place: Size Matters on PS2 (`sm_ps2`) and PSP (`sm_psp`), and Secret Agent Clank on PSP (`sac_psp`). It offers models, textures, skeletal animation and model export. The placements of a level's objects are not decoded.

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
- **Skeleton**: inverse bind matrices in the vertices' stored units, and the rest pose as a rotation, scale and translation per bone. The files name no bone. A hero skin has smaller skeletons (108 bones) for its lower levels of detail, each with a table from the main bones to its own. The six slots are two sets of three levels, and each uses the skeleton of its place in the set; that rule was found by which bones the vertices lie at.
- **Clips** (`anim.py`): a table of clips, each with tracks per level of detail. A track holds one bone's keys: a rotation of four 10-bit values, a translation of three 16-bit values and a scale of three 10-bit values, each only where the track has it. Secret Agent Clank adds a translation of three 32-bit values, for its ship's fly-bys. The units come from the sampler in the games' level modules and from `ANIM_CreateOutputMatrices`. A stored rotation is up to half a percent off unit length; the reader normalises it, the PS2 code does not.

## Materials

The view is a labelled preview: the first texture, lit by the viewer. The fields come from `MATERIAL_Activate` in the PS2 executable:

| Field | Meaning |
| --- | --- |
| Flag 4 | Written to the glow buffer |
| Flag 8 | Unlit |
| Flag 0x20 | Colour set by the game's code |
| Flag 0x40 | Reflection: the texture coordinates come from the view |
| Alpha test | 0 passes any alpha above zero, 1 from half on, others have no test |
| Blend | 0 alpha, 1 additive, 2 subtractive |

A material with an alpha test has its texels under half alpha cut out. One without is blended in the game and drawn solid here. Glow, reflections, scrolling textures and vertex colours are not drawn. The PS2 levels store no normals; they are derived from the triangles.

## Limits

- No level viewer: a level's ground and sky open as models, without its placed objects.
- `characters/ShieldSphere`, the only deformable mesh, is listed but not drawn.
- A few materials name a texture that is not on the disc and are drawn grey.

## Checking

```bash
python -m nwo.games.hig.inspect --game <disc image> --output-root <folder> --summary --verify
```

`tests/test_hig_game.py` and `tests/test_hig_anim.py` read some characters of each disc named by `RACSM_PS2_ISO`, `RACSM_PSP_ISO` and `SAC_PSP_ISO`.
