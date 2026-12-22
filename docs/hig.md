# Size Matters and Secret Agent Clank

The browser reads disc images of the games High Impact Games made, in place: Size Matters on PS2 (`sm_ps2`) and PSP (`sm_psp`), and Secret Agent Clank on PSP (`sac_psp`) and PS2 (`sac_ps2`). It offers models, textures, skeletal animation, model export, and levels in the level viewer.

Secret Agent Clank on PS2 was made with another engine and has other files (`.san.cooked`). [Its own section](#secret-agent-clank-on-ps2) describes it; the sections before that are about the other three discs.

The reader is `nwo/games/hig/`; `nwo/games/hig_game.py` registers one `Game` record per disc. Textures, texture export and the exported material maps share the [PS2 reader's](ps2.md) hooks.

## Picking a disc

**Disc image…** picks an `.iso`, `.bin` or `.img` file with 2048-byte sectors. A folder works too when it holds exactly one supported image. The boot executable (PS2) or `PARAM.SFO` (PSP) says which game it is. The first open unpacks every file in worker processes, which takes about ten seconds, and stores the index under `.cache/hig_<game>/`.

Checked discs: Size Matters `SCUS_976.15`, `UCUS98633` and a December 2006 build (`UCJP00083`), and Secret Agent Clank `UCUS98697` and `SCUS_976.23`.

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

What starts a clip is code; the clips a level's objects start with are under [Movement](#movement). Not decoded: blending between clips and the events a clip carries for sounds and effects. These files have no model to play them: `ClankForShipAnimation`, and `HoloKnuckleAkimbo` in Secret Agent Clank. A few models have no clips; `inspect --summary` lists them.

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

The view is a labelled preview: the first texture, lit by the viewer. The fields come from `MATERIAL_Activate` in the PS2 executable:

| Field | Meaning |
| --- | --- |
| Flag 4 | Written to the glow buffer |
| Flag 8 | Unlit |
| Flag 0x20 | Colour set by the game's code |
| Flag 0x40 | Reflection: the texture coordinates come from the view |
| Alpha test | 0 passes any alpha above zero, 1 from half on, others have no test |
| Blend | 0 alpha, 1 additive, 2 subtractive |

A material with an alpha test has its texels under half alpha cut out. One without is blended in the game and drawn solid here. Glow, reflections, scrolling textures and vertex colours are not drawn (the level viewer draws the vertex colours and scrolls the textures). The PS2 levels store no normals; they are derived from the triangles.

## Levels

The Level type lists every level by the name of its folder and loads it as a scene (`scene.py`, drawn by `nwo/levels/vertex_lit.py`). Its zones are `terrain`, `ties`, `shrubs` and `mobys` (characters and objects). Secret Agent Clank holds its `HIGTreehouse` five times; it is listed once.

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

### Movement

`motion.py` holds the games' rules, `nwo/levels/level_motion.py` draws them: clips and tracks go to the graphics card once and the vertex shader skins every instance, so a level with movement draws about as fast as a still one. All of it follows the level clock (**Animate**; off holds the time). A clicked character names its clip and who chose it.

Decoded, from the level modules:

| What | Rule |
| --- | --- |
| Start clips, Size Matters | The engine puts every object on clip 0 at time 0; its class's code then plays another, by class and by the state in the gameplay file. The table is what each class had settled on six seconds after the PS2 modules `LEVEL_01` to `10` and `22` to `24` were run with nobody near. PSP modules hold the same classes |
| Start clips, Secret Agent Clank | The clip a class's start code names, for the classes where that is one clip, read from the PSP modules without running them |
| Sliding textures | A material row holds the speed along u and v at `0x9C`, in repeats per second. Sky models use it too. Not applied to a reflection |
| The sea (`WaterWaves`) | One tile repeated every 70 m, half see-through and unlit. Its height swells by half around the amplitude in its properties, at the rate beside it; its texture drifts by `t/170 + cos(t/400)` and `t/220 + sin(t/450)` |
| Birds (`PathAnimal`), fins (`SharkagatorFin`) | They follow the path in their properties at the speed there, steered by a small spring. Against the running module, birds stay within 0.4 m |
| Pickups | Titanium bolts and turret pickups turn 180 degrees a second, armour 90, race boosts 45 |

The reader's own choices:

- **An object of any other class** plays its first clip named after idling, else clip 0 when that loops, else it keeps the bind pose. So does one its code hides at the start. Multiplayer and Giant Clank levels could not be run, and most classes of Secret Agent Clank start by circumstance, so this covers four in five of that game's characters and a quarter of Size Matters'.
- **A clip that does not loop** is shown at its end.
- **Classes that start at a random moment** get one from the object's number.
- **The sea covers the level.** The game draws six by six tiles around the camera, the outer ones coarser and half a metre lower. The viewer draws every tile that a camera inside the level would bring up, so that the sea is whole from outside.

Not shown: the birds' rise and fall and the fins' dives, which go by chance; passing traffic, doors, lifts and platforms; butterflies, whose wings are particles; and movement in Secret Agent Clank other than clips and textures. The stored light on a character is that of the first frame.

What is inferred or missing:

- The light on PSP shrubs and mobys uses the PS2 programs' rule and limit; the PSP's own setup was only read for level geometry. PSP ties stop at full brightness because their colours have that range.
- The viewer has one fog. A level with several shows that of its largest region; the change of colour across a `FogMoby` is not drawn.
- Of what the level's code does, only what [Movement](#movement) lists is shown. Everything else stands at its start, and objects the code hides until it needs them are drawn.
- Additive and subtractive materials are blended by alpha. Glow and reflections are not drawn.
- A class without a model (triggers, sounds, controllers) is counted as unresolved. A few placed models are on no disc; the viewer names their hashes.

## Limits

- `characters/ShieldSphere`, the only deformable mesh, is listed but not drawn.
- A few materials name a texture that is not on the disc and are drawn grey.

## Secret Agent Clank on PS2

The layouts were read from the loaders in the level programs (`BIN/LEVELn.REL`), which name their functions and the fields they read. Disc members sit in `IMAGE.ZIP`; `san_source.py` indexes them.

| Folder | Contents |
| --- | --- |
| `characters/` | Characters, enemies, weapons and vehicles, each a scene of its own on the disc |
| `common/` | Models every level can load |
| `levels/<level>/` | Everything a level's scene holds |
| `textures/` | Every picture |

- **Scenes** (`san.py`): a tree of chunks with textures (4 or 8-bit, a palette each), materials, meshes as VIF packets, models, skeletons, placements, lights and clips. Names are stored, and referred to by hash. Models are in metres and Y-up. Bones have names.
- **Groups**: parts of a model the game's code shows and hides. The first look has every group, except Clank's hat (`group_5`), which `CLANK_PostUpdate` and the skin screen hide. The other looks have the body alone, and the body with one group.
- **Materials**: the first texture. An unlit skinned material multiplies it with its own colour, which makes Clank's eyes green. The blend mode says whether a material is solid, blended or added.
- **Clips** (`san_anim.py`): a library per character, with a stream of keys per bone and part: positions, scales, and rotations of three 16-bit values. What a clip leaves out keeps the bind pose. Jack is stored lying down and about 2.8 times too large; his clips set him right.
- **Clip names are inferred.** The disc leaves them blank. `san_names.py` holds the PSP game's names, matched to a library by the number and the lengths of its clips; a clip without a match is named by its number.

**Levels** (`san_level.py`, `san_scene.py`) have the zones `scenery` and `mobys`:

- The surroundings are the placements of the level's scene that have the shown flag. The others are models for the game's code.
- Mobys come from the same gameplay file as on PSP. A table in the level's program names the models of each class, which are looked up in the level's scene, then the common ones, then the characters. They play clips by the rules under [Movement](#movement), with the start clips read from the PSP modules; characters the scene itself places stand in the first frame of their first clip. How fast this disc's textures slide is not decoded, so they stand still.
- Most scenery shows its vertex colours. Models with normals take the level's ambient and directional light, each times the square of its strength. That the light comes from the Z axis of its placement, and not the other way, is inferred: it then points down in nearly every level.
- Five levels have fog (`Scripts/LevelNN.xmb`): a number of full-screen planes between two depths, each covering a share of the picture. **Haze** turns it off.
- Sky models are drawn around the camera, in their stored order.

What is missing:

- What the level's code makes or moves: spawned enemies, moving objects, effects. Where the code picks the model, such as the player in a few levels, nothing is drawn; `--verify` counts these.
- Scrolling textures, environment maps and glow. A subtractive material is blended by alpha.
- The ties and shrubs in the gameplay files, which this game only uses for collision.

## Checking

```bash
python -m nwo.games.hig.inspect --game <disc image> --output-root <folder> --summary --verify
```

`--verify` loads every level too, and counts what is placed, drawn, left out, sheared, and outside the ground's box. `tests/test_hig_game.py` and `tests/test_hig_anim.py` read some characters, and `tests/test_hig_levels.py` one level, of each disc named by `RACSM_PS2_ISO`, `RACSM_PSP_ISO`, `SAC_PSP_ISO` and `SAC_PS2_ISO`. `tests/test_hig_san.py` checks the cooked scenes on built data.
