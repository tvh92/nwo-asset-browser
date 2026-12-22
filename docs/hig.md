# Size Matters and Secret Agent Clank

The browser reads disc images of the games High Impact Games made, in place: Size Matters on PS2 (`sm_ps2`) and PSP (`sm_psp`), and Secret Agent Clank on PSP (`sac_psp`). It offers models, textures and model export with skeletons and skin weights. Clips and the placements of a level's objects are not decoded.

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

## Formats

- **WAD** (`wad.py`): a `HIG!` header, an LZ stream with a checksum, and lists of assets. An asset is found by the CRC-32 of its path below the `ART` folder. An alias (type 20 in Size Matters, 21 in Secret Agent Clank) stands for an asset with the same bytes.
- **Pictures** (`gim.py`): Sony's GIM on both consoles, 16 and 32-bit or 4 and 8-bit indexed, in rows or in blocks of 16 bytes by 8 rows.
- **Models** (`gde.py`): materials, texture hashes, a skeleton and one of five mesh kinds: level, skin, shrub, tie and deform. PSP batches are the console's own graphics commands over a vertex array; PS2 batches are VIF unpacks, one strip per GIF tag. Lengths come out in metres.
- **Transparent triangles**: levels and ties keep these apart, unindexed and with a table of centres, because the game sorts them.
- **Texture coordinates**: level geometry, ties and shrubs each have a scale of their own (`gde.STORED_UV`). It is measured, not read: the same meshes agree between the consoles, and neighbouring batches differ by whole repeats.
- **Detail levels**: a skin has six slots. Slots that repeat another mesh or hold a placeholder box are left out.
- **Skeleton**: inverse bind matrices in the vertices' stored units. The files name no bone.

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

- No clips: the `.anim` files are not decoded, so characters stand in their bind pose (Luna's eyes are closed in it).
- No level viewer: a level's ground and sky open as models, without its placed objects.
- `characters/ShieldSphere`, the only deformable mesh, is listed but not drawn.
- A few materials name a texture that is not on the disc and are drawn grey.

## Checking

```bash
python -m nwo.games.hig.inspect --game <disc image> --output-root <folder> --summary --verify
```

`tests/test_hig_game.py` reads one character of each disc named by `RACSM_PS2_ISO`, `RACSM_PSP_ISO` and `SAC_PSP_ISO`.
