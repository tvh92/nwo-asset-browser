# PS3 games (Ratchet & Clank Future)

The PS3 reader lives in `nwo/games/luna/` ("Luna" is Insomniac's PS3 engine). It reads a title folder of an RPCS3 install (`dev_hdd0/game/<title id>`) or a disc copy (`PS3_GAME`) in place: nothing is extracted, and nothing is written to the game folder. Tools of Destruction and Quest for Booty (the old engine), A Crack in Time, All 4 One, Full Frontal Assault and Into the Nexus (the new engine) are supported, each as its own game. The sections below describe the old engine; [New engine](#new-engine-a-crack-in-time-all-4-one-full-frontal-assault-into-the-nexus) covers what the later games do differently.

The reader is a Python port of the reading half of [ReLunacy](https://github.com/VELD-Dev/ReLunacy) (GPL-3.0), the level editor for the Ratchet & Clank Future series and Resistance, at commit `d9457fb`. Each module names the ReLunacy files it follows. Its editor, level writer, importer, scripting and renderer are not ported. See [Credits](#credits).

## How the browser picks the game

`nwo/games/luna_game.py` recognises a folder whose `USRDIR/packed/levels/<level>/level_cached.psarc` exists, under the picked folder, its `PS3_GAME`, or the parent of a picked `USRDIR`. `PARAM.SFO` then tells the titles apart:

| Title | Result |
| --- | --- |
| Tools of Destruction (`NPUA80965` and the disc IDs) | Opens as the game `rcf_tod` |
| Quest for Booty (`NPUA80145`, `NPEA00088` and the other regions) | Opens as the game `rcf_qfb` |
| A Crack in Time (`NPUA80966`, `BCUS98124`, `BCES00511` and the other regions) | Opens as the game `rcf_acit` |
| All 4 One (`NPUA80695`, `NPEA00356` and the disc IDs) | Opens as the game `rcf_a4o` |
| Into the Nexus (`NPUA80908`) | Opens as the game `rcf_itn` |
| Full Frontal Assault (`NPUA80642`, the trial; other releases by title) | Opens as the game `rcf_ffa` |
| No `PARAM.SFO` | The game whose level folders are present (`cobalia`, `metropolis`, ... or `treasure_island`, `npc_island`, ... or `axiom_city`, `zolar_forest`, ... or `crumbler`, `luminopolis`, ... or `acid_refinery_pvp`, `phoenix_ph1`, ... or `haunted_city`, `vendra_homeworld`, ...), when the first level's archives hold an old-engine `main.dat` (ToD, QfB) or none (ACiT, A4O, FFA, ItN) |

An emulator title folder never receives output: a folder under `dev_hdd0/game`, or one holding `PARAM.SFO`, counts as an install, so the default output root is `Documents\NWO Asset Browser\<game> Output`. Output beside the title folder would show up in RPCS3 as a broken game.

### What the PS3 games support

All five games have the capabilities `models`, `textures`, `export` and `animation`:

- **Supported:**
  - Browsing every moby (animated and interactive models) and tie (static scenery) of every level (20 in ToD, 5 in QfB, 22 in ACiT, 10 in A4O, 8 in ItN).
  - The 3D model view, with the labelled material preview ([Materials](#materials-and-the-preview)), or the material's own program where it carries one ([below](#materials-with-their-own-programs)), and each moby's own clips ([Animation](#animation)).
  - The Textures tab.
  - Model export to GLB, glTF and OBJ (FBX, USD and `.blend` through Blender), with skeletons, skin weights and clips.
- **Not decoded yet:** root motion, which full clip the game plays a partial clip over, levels (ufrag terrain and placed instances), the shaders in the games' executables other than Tools of Destruction's, visual effects, sound.
- **Tonemap:** Khronos PBR Neutral, since no display transform of the game has been captured.

## Install layout

| Path under `USRDIR` | Contents |
| --- | --- |
| `packed/levels/<level>/level_cached.psarc` | `/built/levels/<level>/main.dat`, `vertices.dat`, `textures.dat`, `gameplay.dat`, `collision.dat`, `effect.dat`, sound, dialogue and lipsync |
| `packed/levels/<level>/level_textures.psarc` | `texstream.dat`: the streamed top mips |
| `packed/levels/<level>/level_uncached.psarc` | Streamed sound and dialogue |
| `packed/game/global_cached.psarc` | Configs, fonts, UI, level scripts and `built/levels/<level>/instances.lua` |
| `EBOOT.BIN` | The executable (encrypted), which holds the fragment programs; decrypted in RPCS3 it is `EBOOT.elf` |

Quest for Booty also ships loose debug files: `built/levels/<level>/debug.dat` per level and `built/game/debug.dat`. Tools of Destruction's PSN release has none (`packed/game/debug.psarc` holds only its toc), so its prototype names come from instances ([Names](#names)).

## PSARC

`nwo/games/luna/psarc.py`, big-endian:

- **Header (32 bytes):** `PSAR`, u16 major, u16 minor, the compression name (`zlib`), u32 toc length (header included), u32 entry size (30), u32 entry count, u32 block size (64 KiB in ToD), u32 flags (bit 0: case-insensitive paths).
- **Entries:** a 16-byte MD5 of the path, u32 first block, u40 uncompressed size, u40 file offset.
- **Block-size table:** after the entries, 2, 3 or 4 bytes per block as the block size needs. Each value is the stored size of one block; 0 stores a full block raw, and a block stored at its own uncompressed size is raw. The others inflate with zlib.
- **Manifest:** entry 0, the other entries' paths separated by newlines.

Reads are random access: only the blocks a range covers are inflated, and the last 64 are kept.

## IGHW

`nwo/games/luna/ighw.py`. `main.dat`, `vertices.dat` and `gameplay.dat` are IGHW files (`IGHW` big-endian, `WHGI` little-endian). Version 1.1 has u32 section count, header length and file length at 0x08, and the section table at 0x20; version 0.2 has the count at 0x08 and the table at 0x10. Each row is u32 id, offset from the file start, count and length; bit 0x10000000 of the count is a flag. A record array has count = records and length = record size; a blob has count 1 and length = bytes.

## Models

Every level carries its own copy of each moby and tie, indexed by position. `LunaSource` (`nwo/games/luna/source.py`) hashes each copy's geometry (record fields, mesh records without their level-specific material numbers and pointers, vertex and index bytes) and merges equal copies into one entry. A model is read from its first level's copy, and its Details list the levels that hold it. Ratchet (`mobys/HERO_Ratchet`) is one entry for 17 levels.

| | Tools of Destruction (20 levels) | Quest for Booty (5 levels) |
| --- | --- | --- |
| Level copies | 3,012 mobys and 2,048 ties | 569 mobys and 314 ties |
| Entries after merging | 2,657: 768 mobys and 1,889 ties | 493: 276 mobys and 217 ties |
| Names | Moby classes for 514, `_placed` 85, `_unplaced` 169; ties by level and index | All from debug.dat |

### Mobys

`nwo/games/luna/moby.py`. A prototype is one 0xC0-byte record of `main.dat` section 0xD100. Pointers are `main.dat` offsets.

| Field | |
| --- | --- |
| `+0x00` | Bounding sphere |
| `+0x14` | u16 joint count |
| `+0x16` | u16 clip count |
| `+0x18` | u16 bangle count |
| `+0x20` | Skeleton pointer |
| `+0x24` | Clip list pointer |
| `+0x28` | Bangle array pointer |
| `+0x34` / `+0x38` | Index / vertex buffer offset: with the top bit set, in `vertices.dat` section 0x9100 / 0x9000; otherwise in `textures.dat` (RSX local memory) |
| `+0x3C` | Float position scale |
| `+0x68`, `+0x6C` | u32 the last bangle number (bangle count - 1), twice |
| `+0x70` | u64 default bangle mask: bit n shows bangle n when the moby spawns |

A bangle (8 bytes: mesh array pointer, mesh count) is a group of meshes the game shows or hides at run time: armour sets, heads, gloves. A mesh (0x40 bytes) has its first index (`+0x00`, in u16 indices), vertex byte offset in the moby's buffer (`+0x04`), material (`+0x08`, a `main.dat` 0x5000 index), vertex count (`+0x0A`), joint palette size (`+0x0C`), vertex format (`+0x0D`), index count (`+0x12`) and joint palette pointer (`+0x20`, u16 skeleton joints). Index buffers are triangle lists.

Vertices are big-endian:

- **Format 0 (0x14 bytes):** int16 x, y, z; an int16 joint code (the palette slot is |(code + 1) / 3|, weight 1); half u, v; packed normal and tangent.
- **Format 1 (0x1C bytes, skinned):** int16 x, y, z, an int16 that is not read, 4 palette slots and 4 weights (/255), half u, v, packed normal and tangent.

A packed vector is signed 11:11:10 (x bits 0-10, y 11-21, z 22-31), each lane divided by 1023, 1023 and 511. Positions are the int16 values times the record's scale, Y up. V is flipped for the Blender convention, as in the other games' decoders.

**Bangles in the browser:** the record's default mask (`+0x70`; `+0x98` in the new engine) is the set a spawned moby starts with. Read as a mask, it never has a bit at or above the bangle count, and for a moby with one outfit it is every bangle; for Tools of Destruction's Ratchet (49 bangles) it is bangles 0, 1, 2, 4, 5 and 48, his plain outfit. When the mask leaves a bangle out, look 0 ("default bangles") shows its bangles and look 1 ("all bangles") every mesh, superimposed; otherwise look 0 is "all bangles". The next looks are one bangle each, so a single part or set can be shown or exported alone. ReLunacy draws every bangle and does not read the mask.

### Skeletons

The skeleton header (0x1C bytes): u16 joint count, u16 root, joint array pointer (8 bytes per joint: u16 flags, s16 parent, u16 child, u16 sibling), pointers to the world bind matrices and to their inverses (4×4 float, row-vector convention, transposed on read), the scale, rotation and translation shift bytes, and a pointer to the quantised reference translations. Parents come before their children, and each world bind times its stored inverse is the identity to about 2e-7 (Ratchet, 281 joints).

`Game.animation_library` gives the rig: each joint's local rest transform is its parent's inverse world bind times its own world bind, decomposed into scale, rotation and translation. The inverse binds are the stored ones.

### Ties

`nwo/games/luna/tie.py`. A tie is one 0x80-byte record of `main.dat` section 0x3400: mesh array pointer (`+0x00`), u8 mesh count (`+0x0F`), vertex buffer start and size in `vertices.dat` section 0x9000 (`+0x14`, `+0x18`), float x, y and z scale (`+0x20`), and a name pointer (`+0x64`, 0 in the retail game). A mesh (0x40 bytes) has its first index in section 0x9100 (`+0x00`; the indices are local to the mesh), first vertex in the tie's buffer (`+0x04`), vertex count (`+0x08`), index count (`+0x12`), material (`+0x28`) and a two-layer second material (`+0x2A`, 0xFFFF for none). Vertices are format 0; the scale is per axis, so normals are divided and tangents multiplied by it before normalising.

Not drawn: the second layer of two-layer meshes and its blend mask (noted per model), the baked light scale and vertex alpha packed in the int16 after the position, and the lightmap UVs.

### Names

**Quest for Booty** names its assets in each level's `debug.dat` (ReLunacy `Loading/Readers/DebugReader.cs`), by their index in `main.dat`:

| Section | Record | Names |
| --- | --- | --- |
| 0x9480 | 0x10 bytes: u64 id, name pointer | Mobys (`character/hero/ratchet`, `character/enemy/hunchback pirate`) |
| 0x9280 | Same | Ties (`object/rock/viper_caverns/ja_vc_platforma`) |
| 0x5D00 | 0x30 bytes: u64 id, name pointer, four u32 texture ids, four source texture path pointers (albedo, normal, expensive, detail) | Materials, and through their texture slots the textures (`ja_vc_stalagtite_c`) |

The counts equal `main.dat`'s in every level; a level whose counts differ keeps the unnamed paths and says so in the index errors. Models are `mobys/<name>` and `ties/<name>` (spaces become `_`, and the source drive is dropped). Copies with one name but different geometry get `@<level>` (three ties). Textures and materials keep their numbered paths with the name appended: `textures/<level>/tex_<n>_<name>`, `materials/<level>/<n>_<name>`. Of 4,666 textures, 4,590 are named.

**Tools of Destruction**'s PSN files name neither mobys nor ties. A moby is named after the class of the instances that place it: `gameplay.dat` section 0x7340 has 0x48-byte records, with `+0x00` pointing to a small IGHW whose section 0x25200 starts with the u32 class number, and `+0x3C` holding the u16 moby index. Class names come from `nwo/games/luna/data/tod.classes` (Quest for Booty's are in `qfb.classes`), ReLunacy's tables taken from the game's own lookup-enum debug file. When several models share a class, each gets the commonest stem of its instances' names in `built/levels/<level>/instances.lua` (`B05_Rock_Wall` gives `Rock_Wall`), or a number. Instances without class data put their models under `mobys/_placed`. Mobys no instance places (spawned enemies, gadgets, cutscene props) are `mobys/_unplaced/<level>_<index>_<joints>j`. Ties are `ties/<level>/tie_<index>`.

## Animation

`nwo/games/luna/animation.py`. A moby's clips are its record's +0x24 list: `clip count` (+0x16) `main.dat` pointers to 0x40-byte records of section 0xF000. The list position is the game's playback slot; several mobys can share a clip.

| Field | |
| --- | --- |
| `+0x02` | u16 flags: bit 0 loop, bit 1 partial (a per-joint weighted layer), bit 2 packed |
| `+0x04` | u16 active joint count |
| `+0x06` | u16 frame count |
| `+0x08` | Name pointer (`ratchet_stand_idle`) |
| `+0x14` / `+0x18` | Float linear speed / frame rate |
| `+0x1C` | Root transform pointer (0x40 bytes per frame) |
| `+0x20` / `+0x24` | Control block / frames pointer |
| `+0x30` | u16 control block size |
| `+0x32` | u16 frame stride |
| `+0x34` / `+0x36` / `+0x38` | u16 reference value / 16-bit track / 8-bit track counts |

The control block is laid out for the skeleton's joint count J, each part 16-byte aligned:

1. J reference rotations (int16 x, y, z, w).
2. The reference values (int16).
3. Their masks.
4. The 16-bit track masks.
5. The 8-bit track masks.
6. The 8-bit tracks' int16 base values.

A partial clip (flag bit 1) adds one byte per joint. A mask is an offset into the game's 0x40-byte quantised pose record: joint = mask >> 6, channel = (mask >> 4) & 3 (0 rotation, 1 scale, 2 translation), component = (mask >> 2) & 3. The control size the layout gives equals the record's for every clip.

A frame is 0x10 bytes (not read) followed by the tracks: the int16 values, then (16-byte aligned) one signed byte per 8-bit track, whose value is the track's base plus the byte times 4. Frames are 0x10 + align16(stride) bytes apart when packed, and 0x10 + align128(stride) otherwise. A looping clip stores one extra frame, its loop end point.

Each joint's pose starts from three sources:

- the clip's reference rotation;
- the skeleton's reference translation (int16 x, y, z at skeleton +0x14, equal to the bind's local translation within 2.4e-4 on Ratchet);
- the scale of its local bind.

The reference values, and then the frame's tracks, overwrite single components:

- Rotations are int16 / 32767, normalised.
- Translations are int16 / (0x8000 >> translation shift); scales are int16 / (0x8000 >> scale shift). The shifts are skeleton bytes +0x12 and +0x10.
- A joint with flag bit 0 does not inherit its parent's scale. That is ReLunacy's reading of the flag, not confirmed in the game.

The skin matrix is the clip world times the stored inverse bind. The viewer plays the clips and the exports carry them, like the other games' clips.

**Partial clips** (flag bit 1, ReLunacy's "partial/additive"): the byte per joint is a blend weight, byte / 255. Tools of Destruction, Quest for Booty and A Crack in Time store only 0 and 255. All 4 One, Full Frontal Assault and Into the Nexus also store tenths of 255 (51, 76, 102, 127, 153, 178, 204, 229) on a few joints, such as the wrist of a one-handed weapon pose. The joints a partial weights hold absolute local poses, not additive deltas: for Tools of Destruction's Ratchet their rotations lie within a fraction of a degree of the same joints in his full clips and tens of degrees from identity, and All 4 One's fractionally weighted joints sit about 85 degrees from identity. Most partials are arm, upper-body, weapon and face clips (`ratchet_weapon_two_handed_fire_p` weights 97 of 281 joints). The clip list notes them as "partial layer". Each joint goes from a base pose towards the partial by its weight: rotations slerped, translations and scales lerped (the game's own blend formula is not decoded). Alone a partial plays over the rest pose (kind `partial absolute skeletal`). In the 3D view the **Over** box plays it over a full clip, with both clips running from their first frame on one clock and the base looping. Which clip the game plays a partial over is decided at run time and is not decoded, so there is no default base, and exports keep partials on the rest pose. A partial that weights no joint is listed as unplayable.

Not applied:

- **Per-frame root transforms** (`+0x1C`): their composition order is not decoded, so clips play in place.
- **The linear speed.**

## Textures

`nwo/games/luna/texture.py`. A texture is one 0x20-byte record of `main.dat` section 0x5200: u32 offset (top bit masked), u16 mip count, u16 format word, the RSX registers ADDRESS, CONTROL0, CONTROL1 and FILTER, u16 width, u16 height and CONTROL3 (pitch in its low 20 bits). Materials name a texture by the `main.dat` offset of its record. Textures are listed per level as `textures/<level>/tex_<n>`.

- **Format:** the format word's high byte is the CELL_GCM format: 0x81 B8, 0x82 A1R5G5B5, 0x83 A4R4G4B4, 0x84 R5G6B5, 0x85 A8R8G8B8, 0x86/0x87/0x88 DXT1/3/5, 0x8B G8B8. Bit 0x20 marks linear (row) storage.
- **Memory:** the format word's low two bits: 1 = RSX local (`textures.dat`), 2 = main (`main.dat` section 0x9650).
- **Layout:** DXT and linear data are stored as rows (linear with CONTROL3's pitch). Other formats are Morton-swizzled.
- **Streamed top mip:** section 0x9800 (0x10-byte records: u32 offset, u16 allocation in 0x80-byte blocks, u16 texture ordinal) points into `texstream.dat` at the texture's next larger mip, twice the width and height. The browser reads it, as the HD mip.
- **Channel remap:** the physical channels are A, R, G, B. CONTROL1's low byte selects a source channel for each logical output, and its second byte gives each output's control (zero, one, or the source). Identity is 0xAAE4. Most textures remap: 0xA9E4 forces alpha to one, and 0x6AE0 is the DXT5 normal map (R from A, G from G, B one). A block-compressed texture with a remap is decoded to RGBA8 and remapped; one without stays compressed.
- **sRGB:** no ToD texture sets the ADDRESS gamma mask, so every texture is linear data as the sampler reads it.

Over Cobalia's 1,479 textures: 823 DXT1, 618 DXT5, 28 A8R8G8B8, 5 G8B8, 3 B8, 1 DXT3 and 1 A4R4G4B4. 1,464 of them are streamed. The physical channel placement of B8 and G8B8 before the remap is not confirmed (noted on the texture).

## Materials and the preview

`nwo/games/luna/material.py`. A material is one 0x80-byte record of `main.dat` section 0x5000. Meshes name it by index, and it is listed as `materials/<level>/<n>`.

| Field | |
| --- | --- |
| `+0x00` | Albedo texture |
| `+0x04` | Normal map |
| `+0x08` | "Expensive" texture (gloss and reflection data) |
| `+0x0C` | Detail texture |
| `+0x10` | Feature byte (ReLunacy's measured bits: 0x01 parallax, 0x02 gloss, 0x04 reflection, 0x08 normal map, 0x10 detail map) |
| `+0x11` | Rendering mode: 0 opaque, 1 overlay, 2 additive, 3 scunge, 4 cutout, 5 soft edge, 6 blended, 7 baked only, 8 lit only |

The texture references are `main.dat` offsets of 0x5200 records (0: none). ReLunacy read the blend behind each mode from a new-engine executable; it is not confirmed for ToD.

The old engine's fragment programs are in its executable, not the level files. Where they are not available ([below](#tools-of-destructions-shaders)), in the 3D view and in exports, materials are a labelled preview:

- The albedo as base colour and the normal map; no gloss, reflection, parallax, detail map, baked light or blending.
- The albedo is read as sRGB. ToD lights in gamma space (its samplers decode no sRGB), so this shows the texture as stored. The normal map's green points down the texture's rows: over Tools of Destruction's parallax materials, whose mask map holds a height, it runs against the height's row gradient in 244 of 263 clear cases.
- Every material's rule names its mode, features and textures.
- Exports are opaque, fully rough and non-metallic, with the same note. The old engine's normal maps are written with green flipped, up the rows, as glTF reads them.

### Tools of Destruction's shaders

With a decrypted executable in `USRDIR` (RPCS3: **Utilities**, **Decrypt PS3 Binaries**, on `EBOOT.BIN`), the viewer draws mobys and ties with the game's own programs. `nwo/games/luna/executable.py` reads them; nothing is decrypted or written by the browser. Every material of `NPUA80965` has a moby and a tie program. Quest for Booty keeps the preview.

Addresses are those of `NPUA80965`. The table array is found by its shape (fifteen pointers, 8 bytes apart, to 32-entry tables 0x80 apart), as ReLunacy does for the ties.

- **Choice:** the selector at 0x00558F7C reads entry `key + 32 x row` of the table at 0x100C3B18, the seventh of the array. The key is the material's feature byte (parallax 0x01, reflection 0x04, normal map 0x08, detail map 0x10); the twelve keys that mobys use are the twelve the table fills. Row 0 is the opaque pass (0x0055D190), row 1 the blended and alpha-tested passes, whose programs keep the albedo's alpha.
- **Constants:** patch group 0 is the fog colour, and 1 to 3 are the material's +0x30 (specular bias, detail gain, specular exponent), +0x40 (specular tint, and in w how much of it is the albedo) and +0x50 (parallax scale and bias, detail tiling).
- **Light:** the draw writes the moby's light block to the groups from 6 on: ambient (w scales the self-lit mask), two light colours and, without a normal map, their directions. With a normal map the directions arrive in tangent space.
- **What a program computes:** ambient x (1 + N.y / 2) + the two lights, plus the mask map's blue as self-lit light, times the albedo; the mask map's red scales a Phong highlight per light; parallax reads the mask map's green. All of it is in display values: the samplers decode no sRGB.
- **State:** blended passes use source alpha over one minus source alpha; the cutout pass keeps alpha from 128 up; a soft edge is drawn that way first, then again in a blended pass for alpha from 4 up. Flag 0x02 of +0x13 is double-sided. Flag 0x08 binds a default texture in place of the mask map on materials whose features are at most a normal map.

**Ties** take the sixth table (0x100C3A98) by the same key, the family for ties without a lightmap; the lightmapped family 0x200 before it is not read, because a tie on its own has no lightmap. Constants, textures and states are the mobys'. The routing of the interpolants per key follows ReLunacy's prelit route (`VulkanRenderer.RsxShaders.cs`).

- **Light:** the game bakes one colour per placement, and a tangent-space direction whose dot product with the normal map scales it. A model on its own has neither, so the review lights are reduced to the same two inputs.
- **Vertex light:** the int16 after a vertex's position packs a baked light multiplier, `fract(|w| / 32768) x 2`, and an alpha, `fract(|w| / 128)` (`tie.vertex_light`).
- **Reflection:** the level's cube map is replaced by the viewer's environment, tinted by the material's own specular tint, so metal can look different in colour from the texture preview.
- **Back faces:** a room's ceiling seen from outside is dark: its normals point down, and the preview's flip of them is not the game's.
- **Not drawn:** the second layer of a two-layer mesh.

#### In exports

A renderer lights a material itself, so `nwo/games/luna/recipe.py` splits each program into the terms a material is made of. It runs the microcode over expressions and probes it with known lights: **base** (even light only), **glow** (the self-lit mask only), **highlight** (one light, or a white reflection cube, seen straight in its reflection), the **normal** and the **alpha**. Put back together they give the program's own result (`tests/test_luna_recipe.py`).

- **`.blend`** (`nwo/export/luna_blender.py`): the terms as Math nodes, with the detail map at its own tiling, parallax, a tie's vertex light and the blend mode. A Diffuse, a Glossy and an Emission node light them. A soft edge is one see-through surface, cut below alpha 4; blended materials are seen by camera rays only.
- **GLB, glTF, OBJ, FBX and USD** (`nwo/games/luna/blender_export.py`): the terms baked over UV0 into base colour, metal and roughness, normal and emissive maps, at up to twice the albedo's size where a detail map is tiled over it. No parallax. A vertex light that varies is also written as `COLOR_0`.
- **Highlight:** a moby's Phong exponent e becomes a GGX lobe of the same peak: alpha^2 = 2 / (4 x 2.2 e + 2), where 2.2 stands for the power being taken in display values. A tie's reflection has the viewer's roughness, 0.15.
- **Not the game's:** the game adds light, glow and highlight in display values, the exports in linear light. In glTF a strong, tinted highlight becomes metal, which hides some of the colour under it; a surface below glTF's fixed 4 % reflectance is made rough instead. glTF has no additive blending, so an additive material is see-through where it is dark.

**Stand-ins** (`nwo/viewer/luna_tod.py`, named in the Details tab): the three lights are the viewer's review lighting, encoded so that a white surface facing one light matches the viewer's other materials; fog is off; the self-lit scale and the moby's colour are 1; the default mask texture is read as black. Which pass a rendering mode goes to is inferred from the state: opaque in row 0, every other mode in row 1, additive as source alpha over one. The extra pass the game adds for moving point lights (0x00560764) is not drawn.

## New engine (A Crack in Time, All 4 One, Full Frontal Assault, Into the Nexus)

The new-engine levels hold no `main.dat`. `level_cached.psarc` carries `assetlookup.dat` and one payload file per asset
kind, `level_uncached.psarc` carries `highmips.dat`, and the browser picks the engine from the first level
(`LunaSource.engine`). The reader is `nwo/games/luna/newlevel.py` with the new-engine halves of `moby.py`, `tie.py`,
`texture.py` and `animation.py`, ported from ReLunacy's `NewEngineAssetLookup.cs`, `NewMoby.cs`, `TieMetadataNew`,
`TextureMetadataNew.cs`, `LoadTextureTable`, `LoadShadersNew`, `ShaderMetadataNew`, `ShaderReference.cs`,
`AnimationMetadataNew.cs` and `NewAnimationClipStorage.cs`.

### Asset lookup

`assetlookup.dat` is an IGHW of pointer tables: runs of 0x10-byte records (u64 id, u32 offset, u32 length) into one
payload file each. Every payload is its own IGHW.

| Section | Payload file | Contents |
| --- | --- | --- |
| 0x1D100 | `shaders.dat` | Materials |
| 0x1D140 | (in `assetlookup.dat`) | 4 bytes per texture: format, mip count, log2 width, log2 height |
| 0x1D180 / 0x1D1C0 | `textures.dat` / `highmips.dat` | A texture's mips below the top one / its top mip (parallel to 0x1D140) |
| 0x1D300 | `ties.dat` | Ties |
| 0x1D600 | `mobys.dat` | Mobys |
| 0x1D700 | `animsets.dat` | Animation sets |

The section at id + 1 of each table is a u32 region mask per asset (not read). All 4 One's `level_cached.psarc` also holds per-region copies of `collision.dat`, `region.dat`, `gp_prius.dat`, `sky.dat` and `instances.lua`; the files the browser reads are single.

### Models

- **Mobys:** the 0x100-byte section 0xD100 record has +0x18 u16 bangle count, +0x1C u16 joint count, +0x24 bangle array
  pointer, +0x28 skeleton pointer, +0x50 u64 animset id, +0x70 float scale, +0x98 u64 default bangle mask and +0xB0 u64 id. Section 0xD200 is its
  name, 0x5600 its u64 material ids (which the meshes' material numbers index), 0xE200 its vertices and 0xE100 its
  indices. Bangles, meshes, vertex formats and the skeleton are laid out as in the old engine, with pointers into the
  moby's own IGHW.
- **Ties:** the same 0x3400 record (0x80 bytes in ACiT; 0x90 in All 4 One and Into the Nexus, whose four extra words follow +0x80 and move no field), with its name at +0x64, vertices in section 0x3000 and indices in 0x3200. A mesh's
  material is the byte at +0x2A (or +0x26, by ReLunacy's `ResolveNewShaderIndices` rule), an index into the tie's
  section 0x5600. All 4 One uses the +0x26 byte. Normals are not rescaled by the per-axis scale.
- **Skeletons** may have several root joints (Ratchet: 225 joints, two roots). ReLunacy refuses those; the browser only
  requires parents before children.
- **Names:** every moby and tie carries its source path (`characters/hero/ratchet_rcf2/ratchet_rcf2.entity.irb`). The
  browser drops the extension and a file named after its folder: `mobys/characters/hero/ratchet_rcf2`.
- **Without geometry:** one moby, `zolar_pillar_coll_only_moby`, has no meshes (collision only). The model list marks it
  as having no geometry.

### Textures and materials

The texture format byte is the CELL_GCM code with 0x80 (swizzled), 0xA0 (linear), or bare (0x01-0x0B, read as 0x80 |
code). DXT is stored as blocks either way. The top mip comes from `highmips.dat`, or from `textures.dat` when the
texture's high-mip entry is empty.

The RSX registers are not in the texture's own record. Each material keeps a copy of the 0x20-byte descriptor of every
texture it binds, and the browser reads each texture with its binding's registers: the CONTROL1 remap (the same normal
map remap as the old engine) and the ADDRESS gamma mask. On 1,963 of 1,965 albedo bindings sampled over three levels,
R, G and B decode from sRGB: the new engine is gamma-correct, so its preview albedo is sRGB by the game's own data. The
Textures tab reads a texture with the first material binding that uses it.

A material payload has two records:

- **Section 0x5000 (0x80 bytes):** six int32 local texture numbers (albedo, normal, "expensive", detail and two
  auxiliary slots; -1 for none), +0x20 feature byte, +0x21 rendering mode (0 opaque, 1 blended, 2 additive, 3 blended
  in a later pass, 4 and 5 cutout, 6 sorted blend), +0x22 shader class, +0x23 flags (bit 0x02 double-sided).
- **Section 0x5D00 (0x40 bytes):** its name pointer, six u32 texture ids and six source path pointers.

The local textures are the parallel sections 0x5A00 (u64 keys, the id in the high 32 bits) and 0x5200 (the
descriptors). A binding finds its texture by id, the low 32 bits of the texture's 64-bit id. Failing that, it finds it
by the game's CRC-32 of the source path (reflected 0xEDB88320, initial 0xFFFFFFFF, no final inversion), which is the
high 32 bits. Every slot of Axiom City's 861 materials resolves.

### Materials with their own programs

A new-engine material of shader class 0x13 carries its own fragment programs. The viewer translates and draws them. Every other class uses programs in the game's executable and keeps the preview.

| | ACiT | A4O | FFA trial | ItN |
| --- | --- | --- | --- | --- |
| Materials with own programs | 1,091 | 840 | 987 | 599 |
| Distinct programs, as the viewer links them | 17 | 101 | 78 | 97 |

`nwo/games/luna/programs.py` reads and translates them, ported from ReLunacy's `NewEngineShaderBundle.cs` and `RsxFragmentTranslator.cs`:

- **Section 0x33001:** the programs. Each is a wrapper (+0x00 microcode size, +0x08 the RSX control word, +0x10 microcode offset, +0x14 patch group count, +0x18 one offset per group to a u16 count and that many u16 constant slots) and raw RSX (NV47) microcode.
- **Section 0x33002:** a table of u64 id, u32 size, u32 offset. Three programs are probe-lit, lightmapped and prelit; four put another pass first. The browser draws the probe-lit one, since a model on its own has no lightmap.
- **Section 0x33003:** selectors, u8 count and pairs of u8 source and u8 patch group: vectors the game takes from the drawn object. A Crack in Time has none.

The constants a patch group names are zero in the file; the engine writes the group's vector there for each draw. `nwo/viewer/luna_glsl.py` supplies those vectors and the vertex program's outputs, following ReLunacy's probe route.

**From the game:** the program, the material's constants, its textures with the binding's remap, gamma mask and wrap modes, the cutout, the blend mode and the one-sided flag. An own-program wall seen from behind is therefore not drawn.

**Stand-ins**, one profile for every material, named in the Details tab:

- The light probe, key light and reflection cube are the viewer's review lighting. Sun shadow is 1, fog is off and time is 0, so scrolling surfaces stand still.
- A Crack in Time's custom weapon paint (group 13) is mid grey, which its overlay blend leaves unpainted.
- The selector vectors (groups 19 and 20) are ones: material fully present, team colour untinted. A program that only subtracts the amount, or tests a value to be below it, gets 0 instead, because there the amount is a fade or dissolve (`object_vector`). Both values are inferred from the program, not read from the game.

**Native translation** in the viewer switches the programs off, back to the preview. Exports always use the preview. A program that cannot be read or translated is logged and the material keeps the preview.

### Animation

A moby's clips are those of its animset, found by the id at moby +0x50 in the level's 0x1D700 table. 142 of the mobys
that have a skeleton name an animset that their level does not hold. The animset's section 0xF000 holds one 0x40- or
0x60-byte record per clip, with the old fields at the same offsets except two:

- **+0x0C:** a u16 frame remap table (logical frame to stored frame; Ratchet's 1,015-frame idle uses one).
- **+0x1C:** not a root transform pointer. The new engine has no root transforms.

Frames have no 0x10-byte prefix, and an 8-bit track's value is base + byte, not times 4. A moby can hold two different clips with one name (Into the Nexus's Qwark has two `qwark_stand_idle`); the clip list numbers them (`qwark_stand_idle (1)`, `(2)`), so the clip picker and the exports' timelines keep both. The skeleton, control block
and pose decode are the old engine's.

## Inspecting

```
python -m nwo.games.luna.inspect --game <title folder> --output-root <folder> --summary --verify
```

`--verify` decodes every moby, tie, material, texture (resident and streamed) and clip of every level's own copy (a partial clip's joint weight bytes are also checked as tenths of 255), and counts failures by cause. The reports are `summary.json` and `verify.json` under the output root. Every one decodes on the PSN releases (Full Frontal Assault: its trial):

| | ToD (`NPUA80965`) | QfB (`NPUA80145`) | ACiT (`NPUA80966`) | A4O (`NPUA80695`) | FFA trial (`NPUA80642`) | ItN (`NPUA80908`) |
| --- | --- | --- | --- | --- | --- | --- |
| Mobys / ties | 3,012 / 2,048 | 569 / 314 | 3,432 (and 1 without geometry) / 2,450 | 2,181 / 2,025 | 1,406 (and 3 without geometry) / 1,159 | 982 / 1,219 |
| Entries after merging | 2,657 | 493 | 2,750: 896 mobys, 1,854 ties | 2,612: 916 mobys, 1,696 ties | 811: 284 mobys, 527 ties | 1,549: 456 mobys, 1,093 ties |
| Materials | 10,521 | 1,985 | 14,179 | 6,493 | 6,220 | 3,780 |
| Textures | 22,591 | 4,666 | 30,178 (30,126 named) | 13,742 (13,709 named) | 11,984 | 7,643 (7,615 named) |
| Full clips | 11,337 | 2,870 | 14,907 | 16,818 | 11,699 | 5,009 |
| Partial clips (with tenths; weighting no joint) | 833 (0; 28) | 390 (0; 4) | 1,308 (0; 43) | 1,410 (346; 49) | 1,839 (247; 35) | 754 (68; 0) |

All 4 One's EU release (`NPEA00356`) indexes to the same counts.

## Credits

The PS3 reader follows ReLunacy's code and the reverse engineering behind it. ReLunacy is by NefariousTechSupport (the original Lunacy) and VELD-Dev with its contributors. Its README credits chaoticgd (3D rendering), MilchRatchet (editor ideas from Replanetizer), PredatorCZ (InsomniaToolset, the basis of much of the format work) and Neigy/Fianshoo (texture, volume and trigger research). The class-name tables (`nwo/games/luna/data/tod.classes` and `qfb.classes`) are ReLunacy's, recovered from the games' own lookup-enum debug files. ReLunacy is GPL-3.0, as is this project.
