# PS2 games

The browser reads disc images of the four PS2 games in place: Ratchet & Clank (`rac1`), Going Commando (`rac2`), Up Your Arsenal (`rac3`) and Deadlocked (`rac4`). It offers models, textures, skeletal animation and model export with skeletons, skin weights and clips. The [level viewer](#levels) shows whole levels in the light the games store.

The reader is `nwo/games/ps2/`; `nwo/games/ps2_game.py` registers one `Game` record per title.

## Picking a disc

**Disc image…** picks an `.iso`, `.bin` or `.img` file with 2048-byte sectors. A folder works too when it holds exactly one of the games' images. `SYSTEM.CNF`'s boot executable says which game it is, else the volume name. The default output folder of an image is under Documents, not beside the image.

The first open of a disc unpacks every level in worker processes (15 to 40 seconds) and stores the index under `.cache/ps2_<game>/`.

Checked discs: Ratchet & Clank `SCUS_971.99`, Going Commando `SCES_516.07` (the PAL review disc), Up Your Arsenal `SCUS_973.53` and Deadlocked `SCUS_974.65`. Other regions go through the same tables and are not checked.

A level whose data does not unpack to the size its index gives is left out with a warning. That happens where an image has unreadable sectors stored as zeros.

## What is listed

| Folder | Contents |
| --- | --- |
| `mobys/` | Characters, enemies, pickups, moving objects, and the classes scenes (Up Your Arsenal) and missions (Deadlocked) load |
| `ties/<level>/` | Level pieces |
| `shrubs/<level>/` | Small scenery |
| `gadgets/` | What Ratchet holds |
| `armor/` | Ratchet's armours and skins, and his wrenches (not in Ratchet & Clank) |
| `ship/` | The hulls of Ratchet's ship (Up Your Arsenal) |

Every level carries its own copy of a class, with textures quantised again for that level. Copies merge when their class bytes are equal and their pictures look alike (`source.SAME_LOOK`); the one with the largest pictures is read. A copy that differs gets `@<level>`.

The discs hold class numbers only. The names in `nwo/games/ps2/data/` come from modders (Wrench, then Replanetizer), so they are descriptions, not the games' names, and some are wrong or missing.

A moby's looks are its packet lists: the body with its low detail version, each bangle (a part the game shows or hides), and the metal layer (chrome or glass reflections drawn over the body).

## Clips

A character's clips are its class's sequences, listed by slot (`seq_04`): the discs name none, and which slot the game plays when is decided by its code. A one-frame sequence is a pose.

Ratchet's sequences are stored apart from his class, and the browser lists them for his class and his armours:

| Clips | Where they come from |
| --- | --- |
| `ratchet_<slot>` | The levels' own list (Ratchet & Clank, Going Commando, Up Your Arsenal); class 9207, which has no mesh, in Deadlocked |
| `ratchet_<slot>` on multiplayer skins | Class 5916 (Up Your Arsenal), whose 86-joint skeleton the skins share |
| `menu_<n>` | 28 sequences the menus play (not in Deadlocked) |

A slot that differs between levels would be listed again as `<name>@<level>`; none does on the checked discs.

**Timing.** Each key frame lasts a number of ticks, taken as 60 a second. The clip is sampled at 30 frames a second when every key lies on an even tick, else at 60, with the values between two keys interpolated. A looping sequence runs from its last key back to its first. Some clips move the character through the scene; that motion is in the joints.

**Scale joints.** The games can scale a joint without its children. A joint transform in glTF or Blender cannot, so such a joint gets an extra one, `joint_012_scale`, that holds the scale and takes over its vertices.

Classes 1 and 2 (Up Your Arsenal also 5952 and 5953) hold sequences but no skeleton or mesh. They name joints of another skeleton and are not offered.

## Formats

- **Disc** (`disc.py`): files are addressed by sector. Ratchet & Clank's table is at sector 1500, the later games' at 1001.
- **Compression** (`wad.py`): an LZ stream with a `WAD` header.
- **Level** (`level.py`): a core index and a core block with the class tables and texture tables. A class ends where the next block starts.
- **Textures** (`gs.py`): 8-bit indexed with a 256-colour palette whose index bits 3 and 4 are swapped; alpha 0x80 is opaque. Deadlocked's level textures are in PSMT8 block order. Its armour and mission pictures are in rows.
- **Mobys** (`moby.py`): packets of VIF data with a vertex cache and matrix slots that carry over between packets; up to three joints a vertex.
- **Skeleton** (`moby.py`): inverse binds. Ratchet & Clank, Going Commando and Up Your Arsenal store four rows with the translation last and parents as scratchpad addresses. Deadlocked stores three rows with the translation in the fourth column and parents as joint numbers, except class 4232, which kept the earlier layout.
- **Sequences** (`anim.py`): a header, then frames in one of three forms. The first three games store a quaternion per joint and records for scales and translations (plain), or deltas to a base block (packed; not in Ratchet & Clank). Deadlocked stores streams: per joint component a table byte says whether the value is a constant, a base plus a signed byte times 4, or a 16-bit value per frame. The stored quaternion is the conjugate of the joint's rotation.
- **Scale inheritance**: a flag on each scale record in the first three games; bit 7 of the joint's parent word in Deadlocked. The second is read from the classes Deadlocked shares with the earlier games, where the two agree in every case.
- **Ties and shrubs** (`static.py`): packets replayed in the order the GS receives them. The later games' tie normals go through the class's lighting remap; Deadlocked's normal records follow a 16-byte header.

The games are Z-up with a moby's front along +X. The reader turns (x, y, z) into (y, z, x).

## Levels

The Level type lists the disc's levels and loads one as a scene (`scene.py`, `world.py`; drawn by `nwo/levels/vertex_lit.py`). Its layers are the zones of the zone list:

| Zone | Contents |
| --- | --- |
| `terrain`, `terrain_chunk_<n>` | The ground and large structures. The chunks are the parts the later games stream while Ratchet moves |
| `ties`, `shrubs` | Level pieces and small scenery, one instance per placement |
| `mobys`, `mobys_mission_<nn>` | Characters, crates and other objects where the level places them, [moving](#what-placed-mobys-play). The later games tie some to a mission |
| `effects`, `particles`, `point_lights`, `mobys_spawned` | Ratchet & Clank only: what the running level makes ([below](#what-a-running-level-makes)) |

A picked model opens in the Model tab, except terrain, which has no entry there.

**Game vertex light** is the default lighting. The games light no pixel: they add two directional lights to a stored colour per terrain vertex, per light slot of a tie and per normal of a shrub, and draw texture x colour. The viewer computes those colours the same way and applies the level's own fog (**Haze**) and sky (**Sky**). On sampled terrain, ties and shrubs of Ratchet & Clank and ties of Going Commando and Up Your Arsenal the bytes equal those of OpenRAC's ports of the console code; Deadlocked's light has no such reference. **Viewer rig** and **Shared HDRI** are previews.

Not shown:

- What level code changes on the objects a level places: colours, positions, visibility, and any animation past the one they start in. Every mission's mobys are in the list at once.
- Mobys whose class has no mesh (triggers, sounds, logic) or no data on the disc. The status line counts them.
- Water, particles, point lights and created objects of Going Commando, Up Your Arsenal and Deadlocked, and the turning of the sky shells.
- The second texture pass of ties.
- The fades between two light sets that level code gives a moby. The placed record has room for one, but none of the four discs uses it, so the set a moby is placed with is the one it starts in.

### What placed mobys play

`moby_motion.py` picks one sequence a class and `nwo/levels/level_motion.py` plays it on the video card. **Animate** holds it. No file names an idle. The games start every moby on its class's sequence 0 at the first key, all in step, and repeat it at 60 ticks a second until the class's update function changes it. That start is read in Ratchet & Clank's decompiled code and Deadlocked's, and taken to hold for the two games between them. A picked moby's `class` line names the sequence and whose choice it is:

| Note | Meaning |
| --- | --- |
| class without code | The level program's class table gives the class no update function, so sequence 0 simply repeats. Read from the disc, all four games |
| its code's start | Ratchet & Clank only: Lombyte's C of the class never changes the animation (`KEEPS`), or its first state sets this sequence (`STARTS`) |
| assumed | Sequence 0, because nothing readable says otherwise. This is most classes, and all with code in the later three games |
| held | Also assumed, but the sequence does not run back into its start, like a door that opens. The moby stands in its first key |

The held rule is this browser's own: the step from the last key to the first must turn a joint by over 30 degrees, or move one by over half a model unit, and be over 2.5 times the largest step between two keys. Classes the first two notes cover are never held.

Approximate or left out:

- The stored light of a vertex is computed for the first pose and does not follow the moving normal.
- A clip of over 240 sampled frames is sampled more thinly, evenly over its loop.
- Speeds other than 1 that a few classes' code sets, and blends between sequences.
- Ratchet at the level's start plays the first of his own sequences, which is assumed to be his idle.

### Metal layers and bangles

A class's metal layer is drawn over its body under **Game vertex light**, as OpenRAC's notes and rac-rs2 describe the console's pass. The other lightings leave it out. A vertex's normal looks up the level's chrome (128 x 128) or glass (64 x 64) map, turned to the line from the camera to the object. Each light adds a quarter of what it adds to the body to a grey of 0x70, and the layer fades out between 8 and 24 units from the object's sphere, which is the first 16 bytes of its sequence. The maps are the first two pictures of the stash of moby textures in the later three games. Deadlocked's are not swizzled, unlike its other textures, and equal Up Your Arsenal's. The formula is read from Ratchet & Clank and Up Your Arsenal and taken to hold for the other two games. The console pulls the layer a hair towards the camera; the amount used here (0.2% of the distance) is this browser's.

Bangles stay off on a class with a body. Going Commando and Up Your Arsenal keep the shown ones in a word of the moby that starts at zero, which means the body alone; pieces of a broken crate are objects of their own that show one bangle. Deadlocked's word is not identified, so its default is assumed to be the same. Ratchet & Clank places no class with bangles.

Not drawn: the glow colour that makes some packets of a class unlit (lamps, eyes).

### What a running level makes

Water, most effects, particles, point lights and many objects are in no file: the level's own program makes them each tick. For Ratchet & Clank (USA) the browser runs that program, read from the disc, in a small emulator:

- `ee.py` translates the Emotion Engine's and VU0's instructions to Python, a block at a time. The console's devices are left out.
- `runtime.py` loads the level as the game does, runs its ticks and reads what they leave in memory: the draw callbacks' quads and strips, the particle pool, the eight point lights and the mobys past the placed ones. Each level is a separate build, so functions are found by a hash of their instructions (`SIGNATURES`).
- `live.py` records about 3.5 seconds (30 frames a second) in a separate process and closes them to a loop. This takes one to two and a half minutes the first time a level is opened, while the level itself is already usable. The loop is then kept in `.cache/ps2_rac1/level_effects/`.
- `effects.py` holds what is written out by hand instead of recorded (below).
- `nwo/levels/live_effects.py` draws both with the console's blending, under **Game vertex light** only. **Animate** holds them.

**Written out by hand.** Pools and rain are computed while the level is shown, so they have no loop and follow the viewer's camera. They are there as soon as the level's program has started, before the recording is done. `runtime.Program.own_effects` takes what differs a level from the running program (tiles, textures, strengths, the height map) and leaves both out of the recording.

- **Pool water** (Novalis, Rilgar, Umbris, Pokitaru, Hoven and Oltanis Orbit): tiles of 16 x 16 cells whose heights follow a wave equation, stirred by random drops, with a scrolling surface and a reflection picture placed by the view. The game shows a tile only near the camera; here all are shown. Umbris' water is shown although its objects are switched off when the level starts. Rilgar's flood is not: it is absent until the flood begins.
- **Rain** (Batalia and Oltanis): drops and splashes around the camera, over the level's own height map and collision grid. Drops go through objects, which the game lets some splash on. The game's particle list, which is full in Batalia, does not limit them. Hoven's snow is another particle and stays recorded.

Both were checked against the game's code in the emulator. From the same heights and drops, the waves of all six levels stay within 0.0000001 unit over 400 ticks. The drawn corners lie within 0.0005 unit, and brightness within 1 of 255. Rain hits the same ground as the game's.

How it differs from play:

- Ratchet stands at the level's start and nobody touches the controller. Every object is awake at once, however far away, up to what the game's update list holds; so enemies fight, and emitters run, that would wait for Ratchet.
- Recorded effects that depend on the camera or appear only near Ratchet are drawn for the start. What the code draws in screen space is left out, and so are Ratchet's wrench, Clank and his packs.
- Created objects are shown in the first frame of their first clip, with the light of the moment they appear.
- Point lights are added per vertex to everything, as the game does for terrain. Its ties, shrubs and mobys take one merged light an object. The point lights stored in the level files are not drawn: the game only tints Ratchet with them.
- Recorded water (seas, falls) and other steady surfaces run on over the loop's seam; particles and objects jump there.

## Limits

- The shading is a labelled preview: the texture under the viewer's light. The games' vertex lighting is drawn in the [level viewer](#levels) only.
- Texels under half alpha are cut out where at least a tenth of a texture is solid. A mostly see-through texture is drawn solid.
- Some classes have no texture on the disc because the game binds one while it runs (Going Commando's ship). They are drawn untextured, with a note.
- Up Your Arsenal's Clank takes the first of his two skins. For the class scenes load this is inferred.
- The Model tab shows a metal layer without its reflection; the [level viewer](#metal-layers-and-bangles) draws it.
- A tie's second texture pass is not drawn; the model's notes say so.
- A flat card seen edge-on gives an empty thumbnail.

## Checking a disc

```bash
python -m nwo.games.ps2.inspect --game <disc image> --output-root <folder> --summary --verify
```

This decodes every model and texture and poses every clip. `tests/test_ps2_game.py`, `tests/test_ps2_anim.py`, `tests/test_ps2_levels.py`, `tests/test_ps2_live.py` and `tests/test_ps2_effects.py` read one level of each disc named by `RAC1_ISO`, `RAC2_ISO`, `RAC3_ISO` and `RAC4_ISO`.

## Credits

- [Wrench](https://github.com/chaoticgd/wrench) by chaoticgd and contributors, GPL-3.0-or-later: the disc, level, class, texture and compression formats this reader is written from, and most of the names.
- [OpenRAC](https://github.com/OpenRAC/OpenRAC), MIT, Copyright (c) 2026 Krystof "Lynder063" Malinda: notes on normals, metal packets and how they are lit, bangles, gadget banks, ships, scene classes and animation frames, and the terrain, light, fog and sky of levels. They credit ReRAC (ISC).
- [ratchet3-pc-remaster](https://github.com/sneid1/ratchet3-pc-remaster), GPL-3.0: the packed animation frames, as its `port/uyafmt` describes them.
- [rac-rs2](https://github.com/AsobiCodes/rac-rs2), GPL-3.0: how the metal layer's map is turned to the camera, which the shader in `nwo/levels/vertex_lit.py` follows.
- [Replanetizer](https://github.com/RatchetModding/Replanetizer) by the RatchetModding contributors, GPL-3.0: further class names.
- [Lombyte](https://github.com/lombyte-project/Lombyte), GPL-3.0: the decompiled rules of Ratchet & Clank's pools and rain, which `effects.py` follows, and how its mobys start and which of its classes keep or set their animation (`moby_motion.py`).
- [rac4-decomp](https://github.com/OpenRAC/rac4-decomp), GPL-3.0: how Deadlocked's constructor starts a moby. No code of it is used.
- [Map-O-Matic](https://github.com/badger41/ratchet-map-o-matic): its documented findings on Deadlocked's light scales and 5-bit colours. No code of it is used.
