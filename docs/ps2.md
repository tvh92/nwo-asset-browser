# PS2 games

The browser reads disc images of the four PS2 games in place: Ratchet & Clank (`rac1`), Going Commando (`rac2`), Up Your Arsenal (`rac3`) and Deadlocked (`rac4`). It offers models, textures, skeletal animation and model export with skeletons, skin weights and clips. The [level viewer](#levels) shows whole levels in the light the games store.

The reader is `nwo/games/ps2/`; `nwo/games/ps2_game.py` registers one `Game` record per title.

## Picking a disc

**Disc image…** picks an `.iso`, `.bin` or `.img` file with 2048-byte sectors. A folder works too when it holds exactly one of the games' images. `SYSTEM.CNF`'s boot executable says which game it is, else the volume name. The default output folder of an image is under Documents, not beside the image.

The first open of a disc unpacks every level in worker processes (15 to 40 seconds) and stores the index under `.cache/ps2_<game>/`.

Checked discs: Ratchet & Clank `SCUS_971.99`, Going Commando `SCUS_972.68` (v2.00), Up Your Arsenal `SCUS_973.53` and Deadlocked `SCUS_974.65`. Other regions go through the same tables and are not checked.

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
- **Second texture pass** (`static.py`, `Layer`): from Going Commando on, a tie packet can be drawn twice, over the same triangles. The second pass has its own texture, one colour instead of the light, a blend setting and a value per vertex ([below](#the-ties-second-texture-pass)).

The games are Z-up with a moby's front along +X. The reader turns (x, y, z) into (y, z, x).

## The Model tab's light

**Game vertex light** (`model_light.py`, drawn by `nwo/viewer/vertex_light.py`) is the lighting these games start with in the Model tab. It is the [level viewer's](#levels) sum: two lights of a level, added to a colour per vertex in whole bytes, and texture x colour in display space, without a tonemap. The lights stay with the model as the camera goes round it, and normals follow the clip that plays.

- A model is lit as its first placement in the level it is read from, which its notes name: that one's light set and colour, with the lights turned as it stands there.
- What no level places (Ratchet, Clank, weapons) takes light set 0 and the colour that most mobys on that set have. The running Up Your Arsenal gives them exactly that in levels 1, 4 and 9; for the other three games it is assumed. Armour and other global files use the disc's first level.
- The chrome or glass [metal layer](#metal-layers-and-bangles) is drawn over the body. In a level it fades out between 8 and 24 units away. Here it is always whole.
- Point lights and fog of a level are left out.

## Normals in exports

The packets store a vertex again wherever a strip, a joint set or a texture seam ends, often with another normal. Under Blender's lights that draws creases over round shapes, such as Ratchet & Clank's blimp (class 795). Exports to every format therefore give vertices at one place one normal where the faces that meet there bend less than 44 degrees (`nwo/export/merge_normals.py`); sharper edges keep theirs. Parts of one surface are smoothed over a texture seam; the metal layer, bangles and lower details are each kept apart. Positions, UVs, weights and vertex counts do not change, and `export.json` notes how many normals did. This is a choice of this browser, not game data: the Options... checkbox *Merge normals* (`ExportOptions.merge_normals`, on by default) turns it off, and the 3D view and the level viewer always use the stored normals.

## Levels

The Level type lists the disc's levels and loads one as a scene (`scene.py`, `world.py`; drawn by `nwo/levels/vertex_lit.py`). Its layers are the zones of the zone list:

| Zone | Contents |
| --- | --- |
| `terrain`, `terrain_chunk_<n>` | The ground and large structures. Negative texture coordinates are stored doubled; this follows from the fragments' shared edges (eight levels of the four games), not from the game's code. The chunks are the parts the later games stream while Ratchet moves |
| `ties`, `shrubs` | Level pieces and small scenery, one instance per placement |
| `mobys`, `mobys_mission_<nn>` | Placed objects that are part of the level: doors, machines, lamps, traffic, [moving](#what-placed-mobys-play). The later games tie some to a mission |
| `characters`, `crates` | The other two [kinds](#kinds-of-mobys) of placed objects. They start switched off |
| `characters_missions`, `crates_missions` | Those that belong to missions, of all missions together. They start switched off |
| `hidden_at_start` | Not in Deadlocked: placed objects that the game [hides at first](#hidden-at-the-start). It starts switched off |
| `effects`, `particles`, `point_lights`, `mobys_spawned` | What the running level makes: all of it in Ratchet & Clank ([below](#what-a-running-level-makes)), part of the first two in Going Commando and of the first three in Up Your Arsenal |

A picked model opens in the Model tab, except terrain, which has no entry there.

**Game vertex light** is the default lighting. The games light no pixel: they add two directional lights to a stored colour per terrain vertex, per light slot of a tie and per normal of a shrub, and draw texture x colour. The viewer computes those colours the same way and applies the level's own fog (**Haze**) and sky (**Sky**). On sampled terrain, ties and shrubs of Ratchet & Clank and ties of Going Commando and Up Your Arsenal the bytes equal those of OpenRAC's ports of the console code; Deadlocked's light has no such reference. **Viewer rig** and **Shared HDRI** are previews.

### The ties' second texture pass

A lamp's glow, a shine on metal or a moving light band is a second pass over a tie's triangles. Ratchet & Clank has none. The viewer draws both passes in one. Each gets the fog by itself, as in ratchet3-pc-remaster. The texture coordinates come from one of four rules:

| Rule | Coordinates | Where |
| --- | --- | --- |
| Normal | 0.5 + 0.48 x the normal, seen from the camera (right, down) | Going Commando |
| Eye | 0.5 + 0.3 x the direction from the camera to the piece, reflected at the normal | Up Your Arsenal, Deadlocked |
| Sphere | A sphere map in the class's own axes | One class of Up Your Arsenal (Veldin's 7210) |
| Stored | Per vertex, moved by a texture matrix | Going Commando's level 26, Up Your Arsenal's levels 7, 8 and 27 |

The result is added to the first pass, by a constant or by the first texture's alpha, or it replaces the first pass. The rules and their constants were read from the level programs and the VU0 program on the discs. Two things are inferred. The sign of the camera's right and down axes follows from the shape of the matrices. The sphere rule takes the real vertex positions where the console takes rounded ones, and an exact square root.

Deadlocked's reflections are faint: its first textures let little through and most of its reflection pictures are black.

**Sliding textures** (`scenery.py`): the texture matrices stand still, except where an object of class 3334 moves one. Its speed is in the level's gameplay file. Going Commando's level 26 has a constant in its code instead. Levels with moving ties are Going Commando's 9 and 26, Up Your Arsenal's 7, 8 and 27, and Deadlocked's 11, 14, 31 and 34. **Animate** runs them on the viewer's clock. Speeds are rounded by at most 0.0005 turn a second, so nothing jumps when the clock starts again after 1024 seconds.

### Wind

Plants and hanging pieces lean in the wind: classes of shrubs in all four games, and of ties in the first three. A leaning model shears by a share of its height, at most about an eighth. A slow gust and a small circle add up, from a table of 256 sines, one step a frame. Two bits of the class say whether it sways at half or full strength. The effect fades with the distance from the camera and ends at 77 units.

The rule is OpenRAC's reading of Ratchet & Clank (`nwo/levels/sway.py`). The same instructions, constants and table are in the level programs of the other three games. **Animate** runs it at 60 frames a second, or at 50 for a PAL disc. It repeats after 512 frames, so nothing jumps when the viewer's clock starts again. A level without anything that moves is not redrawn.

Each instance has its own phase, from the memory address of its matrix. The order and spacing of those addresses are known, but the first one is not, so the phases are the game's up to a shared start. That start, taken as 0, is inferred. For Ratchet & Clank's ties the unknown start also changes which neighbours share a phase. In the later games all ties sway together, because their code leaves the phase at one value.

Not shown:

- What level code changes on the objects a level places: colours, and any animation past the one they start in. Positions and visibility follow the code in Ratchet & Clank ([below](#objects-that-move-by-themselves)), Going Commando ([below](#going-commandos-placed-objects)) and Up Your Arsenal ([below](#up-your-arsenals-placed-objects)) only. Every mission's mobys are in the list at once.
- Mobys whose class has no mesh (triggers, sounds, logic) or no data on the disc. The status line counts them.
- Particles, point lights, created objects and most water of Going Commando, and all of these of Deadlocked. Of Up Your Arsenal, what only happens now and then ([below](#what-up-your-arsenals-objects-give-off)). Going Commando's open seas ([below](#going-commandos-open-seas)), weather ([below](#going-commandos-weather)) and some lamps ([below](#going-commandos-lamps)) are shown.
- The star sprites of one Going Commando level (2) and of some Deadlocked levels.
- The fades between two light sets that level code gives a moby. The placed record has room for one, but none of the four discs uses it, so the set a moby is placed with is the one it starts in.

### The moving sky

The sky is up to eight shells around the camera, drawn one over the other. `sky.py` turns them with the viewer's clock, so **Animate** holds them, and a sky where nothing moves does not redraw. The turning runs on where the clock wraps. No game code is run for it. A tick is one field: 60 a second, 50 on a PAL disc.

| Game | Where the turning comes from |
| --- | --- |
| Ratchet & Clank | Constants in each level's code (a turn takes 25,000 to 262,144 counts), written out in `SPINS`. The angle starts at half a turn |
| Going Commando | A table in the level's program on the disc: radians a frame for each shell, from 0. A frame is taken as one tick, the game's full speed. In a program without the expected code the sky stands still |
| Up Your Arsenal, Deadlocked | Each shell's header: three start angles, then what a tick adds to each, in 65,536ths of a turn |

- The angles turn about Z first, then Y, then X.
- In Going Commando's two Aranos levels (0 and 14) the game multiplies the speed by how far the camera looks along the level's X axis. The viewer does the same with its own camera. In one camera state of level 0 the game takes the Y axis instead; that is not applied.
- **Stars** (Ratchet & Clank levels 0, 2, 5, 6, 7, 13, 15 and 17): 128 or 256 sprites between two shells, added to the picture. Most stand still and flicker, 8 to 16 cross the sky, and six in level 6 glow in turn. Numbers, sizes, colours, paths and pictures are the game's. The places and the flicker are random in the game and depend on all that happened before, so here they are one possible sky, the same every time.

### Kinds of mobys

A level opens without its entities; a tick in the zone list brings them back. Which class is what is in `nwo/games/ps2/data/<game>.kinds`, a line for each character or crate with where that is known from. The discs make no such difference, so the rule is this browser's own:

- **Characters**: Ratchet, Clank, the people and robots he meets, and whatever attacks him: enemies, their craft, guns and mines.
- **Crates**: crates, and what lies about to be picked up: bolts, ammo, nanotech, gadgets, weapons. In Ratchet & Clank they stand where the level's start lets them fall: on the ground, or on the crate of their group below (`ambient.crate`). One that would fall more than 3.5 units stays where the level has it, because it stands on another object.
- **Mobys**: everything else. Animals that only decorate, traffic, an arena's audience and the empty turrets and vehicles of multiplayer maps count as part of the level, and so does every class that is not clear.

### Hidden at the start

Ratchet & Clank places objects that it does not draw until something happens: Ratchet comes near, a race or a boss fight begins, a mission is done. These are in the zone `hidden_at_start`, at the place the level gives them, except for what its code moves at the start. The zone holds objects of every kind and wins over the others: a character or a crate in it does not show when only `characters` or `crates` is on. What such an object makes goes with it: a teleporter's leaves, the rays around an infobot, the ball in a nanotech crate.

`hidden.py` sorts by placed object, not by class, because often only some of a class are hidden. Most rules read a setting of the object, as the class's code does at the start (Lombyte, `src/overlays`; each rule names its file). Some objects hide whole groups: the arena's courses in Kalebo III, the crates behind Quartu's codebot slot, the platforms of the last fight. `LISTED` holds 48 objects in six levels that no setting explains. They were hidden while the level's own program ran from its start.

- **Loaded later:** a placement's word at 0x08 says when the level loads it: bit 1 until its mission is done, bit 2 from then on. An object with only bit 2 is not in the running level at the start (582 in all levels). It is in this zone and hides nothing itself.
- **Held back:** nests and spawners (classes 455, 1281 and 1885) name the enemies they send out later. Some nanotech crates come only after a number of tries at their mission, gold weapons of even numbers and one teleporter only when the game is played again after its end, and Orxon's ships and most of its crabs only when Ratchet is played there.
- The rules were compared with all 19 levels running in the emulator, ten ticks after the start, object by object. They agree, except for six frogs in Nebula G34 that were too far away to have started, and for what is out of reach.
- An object that waits for Ratchet to enter a box shows if he starts in it: Novalis' large carrier, and one transport each in Kalebo III and Veldin Orbit.
- **Out of reach is not hidden.** Class 258 hides groups and single objects while Ratchet is outside an area (about 280 at the start, most in Gaspar, Umbris and Oltanis Orbit), and sentry-bots, robot dogs and some troopers show only while the camera is in theirs. These stay in their usual zones, as nothing else here is cut off by distance.
- Models the game never draws are left out and are not in the zone (`NEVER`): the tiles that stand for water, and the bodies of vents, conveyor belts, ripples and Rilgar's electric gates, whose light is drawn as an effect, and what takes itself out of the level at once. A placement whose draw distance (0x20) is 0, like Veldin's barrier, is never drawn either.
- Ratchet himself, hidden when Orxon starts, stays with the characters. The bolt crate around ten of Nebula G34's hidden frogs is made by their code and is not shown.
- What a cleared level or a second play changes is not followed: the zone shows what comes with it, but nothing goes away.

Ratchet & Clank is sorted by the code of each class in Lombyte, the later games by the modders' names. Of the classes without a name (most of Going Commando's) the model decided; those lines end with `(look)`.

### Objects that move by themselves

Much that Ratchet & Clank places is somewhere else as soon as the level runs, or moves for ever: traffic, ships, taxis, fans, lifts, platforms, signs, birds. `ambient.py` writes out by hand what each class's code does without Ratchet (Lombyte, `src/overlays`; each rule names its file). `movements` gives a `Still` or a `Moves` for each placed object. The viewer plays a movement as a loop of keys, on the video card. **Animate** holds it.

- **Places at the start:** objects that their code puts elsewhere, turns or sizes stand as the code leaves them: doors that are open, lifts at their waiting end, buttons, pieces of machines, things put on the ground.
- **Missions are done, for what moves by them:** lifts, doors and shuttles that a mission sets going are where the game has them afterwards: Aridia's transport pod and the ship's doors there, the doors of Rilgar's, Umbris' and Orxon's missions, Oltanis Orbit's hangar, Oltanis' folding column, the platform of Hoven that waits for an object, and Batalia's shuttle, one taxi of Rilgar and three teleporters of Pokitaru, which the game shows only then. What the missions blow up or take away stays: Nebula G34's warship, for one, bobs whole.
- **Every bridge is out**, also those that a player cranks or switches out: Novalis', Eudora's two, Rilgar's, Nebula G34's drawbridge, the one of Umbris and Oltanis Orbit's four halves.
- **Paths:** most ships fly a smooth curve through a path's points, by the same code (`shared/vehicles/gunship.c`). They start at the point nearest to where they are placed and go round for ever. A lap is taken whole, so the first stretch, which skips a point in the game, passes that point here. Ships that fly once and are gone, such as Novalis' carrier, do so again and again.
- **Swings:** bobbing and rocking follow the code's rates. Those of one object seldom come round together, so each is changed a little, mostly by under half a percent, to close the loop.
- **Joints:** `TURNS` lists joints that code turns on top of the sequence: the blades of Eudora's plows, the propellers of Pokitaru's boats, the vendor's sign. The code names a joint by one of the class's lists of joints, whose last one turns (`moby.listed_joint`).
- **Trails:** `ambient.where` tells `particles.py`, `spawned.py` and `attacks.py` where the ships of a class are, so that smoke, sparks, haze, rings and bombs leave from the ships that are drawn.

The places were compared with all 19 levels running in the emulator, at their start and with every mission marked as done. Where nothing is random or left to the camera they agree to a few hundredths of a unit. What differs from the game, or is assumed:

- Random starts, offsets and speeds are within the game's ranges, but the same every time a level is opened.
- The game keeps many ships level while the camera does not see them, slows and shrinks Novalis' jets with their distance, lets part of Kerwan's traffic wait, and moves some objects only near the camera. Here all fly at full speed and size, and lean as ships in view do. Novalis' jets are drawn up to a height of 150, in the middle of their fade.
- The traffic around Kalebo III has one speed, the middle of the game's range. In the game each ship has its own and trades it with the one ahead.
- What waits for Ratchet waits: lifts, taxis, doors, cranks, and shuttles that no mission moves stand where they do before he comes. In the running levels some lifts of Kerwan, Gaspar and Orxon moved because he stood near; these stay as placed.
- Hoven's Planet Buster bobs by 0.14 units, measured in the running level: its code asks for 0.7 and a spring holds most of it back. The distances between the cars of Kerwan's train are measured too.
- That the rings of Eudora's floating platforms turn about their own upright axis is inferred. Three of that level's bolt cranks spin in the emulator, for which its code gives no reason, so they stand still here.
- Some classes set a colour of their own when a level starts, which the light then goes over instead of the stored one: Versa-targets (758, 803) and a few more (`world.RECOLOURED`). Colours that change later are not followed.
- The swinging Versa-targets (803), which turn to Ratchet, stand as placed. So do Orxon's gates, which open by what the player has done, and one of Drek's fleet's doors.
- Going Commando has [rules of its own](#going-commandos-placed-objects). So has [Up Your Arsenal](#up-your-arsenals-placed-objects). Everything of Deadlocked stands where it is placed.

### Enemies and characters

`walkers.py` holds the same kind of rules for Ratchet & Clank's characters: what each does while Ratchet is far away or unnoticed. Chasing and attacking are left out. A rule runs the class's own steps, 60 a second (Lombyte, each rule names its file; the ships of classes 1319 and 1843 are read from the level's program itself, `FUN_L11_0031a438`), with the sequence that plays at each tick and its blends (`Track`).

- **Roam around their place:** horny toads (749), frogs (827), puffoids (1246), extermibots (623), constructorbots (612), anklebiters (238), sentrybots (44), sand sharks (580), and in the air scoutbots (252), peckbots (577), robosquawkers (63) and Orxon's darters (1199).
- **Follow a path:** tanks (253, 625, 1454), amoeboids (133, 572, 865, 866), sharkigators (35, and 1059 in the pools of Umbris: they swim where the water is high, else wade), commandos (638), interceptors (8), the spiderbots of Quartu (123), Hoven's helicopters (336), Blarg ships (1319, 1843), and the mines 643 and 1112.
- **Hover or turn in place:** 52, 101, 631, 835, 933, 1110, 1126, 1356, 1388.
- **Stand, but elsewhere, in another size or with another sequence than placed:** 28, 452, 573, 574, 578, 1048, 1202, 1231, 1262, 1401, 1440, and Eudora's woodcut bots (563), which chop where their settings give them a tree.
- **Stand still in the game too:** the people, and the classes 29, 30, 77, 193, 217, 294, 340, 347, 455, 621, 857, 1023, 1041, 1068, 1196, 1201, 1267, 1818 and 1885, until Ratchet comes.

A character that plays one sequence shares it with its class. One that changes gets a clip of its own, 15 keys a second. Speeds, turning, heights and the share of each sequence agree with the recordings of the running levels, mostly within a tenth. What differs from the game, or is assumed:

- The game's characters roam at random for ever. Here each repeats after a few seconds to two minutes: the rule takes the moment that is most like the start and spreads the rest of the way over the last four seconds at most. The random numbers are in the game's ranges, but the same every time.
- Frogs, puffoids and other characters stand in the game until the camera sees them. Here they always move.
- Steps and drops are checked against the level's collision every four ticks. A goal behind a wall is not taken; in the game the character walks into the wall and turns there. Characters do not make way for each other.
- Hoven's helicopters go back to the start of their path with a jump, as in the game, where they are gone in between.
- Frogs and toads that wait on a path, the commandos that a transport brings, and characters that move once when the level starts (333, 427, 459) stay as placed. So do those that show only once Ratchet enters their area.
- Robosquawkers and anklebiters agree the least with the recordings: on average the first fly 0.5 units a second too fast, the second walk 0.5 too slow. Blarg ships fly the right course at the right speed, but start up to 115 units further along it.
- That the plasmabot (28) and the mine layer (578) wait at the start of their path is read from the running levels, not from their code.

### What placed mobys play

`moby_motion.py` picks one sequence a class and `nwo/levels/level_motion.py` plays it on the video card. **Animate** holds it. No file names an idle. The games start every moby on its class's sequence 0 at the first key, all in step, and repeat it at 60 ticks a second until the class's update function changes it. That start is read in Ratchet & Clank's decompiled code and Deadlocked's, and taken to hold for the two games between them. A picked moby's `class` line names the sequence and whose choice it is:

| Note | Meaning |
| --- | --- |
| class without code | The level program's class table gives the class no update function, so sequence 0 simply repeats. Read from the disc, all four games |
| its code's start | Ratchet & Clank only: Lombyte's C of the class never changes the animation (`KEEPS`), or its first state sets this sequence (`STARTS`) |
| assumed | Sequence 0, because nothing readable says otherwise. This is most classes, and all with code in the later three games |
| as the running level has it; held, as the running level has it | Going Commando only: the sequence its running level plays, or stands in ([below](#going-commandos-placed-objects)) |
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

**Fog that changes by place** (`fog_zones.py`): Novalis, Rilgar, Nebula G34, Gaspar, Orxon and Quartu have gateways, boxes with a fog for each end. Inside one the fog runs from one to the other along the box, and beyond it stays as it was last, as in the game. After a jump of the camera the nearest gateway in sight within 70 units says which side holds, or else the level's own fog does; that part is this browser's.

**Glowing parts** (lamps, eyes): a class's header names the first packet that glows (byte 0x0A) and its colour (0x40). From there on the body has that colour whatever the light. In Going Commando each packet instead counts its last vertices as the glowing ones (the last number of its vertex table's header, OpenRAC's `moby_glow_tail`), with the colour in the same place. Up Your Arsenal's and Deadlocked's are lit like the rest. Colours that a class's code changes while the level runs, such as a pulse, stay as the file has them.

### What a running level makes

Water, most effects, particles, point lights and many objects are in no file: the level's own program makes them each tick. For Ratchet & Clank (USA) the browser runs that program, read from the disc, in a small emulator:

- `ee.py` translates the Emotion Engine's and VU0's instructions to Python, a block at a time. The console's devices are left out.
- `runtime.py` loads the level as the game does, runs its ticks and reads what they leave in memory: the draw callbacks' quads and strips, the particle pool, the eight point lights and the mobys past the placed ones. Each level is a separate build, so functions are found by a hash of their instructions (`SIGNATURES`).
- `live.py` records about 3.5 seconds (30 frames a second) in a separate process and closes them to a loop. This takes one to two and a half minutes the first time a level is opened, while the level itself is already usable. The loop is then kept in `.cache/ps2_rac1/level_effects/`.
- `effects.py`, `particles.py`, `lights.py`, `glows.py`, `nearby.py`, `spawned.py` and `attacks.py` hold what is written out by hand instead of recorded (below).
- `nwo/levels/live_effects.py` draws both with the console's blending, under **Game vertex light** only. **Animate** holds them.

**Drawing order.** The game's frame draws terrain, ties, shrubs, mobys and particles, and runs four lists of draw callbacks: after the ties, after the shrubs, after the mobys and after the particles (Lombyte's `rendering/debug/draw_debug_profiler.c`). The seas of Aridia, Rilgar and Umbris, Gaspar's lava and Hoven's falls are in the first list, so `vertex_lit.draw_level` draws them before the shrubs and objects, whose see-through texels write no depth (`effects.FIRST`). Everything else made here is drawn after the objects, as is all of the recording, although some of it belongs to the other lists.

The console's alpha test counts an object's own alpha, so a fading object writes depth until it is under three quarters and shows its far side only then.

**Written out by hand.** Pools, seas, lava, running water, falls, two oceans and rain are computed while the level is shown, so they have no loop and follow the viewer's camera. Particles and point lights are made the same way ([below](#particles-and-point-lights)). They need no running level: `liquids.py` reads what differs a level (tiles, textures, strengths, the height map) from the disc, and they are there as soon as the level's geometry is. The tables lie in the level programs' data at places known from Lombyte's decompilation, so each program is first checked against that build. For another build, `runtime.Program.own_effects` takes the settings from the running program. The recording leaves them out.

- **Pool water** (Novalis, Rilgar, Umbris, Pokitaru, Hoven and Oltanis Orbit): tiles of 16 x 16 cells whose heights follow a wave equation, stirred by random drops, with a scrolling surface and a reflection picture placed by the view. The game shows a tile only near the camera; here all are shown. The pools of Umbris stand at the height they go to when the level starts, and those of Oltanis Orbit rise and sink. Umbris' water is shown although its objects are switched off when the level starts. Rilgar's flood is not: it is absent until the flood begins.
- **Running water** (Novalis: the river and streams of classes 676, 678, 761 and 1225): strips with two textures that move and sway, some with a swell.
- **Falls** (Batalia, Pokitaru and Hoven): strips that up to three moving textures pass over. Two of the passes fade with the camera's distance, as in the game. In Pokitaru and Hoven the game leaves some falls out unless the camera is high enough or inside a volume; here they always show.
- **Fog on water:** falls, frozen lakes and oceans get the level's fog, because the packet that the game draws them with has it on (`fogged` in `effects.py`). It is what makes Pokitaru's far falls blue.
- **Seas and lava** (Aridia, Kerwan's haze, Rilgar, Umbris, Batalia, Gaspar and Oltanis): grids of blocks with stored vertex colours. Their texture turns into the next of a row of up to 64, and they fade to a colour of their own with depth. Gaspar also has lava falls, and ten pieces of lava in a hole of its grid. The game gives those one colour and a smaller texture, which shows as a straight edge; here they go on with the grid's (`liquids._continued`). The program mixes the two textures itself and takes their palettes in stored order; the viewer draws one over the other with alphas that come to the same. The game leaves out blocks past 400 units and, in Aridia, parts of the swamp by where the camera is; here all are shown. Rilgar's and Umbris' seas vanish from inside the same boxes as in the game.
- **Frozen lakes** (Hoven and Oltanis): strips with their own picture and, half through, one that mirrors the surroundings, placed by the view (`effects.Ice`). Hoven's program draws them only while Ratchet is near; here they always show.
- **Hoven's reservoirs** (class 384): they stand full, as they do until a switch empties them. Each starts at a random point of its glow, as in the game.
- **The oceans of Pokitaru and Kalebo III** (class 1111): a flat colour that reaches 600 units ahead of the camera and waves within 100 units around it, both of which follow the camera. From far above, its edge is visible. Kalebo III's sea sinks from 100 to 76 for the hoverboard race; a camera under 100, where the track is, sees it so.
- **Puffs** (class 1425 of Quartu): six places give a small bubble about every other tick. The height set for them lies below the places, so they go within a fifth of a second, as in the running level.
- **Rain** (Batalia and Oltanis): drops and splashes around the camera, over the level's own height map and collision grid. Drops go through objects, which the game lets some splash on. The game's particle list, which is full in Batalia, does not limit them. Hoven's snow is one of the [particles](#particles-and-point-lights).

The fade of the seas is computed like the terrain's fog, linear with camera depth. That it is the same for them is inferred: the emulator leaves out the program that applies it.

Seas, running water, falls, reservoirs and oceans were compared with what the game's own drawing functions make in the emulator from the same tick and camera: vertices, texture places, colours and blending are equal, but for single steps of a colour byte. So are the seas' mixed textures.

Pools and rain were checked against the game's code in the emulator. The settings read from the disc equal the running program's for every tile it runs. It does not run nine tiles (four in Umbris, five in Oltanis Orbit), which are shown by the same rules. From the same heights and drops, the waves of all six levels stay within 0.0000001 unit over 400 ticks. The drawn corners lie within 0.0005 unit, and brightness within 1 of 255. Rain hits the same ground as the game's.

**What objects draw** (`glows.py`, with `Reader` for the tables). Vertices, texture places, colours and blending were compared with what the game's draw callbacks make from the same tick and camera; they are equal apart from the state of clocks and random numbers. The recording leaves the same functions out (`glows.drawn`).

- **Reflections and glass**: mirrors, panes, the glass of the gadgebots' containers, and the cockpit of Ratchet's ship in every level where it stands (`nearby.glass`).
- **Barriers and beams**: the beam gates of Nebula G34, the fence of Drek's ship, the fleet's lasers, which stop at the first wall and have lights running along them, the beams of Oltanis that strike in bursts, and the backdrop behind the fleet.
- **Moving light**: vents, conveyor belts, light bands between posts, energy ripples.
- **Lamps and fires**: breakable lamps, the swinging search lights of Blackwater City and Qwark's headquarters (823), whose beams and shades follow one movement (`walkers.Nods`), flames and their beds, Batalia's screens of fire, lightning.
- **Rilgar's ships** (79): the three glows of each, which go from red to green and back, and the three bands behind it, where a function tells where the ships are. The places follow the running level.
- **Vendors and nanotech**: a vendor's four lights with the ring that opens above it, the balls in the nanotech crates with the eight lights that circle each and their trails (`particles.Orbits`), and the light over the locks that Gadgetbots open (1302, in Nebula G34 and Orxon). The last shows wherever the camera is within 32 units and closes beyond 36. The number of bots that a lock wants hangs in its light while Clank is played, so in Orxon, which starts with him, and not in Nebula G34 (`particles.Numbers`).
- **What a level shows only near the camera** (`nearby.py`). The game makes these when the camera or Ratchet is near, or only while it draws the object. A level run from its start does neither, so its recording has none of them:
  - the pulsing glow of the red lamps (1060) in Veldin, Aridia, Rilgar and the Veldin finale;
  - the lights that flash once a second on the ships of Aridia and Gaspar (1212 and 1213), where a function tells where the ships are;
  - the beams of the gates in Rilgar's maze (838), the shaking beams across three doors in Hoven (1345), and the violet strands between the posts of Hoven that slide to and fro (1259);
  - the lightning across two passages of Nebula G34 (1123); the two barriers that wait for another one are left out;
  - the turning rings in the grind rail barriers of Kalebo III (1443) and the Veldin finale (1890);
  - the arc over the electric water (655) of Quartu and Veldin Orbit, from within the object's box; its light and the sparks at its ends are at the same place;
  - the glass of the three ships in Umbris (529);
  - the glow at the ends of a sentry-bot's antennas (44). Its colour, like that of a mine (643), is the middle of the pulse that the code gives it;
  - the fans of light under water in Veldin Orbit (669) with the sparks along their edges.
  - the lights of robots as they move (`nearby.Halos`): the ball at an Electroid's foot (1440) and at a Plasmabot's (28), with its sparks (`particles.Sparkling`), a Plasmabot's lamps, eyes and light on the ground, and the lamps of Robomutts (1382) in the colour they have while nothing alarms them. The larger sparks that the code makes for the first two are left out: a picture from the game has none at the ball. Test dummies, dark Gadge-Bots and the Drek-Mech have lights as well, but are hidden at the start.
  - The search lights of Oltanis' interceptors (class 8, `l14/mobys/blarg_heavy_interceptor.c`): a cone from the lamp to the point the ship follows, a glow at the lamp and one on the ground. The lamp itself turns there too (`walkers.Aims`): the game yaws the joint of the class's point 0 and pitches that of point 1, and the light starts at point 1. The game leaves the ship's small sway out of those angles, so its light misses the point by that sway; here it meets it.

**What a level creates** (`spawned.py`). `Group.at` gives the places of the objects of one class at any time; `live_effects.Effects.refresh` asks for them each frame, all at one time. The recording's objects of those classes are not shown.

- **Ratchet's ship** (531 to 533): on its landing place, which the level's settings give and the level's own program uses too. The ships are files of their own on the disc (`level.own_ships`). Which one he has is part of a saved game, so the split is this browser's: the green ship up to Umbris, the red one from Batalia, the purple one from Oltanis.
- **Still**: the other parts of round doors, split doors, gates as they stand at the start, the drawbridge of Nebula G34, unfolded, teleporter leaves, locks, the gadgebots' pads, turret stands.
- **Rings behind ships** of Kerwan (class 235, thrown by the traffic of classes 75 and 119): they follow the ships of `ambient.py`. The colour changes in four steps, the game's every tick.
- **Balls on wires** of Orxon (class 1090): what the sparks of class 947 leave behind. `spawned.Wire` tells from the time alone where a spark and its balls are, so the light of `lights.py`, the balls and the glows around them in `particles.py` go together.
- **At Aridia's pod**: its two rails (1057, 1058), out above and below it. How far they are turned is measured.
- **Turning**: energy spheres.
- **Gunners and wheels**: the gunner (36) in each of Gemlik's turrets (29), and the wheels (872, 873) of Rilgar's tanks (625), which go with them.
- **Batalia's warships** (placed 444, 463 and two of 462): they fly closed paths from the start, with their turrets, engines and other parts. The hulls are drawn here instead of with the other placed objects (`spawned.replaced`). The rockets they fire at random are left out. The cannon (440) stands with its two guns and their mount.
- **Poison vessels** of Quartu (1257, dropped by the placed 1394): one falls on each of two belts every 3.5 seconds, rides to the gap before the next belt, stands there and bursts when the next one reaches it: glowing balls (112), a flash of light, fire and embers, and a piece of debris (122) that flies past a camera within 14 units.
- **Path movers** of Kerwan (class 898, launched by the placed 899): rows along paths.
- **Butterflies** of Eudora (class 85, launched by 86): each swarm follows an invisible middle along a path; they keep apart and stay above the ground. The game also turns them away from walls, which is left out.
- **Asteroids** of Gaspar (classes 263 to 266, launched by the placed one with a path): 50 drift along a path that moves with the camera, and one falls about every 0.7 seconds. A falling one ends on what stands in its way, on the ground or in the lava, by the level's collision. An impact gives ten fragments that fade in a second; they take the size the rock was drawn in, which is smaller past 100 units (here by where the camera is now, not at the impact). The lava slows a rock and throws up spray (class 417, which plays its sequence once; its streaks are purple-grey in the level's own texture). Each of 23 rows of falling rocks has 32 flights and then starts over. `particles.py` makes the fire of an impact.
- **Oil tankers** of Pokitaru (parts 1265 behind the placed fronts 1264): four fly along their paths from the start. The placed fronts are drawn here instead of with the other placed objects (`spawned.replaced`). What drips from them falls and dissolves in the sea; the game lets only parts in view drip, here the 64 drips go to the parts nearest the camera. `particles.py` makes the splashes.
- **Drips** in Novalis' first pools (787, made by 751): while the camera is in the first or last of the pools' boxes, a drop falls from one of five places every 5 to 20 seconds. It stirs the pool, throws up spray, leaves a ring (775) and sinks. Places and sizes follow the running level, a tick apart at most.
- **Bombs** of Novalis' jet (686, from the 688 that flies when the level starts; `attacks.py`): at four points of its path the jet drops one, by turns from its two guns, on the box its settings name for that point. The first left at the same tick, place and speed as in the running level, but for the jet's nose: it points down here and is level there, because the game's camera does not see the jet, so the bomb starts a unit lower. A burst shakes dust and stones (700; 696 to 698) from the cave's ceilings for one to three seconds, where the camera is in the ceiling's box; in the game Ratchet must be there too. The second jet waits for Ratchet and drops nothing here.
- **Rockets** of Batalia's warships (435; `attacks.py`): each of the four flying ships fires one every five to ten seconds. It bends down and to a random side, goes through everything, as in the game, and bursts where it leaves the level at a height of 5, which is mostly under the ground or the sea. In the game one also bursts within 16 units of Ratchet. The placed rocket that Ratchet's start sets off flies once, just after the level starts, and blows up a shuttle (424) in 30 pieces (782 and 783). The viewer leaves the shuttle standing, where the game removes it. The other placed rocket waits for Ratchet at the start of its path.

Still parts are where the running level has them, to 0.001 unit, except the forcefield proxies of Oltanis Orbit (0.11) and the locks of Drek's ship (0.28), whose ground is found a little differently. The parts of the tankers and of Batalia's ships are within a tick's movement of the game's, and the vessels within 0.03 unit. Random starts, sizes and drifts follow the game's ranges, not its numbers.

What belongs to a character or a crate carries that class in `owners` and goes with the zone `characters` or `crates`: the loader gives each effect the kinds of all classes (`belongs`), and `live_effects.left_out` tells which classes do not show, for `Glows.hidden`, `Particles.hidden` and a `Group`. What enemies, other characters, crates and pickups create or hold, and everything a fight makes, stays with the recording.

Inferred: an object that takes Ratchet's light and colour in the game takes its maker's here, and the camera stands for Ratchet where something reacts to his distance. Distance fades and mission states are not followed.

#### Particles and point lights

`particles.py` gives particles off without a loop, from the objects in the gameplay file and the numbers in the level's program:

- **Smoke and fire:** Veldin's fires (class 760, the smoke only), the embers and smoke of Batalia's screens of fire (671, whose sheets `glows.py` draws), Orxon's flames that blow by turns (702), the fire of the asteroids that strike something on Gaspar (263 to 266) and of Quartu's bursting vessels (1257), Aridia's vents (1479), the smoke columns of Batalia and Orxon (648) and Nebula G34's gas (911).
- **Sparks:** Nebula G34's broken cables (1512), and Oltanis' beams (1224) and the lightning (684) where it meets the ground, of the same arc as `glows.Lightning`. `glows.Strikes` tells when and where a beam strikes, from its number and the time alone, so the beam and its sparks are of the same strike.
- **Ships' trails:** the smoke of Novalis' jets (660 with 27), the sparks of the ships over Batalia (438), Aridia, Gaspar (1212 and 1213) and Orxon (1973), the smoke of Kerwan's traffic (115 to 118, 120 and 132), and the haze behind the traffic of Kalebo III (1667, 1669 and 1671; 1668 and 1670 leave none). `made` takes a function for each class that tells where its ships are at a tick. `ambient.where` gives it. Without it they trail nothing, and the recording leaves them out as well.
- **Water and weather:** the foam below Batalia's falls (1641), what drips from Pokitaru's tankers (1524: its sparks, splashes, rings and bubbles), Orxon's bubbles (1544) and drops (1240), and Hoven's snow (1400).
- **Rain curtains:** a ring of long drops around one place in Batalia and one in Oltanis (1629), while the camera is within 18 or 35 units. `effects.Rain` makes them with the rest of the rain.
- **Foam** at the foot of the fall beside Novalis' bridge (751), from within the box of that pool; it was missing from the recording, which is made at the level's start.
- **Glows made of particles:** the jets of the hoverboards that wait in Rilgar and Kalebo III (439), the tops of Oltanis Orbit's forcefield towers (170), the rays around gold bolts (1134, with sparks), infobots that stand (750), energy balls (1038) and the gadgets and items that lie in the levels (470, 18, 1005, 1016, 1120, 1290, 1354, 1388 and 1428); Orxon's scanners (1301), the glows around the balls on its wires (947), the targets of class 803 and the veils of class 78.

The glows of things to pick up go with the zone of their objects, `crates`.

The game makes them near the camera and Ratchet only. Here an object starts when the camera is within the distance at which its particles have faded out, plus 16 units, whichever way the camera looks. After a jump of the camera, 150 ticks run at once so that the air is not empty. From 6,000 living particles on, the objects furthest away stop, and 8,000 is the most; the game's pool holds 2,048. The levels stay below 2,000.

`lights.py` makes the point lights: the flickering ones of Novalis and Nebula G34 (class 1504), the two sparks that run along wires in Orxon (947, which show as balls they leave behind), the flashes over the electric water (655) of Quartu and Veldin Orbit, and the flashes of the bursts in Quartu (1257) and Batalia (435). The game has eight lights and gives them to who asks first. Here each object holds its light by the camera's place, and the eight whose reach is nearest to the camera are drawn.

What is not the game's, or is missing:

- The flashes over electric water never pause: the length of the pause is nought in the program, and the first wait of 200 ticks is left out. They show from inside the object's volume, as in the game, but for the camera instead of Ratchet.
- Of `nearby.py` the distances at which the game stops are left out, and the camera stands for Ratchet. The rain curtains, the arc and the fans keep their limits. The game shows the fans only while Ratchet swims; here they show while the camera is in the water's boxes. The beams of Hoven's doors go out in the game once a linked object reaches one of its states, which is not followed.
- Orxon's flames stop at the walls of the collision grid, as in the game, but go through placed objects, which the game's stop at.
- The rays stay at the place in the gameplay file. The game lifts and rocks some of these objects.
- The drops of Pokitaru's splashes meet the sea at one height, and all of those that look for it end there. In the game about a quarter went through, and the height moves by 0.2 unit.
- What only a fight, Ratchet or a switch starts is left out.
- Novalis' jet drops its bombs at the times of its full speed. The game slows it, down to half, with its distance from the camera, so later bombs come later there; it also holds a bomb back while the camera does not see the target.

The update rules were compared with the game's own functions in the emulator, from equal records: every kind but the one of the targets and one that no emitter uses ends at the same tick, with places and sizes equal up to rounding and colours within one step. The targets' places stay within 0.0005 unit. Random numbers differ, so for the emitters the rates and ranges were compared, and they agree where the game's pool is not full. Nebula G34's light has the game's colours, place and radius.

How it differs from play:

- Ratchet stands at the level's start and nobody touches the controller. Every object is awake at once, however far away, up to what the game's update list holds; so enemies fight, and emitters run, that would wait for Ratchet.
- Recorded effects that depend on the camera or appear only near Ratchet are drawn for the start. What the code draws in screen space is left out, and so are Ratchet's wrench, Clank and his packs.
- Created objects are shown in the first frame of their first clip, with the light of the moment they appear, also those that turn; the lava's spray has that of its first pose. Only the butterflies and the lava's spray play theirs.
- Point lights are added per vertex to terrain, and as one light an object to ties, shrubs and mobys, merged from those that reach the middle of its class's sphere, as the game does. The point lights stored in the level files are not drawn: the game only tints Ratchet with them.
- Recorded steady surfaces run on over the loop's seam; particles and objects jump there.

### Going Commando's open seas

Nine levels (1, 6, 8, 9, 11, 13, 16, 18 and 20) have a sea, swamp or lava without an end: a flat sheet that reaches ahead of the camera and two layers of waves around it, drawn by an object of class 2366, 2583 or 4789. `liquids.open_seas` reads the object's settings from the gameplay file and `effects.OpenSea` draws it, without a running level, so it is there on any disc whose files are whole. The rules were read from the USA v2.00 programs. Class 2583 (Oozla) sets its colours in code, over those on the disc; the waves' speed and drift are constants of the code, the same in all nine programs.

Level 11 has a second sea and level 8 its only one in a part of the level that the game loads later. The viewer shows all parts at once, so a sea shows while the camera's height is nearest to the terrain of its own part. That rule is this browser's.

Eight levels were compared with the game's own drawing in the emulator, from two camera places each: vertices agree to 0.0001 unit, and texture places, colours, blending, pictures and the drift over time are equal. Level 8's sea and level 11's second one follow the same code and were not compared. Differences:

- The camera stands for Ratchet in the boxes where the game leaves a sea out or lowers it, and for the height under which level 13 has none. Whether a sea shows there was not compared.
- Level 16's sheet gets shorter in the game as the camera tilts; here it does not.
- The game draws it with next to no fog, and here it has none.

### Going Commando's liquids between corners

Levels 14 and 19 have lava that class 4959 draws: 8 x 8 points between four corner objects (class 4400) of its group. `liquids.vats` reads the settings and `effects.Vats` draws it, under `effects` in the zone list. The points wave but at the edges, the texture sways, the colour changes from point to point, and some rise and sink. `emitters.Bubbles` makes what rises from them, under `particles`. In level 14 the points and waves equal those of the running game, for the ones that move at the level's start. Differences:

- The game draws each one only while the player is in an area of its own; here all show.
- The game starts to raise one when it wakes; here all start with the level's time.
- No fog is drawn on it. Whether the game does was not checked.

### Going Commando's weather

`weather.py` computes the rain of levels 1 (Oozla) and 15 and the snow of levels 7 and 19 around the viewer's camera, without a running level. The rules were read from the USA v2.00 programs; the height map, collision, boxes and pictures come from the disc. It is in the zone list under `particles`.

- **Rain** (class 1400) follows the rules of Ratchet & Clank's (`effects.Rain`). New are the height map's layout, larger splashes, and the rings a drop makes where the collision says water. On Oozla the rings lie on the swamp as it rises and sinks. Drops go through objects.
- **Level 19's snow** is the same class with slower flakes, which melt where they land.
- **Level 7's snow** (class 4844) starts in a disc over the camera, sways across the picture and goes along with a camera that moves. None starts inside the four boxes of an area of the gameplay file.

The height map belongs to the first part of a level that is loaded in parts, so class 1400 stops while the camera's height is nearest to the terrain of another part. That rule is this browser's, as for the seas.

All four were compared with the running game in the emulator, for the same camera: pictures, sizes, colours, blending and the space they fill are the same, and the numbers of drops, splashes, rings and flakes agree but for what is random. Level 19 ran for 68 ticks only, level 7's flakes were compared once as many fall as will, and a moving camera was not compared. The game makes fewer drops while its frames take long, which is left out.

### Going Commando's placed objects

`later.py` does for Going Commando what `hidden.py`, `ambient.py` and `walkers.py` do for Ratchet & Clank, with two modules beside it:

- **`data/rac2.starts`**, measured: every placed object of the 27 levels ran its code in the emulator, wherever it stands. For each level the file lists the rows of its own table of objects that the game hides, that stand elsewhere, that have another size or colour, that go about by themselves, and the sequence each class plays or holds. It belongs to the USA disc (v2.00). A level whose table differs, as on another build, gets none of it and shows every object as placed; only the movements below still apply.
- **`RULES`**, movements: ships, swimmers and birds that follow a path, the convoys and trains of levels 17 and 18, wheels, lifts, belts, taxis that bob, and what turns on the spot. Paths, speeds, heights and times come from the level's data where the objects have them there. The swings and turns are fitted to the running objects, to about a thousandth of a unit.
- **`roamers.py`**, enemies and animals: about 30 classes that go about while Ratchet is away. They wander near their place, go to a spot near it and wait, go to and fro on a path or round it, swim, or flutter. The rules, speeds, turns, waits and sequences are read from the level programs, which share one mover for nearly all of them. Each object's walk is computed 60 times a second from a fixed seed on the level's own ground, and repeats [as in Ratchet & Clank](#enemies-and-characters). Which objects go by themselves is measured; the rest of these classes wait for something. Measured too, because the code that gives them was not found: the five stops of class 2492 (level 2), the acceleration of 3007 (level 12), which of the 2466 (level 1) have the other walk, how far away the 4095 (level 8) choose their goals, how seldom the guards on a path (3343, 3889 and some 3776 and 3809) stop, and the water level around 4070 (level 6).
- **The fighters of level 25** (2391, 2428) fly to one random place in the level's ball of space after another and lean into their turns. Those that go for Ratchet leave that in the game; here none does.
- **The debris of level 17** (2223, 2225) turns, bobs, and rises 10 to 40 units and sinks again after waits of 5 to 10 seconds. It keeps its own time and does not heed the convoys.

`trails.py` draws what the ships trail: eight of the ten classes of background ships have a band of light behind each engine, seven have halos on them (3372 has neither), and the fighters of level 25 have an exhaust. The bands are in the zone `effects`, the halos and the exhaust in `particles`; they hide with the ships' own zone. Each shows from as far as the ship's settings say.

What the game hides is in the zone `hidden_at_start`, with the [same rule](#hidden-at-the-start) as in Ratchet & Clank: out of reach is not hidden. Groups that show only while Ratchet is in some box, and parts of a level that load later, are in their usual zones.

What differs from the game, or is left out:

- No enemy notices Ratchet. What only moves because he is near stands: 4005 (level 12), four of the 4357 (level 11) that fly off, and the six 2921 (level 18) without a path, which chase something. The 4357 that walks (row 684) and the 2842 of level 1 (row 507) that hops onto its companion stand because their code is not read.
- Roamers do not push each other aside. The fluttering 2633 (level 1) and 4095 (level 8) keep their height, where the game's rise and sink by a unit or two, and never rest. A place behind a wall is not chosen, where the game's walk into the wall and turn.
- Class 3822 (level 25) is an unseen thing that follows Ratchet's own ship, and stands.
- Swingshot Nodes (803) turn to the game's camera and stand as placed here. Crates get a random quarter turn, as in the game, but not the same one.
- Random starts and speeds are within the measured range, but the same every time a level is opened. Two ships of a group keep an even distance.
- A ship's lights do not blink. The dust of the 2466 that lie under the ground and the light of each 2633 (level 1) are not shown.

### Going Commando's lamps

The game makes a lamp's halo as a particle that lasts one tick. `lamps.py` draws those of two classes the same way, without a running level; they are under `particles` too. Class 3325 (levels 4, 6, 7, 12 and 13) pulses between red and yellow and shows from the front only, brightest straight on. Class 4337 (level 16) has a large red halo. Their number, places, sizes and brightness equal those of the running game in the levels' starts. Class 3358 (levels 0 and 14) turns 3 degrees a tick. The game makes two halos for each, but takes their brightness from a direction it never sets, which comes out as nought in the running levels, so nothing is drawn. The Megacorp Sweeper Bot (class 4083, level 3) carries a light that pulses between two greens.

### What Going Commando's objects give off

`emitters.py` makes these particles with the engine of `particles.py`; they hide with the zones their objects are in. Counts, sizes, colours and places were compared with the running game for each class.

- 4551 (level 19): four turning rays above each crystal and sparks. The crystals stand on the ground and square to it.
- 1134, the Platinum Bolt (17 levels): rays and sparks; the bolt turns and bobs, from a random start.
- 803, the Swingshot Node (10 levels): lights that go through it. The game turns the node to its camera; here it stays as placed. Nodes that wait for something give nothing.
- 3260, the Megacorp Hover Tank (levels 9 and 20): five jets. The game thins them while the tank is out of view.
- 4092 (level 3): an orange glow below a hovering robot. 2198 (7 levels): bursts of sparks.
- 3343, the Megacorp Trooper (levels 9 and 20): the level places its legs only, and the torso (3342) that their code makes stands on them here, in the same zone. It has two jets, which burn while it goes somewhere or fights. Here they burn on those of level 9 that have a way to go from the start. The torso goes with the legs, but keeps its first sequence where the game's plays the same one as the legs.

### Up Your Arsenal's placed objects

Up Your Arsenal's single-player levels (1 to 36) go by the same rules as [Going Commando's](#going-commandos-placed-objects), with data of their own, measured on `SCUS_973.53` with every placed object's code run:

- **`data/rac3.starts`** is its counterpart of `rac2.starts`. It also lists what the code of a level makes and leaves where it is (`makes`): cage doors, refractor parts, spinning blades, pieces of the Vid-Comics.
- **`arsenal.py`** has the movements: ships on their paths, birds, the cars of level 23, platforms, pistons and lifts, Titanium Bolts and trophies, and what bobs or turns on the spot. Paths, heights and times are the level's own; swings and turns are fitted to the running objects.
- **`patrols.py`** has the enemies and animals that go about while Ratchet is away, 12 classes: Tyhrranoids, Scoutbots, Soldier Bots, Amoeboids, fireflies and others. Their speeds, turns, rests and reach are read from the code. Those on a path go to and fro on the one their settings name, with a lap within a few percent of the running game's; the others stray at random about their place, and some keep to an area their settings name. The goals are drawn anew, so these walks follow the game's rules but not its steps. Given the goals that the running game drew, a tick of the mover ends within 0.0001 units of the game's wherever nothing is bumped into.
- **`attached.py`** adds what an object's code puts on a point of its model, with its place and turn: the upper halves of Soldier Bots, Galactic Rangers and Megabots, and what the three-eyed and four-eyed Tyhrranoids hold. It hides with the zone of what it is on. The upper half keeps one sequence, where the game's changes with the legs.

What differs from the game, or is left out: no enemy notices Ratchet; the Ninjabots of level 6, which vanish and run again and again, stand; Scoutbots on lifts the level's collision leaves out stay on their spot; the multiplayer levels show everything as placed. The game lets its walkers run into walls and each other and slide along; here a place behind a wall is not chosen, and one that cannot go on turns home. Which objects go by themselves is measured.

### Up Your Arsenal's liquids

`pools.py` computes the game's three liquids from the settings of the objects that draw them, in the **effects** zone:

- **Pools** (class 6576, 16 levels): a strip between the points of a path, such as the sewers' slime, lava and streams. Some bob, turn their texture or fade at their ends. In level 35 the code makes the path: slime that rises after Ratchet. It is shown as the running level has it while he stands at the start: it rises 0.8 units a second, reaches him after nine seconds, and the level starts again. Its shape and pace were measured.
- **The sea without an end** (class 2366, levels 7, 10, 24, 28 and 48): a flat colour ahead of the camera and waves around it that fade with the camera's height. Level 5 places one, which its code does not draw.

- **The rolling sea** (class 2871, 12 levels: 2, 4, 5, 9, 12, 14, 17 to 20, 22 and 29): a program of the console's vector unit moves a grid of points that fills the view by eight waves. The short ones die down over the first 50 units and the long ones over the next 100. A picture of the sky is placed by the reflection of the view, and a flat texture, lit by the slope of the waves, is laid over it. The sea has a fog of its own.

The first two lay two pairs of texture layers over the flat colour: the first of a pair masks the second. The places, colours and texture places were compared with the draw calls of eight levels running in the emulator, and are equal to 0.0001 but for how far the clock had run. Where the sea's textures start is random, as in the game.

The rolling sea was compared with the vector program itself, run on what the game's code gives it in all 12 levels: heights, normals, light and texture places are equal to 0.0001. Here a row has up to 129 points where the game has 33, because the viewer shows a wider picture. Blending, fog and the order of the two layers were read from the code.

### What Up Your Arsenal's objects give off

`arsenal_effects.py` makes these while the level is shown, in the **particles** and **point_lights** zones, and `trails.py` the ships' trails in **effects**. What belongs to an object hides with the object's zone.

| What | Classes |
| --- | --- |
| Sparks and rays around what is to be picked up | 1134 (Titanium Bolt), 7507 (the plumber's trophy), 8057 (Charge Boots) |
| Jets | 7132 (Scoutbots), 6969 (green four-eyed Tyhrranoids), 6598 (Hover Bots) |
| A band of light and two halos behind each engine | 6776, 7303, 7572, 7238; 7245 has bands only |
| Flames, and drains that pull streaks in | 5705, 5589 and 7292, in the Vid-Comics |
| Lights that rise from a jump pad; flashes around a satellite; specks in a force field; signal lights | 2489; 7080; 6775 and 7415, where they are on; 7583 in level 19 |
| Snow | 1400, level 19, by Going Commando's rule |
| Point lights | 5700 and the leaping 5705, in levels 31 and 36 |

The rules are read from the functions that make and move the particles, and were compared with particles followed through their lives in the running levels: the number alive, sizes, colours and places have the same spread, and each uses the game's picture. Widths, lengths and colours of the ships' trails were read from the code of level 1, their places from the running ships. The point lights and the leaps they follow are read from the code too: a skull's place equals the game's to 0.0001. The game has eight lights in all and gives them to skulls in the picture; here each skull has its own. Random numbers are drawn anew, so single sparks differ.

Left out: what bursts only now and then (the Mecha-Tyhrranoids, the splashes of level 10's class 5988, the blobs of class 5587, the ship platform of level 6) and the sparks between the two ends of 7583. The lights at the ends of 7588 are over in the tick that makes them and never show in the game either. Two force fields of level 9 are switched off as the level starts, which is measured. The survey looked at one object of each class for a third of a second, so a class that seldom gives something off can be missing.

### Scenery that turns

In Going Commando and Up Your Arsenal an unseen object (class 3174) turns, bobs or rocks whole groups of ties, shrubs and mobys: fans, cogs, rings, the asteroids of Obani. `movers.py` reads its settings and the groups from the level. The places equal those of the running game to 0.0003 units. A mover names the part of the level it belongs to and runs in the game while Ratchet is in that part; here all run. 21 ties of Up Your Arsenal's level 5 ride on a floating object (class 5653); they equal the game's to 0.001.

## Limits

- In the Model tab, **Viewer rig** and **Shared HDRI** are labelled previews: the texture under the viewer's light. [Game vertex light](#the-model-tabs-light) is the game's. Exports carry the texture only.
- Texels under half alpha are cut out where at least a tenth of a texture is solid. A mostly see-through texture is drawn solid.
- Some classes have no texture on the disc because the game binds one while it runs (Going Commando's ship). They are drawn untextured, with a note.
- Up Your Arsenal's Clank takes the first of his two skins. For the class scenes load this is inferred.
- The preview lightings and the exports leave out a metal layer. By itself it is a look of its own.
- The Model tab and the exports leave out a tie's second texture pass; the model's notes say so. The [level viewer](#the-ties-second-texture-pass) draws it under **Game vertex light**.
- A flat card seen edge-on gives an empty thumbnail.

## Checking a disc

```bash
python -m nwo.games.ps2.inspect --game <disc image> --output-root <folder> --summary --verify
```

This decodes every model and texture and poses every clip. `tests/test_ps2_game.py`, `tests/test_ps2_anim.py`, `tests/test_ps2_levels.py`, `tests/test_ps2_sky.py`, `tests/test_ps2_live.py`, `tests/test_ps2_effects.py`, `tests/test_ps2_later.py`, `tests/test_ps2_arsenal.py`, `tests/test_ps2_pools.py`, `tests/test_ps2_glows.py` and `tests/test_ps2_particles.py` read one level of each disc named by `RAC1_ISO`, `RAC2_ISO`, `RAC3_ISO` and `RAC4_ISO`.

## Credits

- [Wrench](https://github.com/chaoticgd/wrench) by chaoticgd and contributors, GPL-3.0-or-later: the disc, level, class, texture and compression formats this reader is written from, and most of the names.
- [OpenRAC](https://github.com/OpenRAC/OpenRAC), MIT (its `port/`, which the seas' grids follow, GPL-3.0-or-later), Copyright (c) 2026 Krystof "Lynder063" Malinda: notes on normals, metal packets and how they are lit, bangles, gadget banks, ships, scene classes and animation frames, the terrain, light, fog and sky of levels, and the wind. They credit ReRAC (ISC).
- [ratchet3-pc-remaster](https://github.com/sneid1/ratchet3-pc-remaster), GPL-3.0: the packed animation frames and where a tie keeps its second texture pass, as its `port/uyafmt` describes them, what the ties' VU0 program computes, and the turning of the sky shells.
- [Replanetizer](https://github.com/RatchetModding/Replanetizer) by the RatchetModding contributors, GPL-3.0: further class names.
- [Lombyte](https://github.com/lombyte-project/Lombyte), GPL-3.0: the decompiled rules of Ratchet & Clank's water, falls and rain, which `effects.py` and `liquids.py` follow, of its particles and point lights, which `particles.py` and `lights.py` follow, of what its objects draw and create (`glows.py`, `spawned.py`), of how its objects and characters move (`ambient.py`, `walkers.py`), and of its sky, which `sky.py` follows, and how its mobys start and which of its classes keep or set their animation (`moby_motion.py`).
- [rac-rs2](https://github.com/AsobiCodes/rac-rs2), GPL-3.0: the corners and blending of Ratchet & Clank's star sprites, and how the metal layer's map is turned to the camera, which the shader in `nwo/levels/vertex_lit.py` follows.
- [rac4-decomp](https://github.com/OpenRAC/rac4-decomp), GPL-3.0: how Deadlocked's constructor starts a moby. No code of it is used.
- [Map-O-Matic](https://github.com/badger41/ratchet-map-o-matic): its documented findings on Deadlocked's light scales and 5-bit colours. No code of it is used.
