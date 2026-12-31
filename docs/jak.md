# Jak and Daxter (OpenGOAL)

The browser reads Jak and Daxter: The Precursor Legacy and the models and textures of Jak II through a user's own [OpenGOAL](https://opengoal.dev/) install, in place: nothing is written to it. OpenGOAL extracts the game from the user's disc when it installs it, so the browser does not read the disc image. Jak 3 and Jak X are recognised and refused with a message.

The reader is `nwo/games/jak/`; `nwo/games/jak_game.py` registers the games as `jak1` and `jak2`. It follows OpenGOAL's source at v0.4.3 (ISC, notice in `nwo/games/jak/__init__.py`), and each module names the files it follows.

## Picking the game

Install the game in OpenGOAL first, then pick `<install>/active/jak1/data` as **Source**; `<install>/active/jak1` and `<install>` work too. For Jak II pick `<install>/active/jak2/data`. A game is recognised by `out/<game>/fr3/GAME.fr3`; an install folder with both opens Jak 1. The default output root is `Documents\NWO Asset Browser\Jak and Daxter Output` or `Jak II Output`, and the index is kept under `.cache/`.

The level files (FR3) are compressed with zstd, which Python 3.14 has built in. Python 3.11 to 3.13 needs the package `backports.zstd`.

**Versions.** The FR3 layout changes with OpenGOAL's releases. `fr3.VERSIONS` lists the ones this build reads (44, OpenGOAL v0.4.3); any other is refused, with its number in the message.

## What is supported

- **Shown:** characters and objects at rest in the 3D view with their levels of detail, and the Textures tab with export. The shading is a labelled preview: the texture times the vertex colour (`nwo/viewer/vertex_tint.py`; a decal is the texture alone), lit by the viewer, with the shine and the eyes the game adds while it runs, and the texels cut out that are nearly see-through ([alpha](#values-that-are-easy-to-get-wrong)).
- **Levels:** terrain, scenery and foliage in the level viewer, with the light the game stores in them at noon, its fog, its sky, its sea and its pools of water, dark eco, lava and mud ([Levels](#levels)).
- **Jak II:** the same for its characters, objects and textures, with the skull gems of the metal heads (`composed.py`), which stand still here. Its level files are read, but the level viewer does not open them yet: their light is in other tables.
- **Read, not shown yet:** skeletons, animation clips and blend shapes.
- **Not read yet:** cutscene clips.
- **Not available yet:** model export.

The preview uses the viewer's light, not the game's, and leaves out the alpha of the vertices, which differs from a whole in about 2% of the draws (it does weaken a shine).

- **Shine:** `merc-effect` names a picture of the surroundings for metal, glass and hair. It is looked up by the way the surface mirrors the view and added after the light, times the texture's alpha. The model's strength and colour are the game's; the colour of the sky it is multiplied by is a neutral grey here (`hooks.SKY`), as a model has no level or time of day. The strength is the one close by.
- **Eyes:** `composed.eye` draws iris, pupil and lid as `render-eyes` does, at 128 pixels instead of 32 or 64. A model at rest plays no clip, so where they look is the viewer's choice: ahead, with open lids, with the sizes and the squint of the character's first clip that moves its eyes (`composed.ahead`). A character whose eye pictures its level does not hold keeps the stored grey ones, and the model's notes say so.

- **Jak in Jak II:** the game mixes his skin and hair from a normal and a dark picture as he turns into Dark Jak, and the FR3 file names such a picture by a number below zero (`composed.SKIN`). His models have the normal one here, and `darkjak-highres` the dark one. Four other pictures of that kind are not shown, so their parts are white: the blasts of bombs, the security walls and the tracks of the fortress tank.

## Files

| Path under the data folder | Contents | Module |
| --- | --- | --- |
| `out/jak1/fr3/<level>.fr3` | A level's textures, terrain (tfrag), instanced pieces (tie), foliage (shrub), collision and characters (merc). `GAME.fr3` holds what all levels share | `fr3.py`, `draw_mode.py` |
| `decompiler_out/jak1/raw_obj/*-ag.go` | Art groups: skeletons and clips | `art.py`, `anim.py` |
| `goal_src/jak1/engine/gfx/mood/mood-tables.gc`, `goal_src/jak1/engine/level/level-info.gc`, `goal_src/jak1/engine/gfx/sky/sky.gc` | The light, fog, sky and sun of each level by the hour | `goal.py`, `sky.py` |
| `goal_src/jak1/engine/gfx/ocean/ocean-tables.gc`, `ocean-frames.gc` | Where the sea lies, its colours and its waves | `ocean.py` |
| `decompiler_out/jak1/entities/<level>-actors.json`, `goal_src/jak1/engine/common-obs/water-anim.gc`, `dark-eco-pool.gc` and the levels' own files | Where the pools, falls of lava and launchers of particles stand, their models, waves, colours and tables | `pools.py`, `falls.py`, `sparks.py`, `parts.py` |

An install without the art groups still shows its models at rest.

**Names.** `models/<name>`, `textures/<page>/<name>`, `levels/<file>`. Copies in several levels are one entry when their contents agree; one that differs gets `@<level>`. `-lod0`, `-lod1` and so on are levels of detail of one entry. OpenGOAL's own level `test-zone` is left out.

## Levels

`scene.py` loads a level for the level viewer, which draws it as "Game vertex light" (`nwo/levels/vertex_lit.py`): texture x stored colour x 2, then the fog, as OpenGOAL's shaders do.

- **Zones:** `terrain`, `ties` (scenery), `shrubs`, `distant` (the coarse terrain the game shows of a level from afar) and `collision`. The last two start hidden; "Collision/helpers" shows them. Collision is grey, lighter the more it faces up, which is the viewer's choice. Only the finest level of detail is loaded.
- **Time of day:** always noon. A vertex names a colour that eight palettes hold, one for each snapshot of the day. `goal.py` reads the mood tables from the install's `goal_src/jak1` when a level is opened, and takes from them the palettes for the hour and the fog. Caves, the Lava Tube and the Citadel use the first palette at any hour, as their code does; the final boss's arena is lit as before its film. Lamps, lava, lightning and fades that the code adds to the palettes while the game runs are left out, so places lit by them are darker than in the game, except in the Lost Precursor City.
- **Changing light:** in the Lost Precursor City (`sunken`, `sunkenb`) six of the palettes follow the clock: one of lamps that swell and fade, four of light that ripples through water, and one of the electrified water nearest to the camera that switches on and off. Pools that are always deadly light nothing extra, as in the game. `live_light.py` works out the weights from the numbers in `mood.gc` and `sunken-water.gc`. There a vertex keeps the number of its colour, and `nwo/levels/jak_light.py` mixes a small texture of the colours anew when the weights change. Other levels, and other games, keep the colours they were loaded with.
- **Surfaces:** `surface` turns a draw mode into what the viewer does with its alpha: cut out below the reference, blended, or added. A test checks it for every mode the levels use.
- **Sky:** `sky.py` builds what the game draws around the camera: the roof (the level's eight sky textures mixed for the hour), two sliding layers of clouds, the colour under the horizon and the sun's sprites. The stars, the green sun and the moon are left out, as it is always noon. A level whose sky cannot be read has the colour of its fog behind it, and says so.
- **Sea:** `ocean.py` reads the level's map and computes the waves and the picture on the surface as the game's console programs do; `nwo/levels/jak_ocean.py` draws them. The flat sea comes before the level, the waves around the camera after it, half transparent close by. It is the zone `sea`. A map has no sea under the land of any level that shares it. The game shows that land from the neighbouring level, but the viewer loads one level, so it fills those holes with sea wherever the level itself has no ground under the surface or in it, as the swamp's tar. That filler is the viewer's choice, not game data.
- **Pools:** `pools.py` reads the `water-anim` actors: water, dark eco, lava and mud. `nwo/levels/jak_pools.py` draws them after the level, in the zone `pools`. A pool's vertices lie on a grid, over which a table of 16 x 16 heights repeats; it is a sum of up to three sine waves. The heights replace the stored ones, and waves flatten between two distances from the camera that each pool sets. Pools are lit like characters, by the mood times the pool's own colour, with their shine. The electrified water of the Lost Precursor City switches on and off as in the game. The helix pool stands at the bottom, where it waits. An actor's `light-index` puts it in another of its level's groups of lights, as the bucket in Rock Village (`Moods.group`).
- **Lava falls:** `falls.py` places the falls and flows of the Lava Tube. They loop their only clip while their picture slides, and are drawn with the pools. Village 3's two `lavaspoutdrip` actors are left out: no code in the game makes them.
- **Particles:** `sparks.py` runs the game's particles from its `defpart` and `defpartgroup` tables, 60 steps a second, and `nwo/levels/jak_sparks.py` draws them last. The sparks over dark eco and electrified water belong to their pools. `parts.py` places the others, such as smoke, embers, bubbles, waterfalls, torches and butterflies, at the levels' `part-spawner` actors, in the zone `particles`, and with them the vents and clusters of eco. The lots come from a seed, so a puff is of the game's kind but never the same one.
  - Groups launch while their bounds are in view, by the distances in the tables. That is the console's rule: OpenGOAL ignores those distances unless its setting for PS2 particles is on.
  - In a still picture the clock stands still, so a group new to it has run before for as long as its particles live, at most ten seconds. While nobody holds the clock (`LevelViewport.clock_free`), a load included, nothing is run beforehand after the first picture, since that would halt the view each time the camera turns: a group starts when it comes into view, and the sparks of a pool that comes back into view catch up over some pictures (`sparks.AT_ONCE`).
  - A group's last item is launched first. Pictures are drawn one after the other, the one launched first below, as OpenGOAL does; which that is depends on what ran before, so smoke and spray can lie over each other otherwise than in the game.
  - A flat sprite is drawn at most twice as wide and high as it is far from the camera, as in the game. Without that limit the spray of a waterfall close by covers the whole picture.
  - The shimmer of heat is a polygon that shows a copy of the picture so far, with a ring around its middle that shows what lies nearer to it or further out.
  - Levels are shown as at the start of the game: a vent that opens later has no eco, and launch pads have no rays, as Jak carries no blue eco.
  - Left out, and counted with the reason in the log: actors that name no group or one the source lacks, and launchers that it lacks. The drops in the grotto on Sentinel Beach are one of these: that actor launches them by its own code.
- **One world:** `levels/whole-world` (`one_world.py`, `nwo/levels/jak_world.py`) loads the 21 level files of the story together; the game keeps all of them in the same coordinates, so nothing is moved. `intro`, `demo` and `title` are left out. The camera starts at Sandover Village.
  - Fog, sky and the light on the sea are those of the level whose boxes (`bsp-header`, `art.boxes`) are nearest to the camera, and fade into the next as fast as the game's do. An enclosed level counts only for a camera inside it. That rule for a camera away from the boxes is this viewer's; the game has two levels loaded and knows no other place.
  - The sea is that of the level the camera is in, and lies only where the game's map has it; in a level without one there is none, as in the game. Where neither ground nor sea lies, the colour of the fog stands in for the game's black, which no path in it looks down on.
  - From 400 metres on, a level's plants and the enclosed levels (caves, the Lost Precursor City, the lava tube, the citadel) are left out; from inside an enclosed level, all far levels are. Pools stand still from 300 metres on, and particles run only within their reach. A draw smaller than one and a half pixels is left out.
- **Speed:** `nwo/levels/jak_draw.py` draws the scenery once a level is loaded: the same picture as `vertex_lit.draw_models` from a list made ready beforehand, without the draws that are out of view. While the clock runs, the picture on the sea is made anew at most every 30 ms.
- **What a level places:** three zones, `objects`, `characters` and `enemies`, posted as actors, so the viewer's "Actors" switch hides them and a click names one.
  - `catalogue.py` reads from the GOAL source what each type of actor looks like: its setup names a skeleton group and a first state, that state's code names the clip. Types that decide by more (crates, platforms by level, bridges) and those that are not there at the start of the game have hand-written tables in it.
  - `objects.py` places them and moves platforms (their `sync` and path), precursor orbs, lava balloons, the citadel's turning discs, fish and drillers. `roamers.py` lets enemies patrol: the game's rules run step by step over the level's nav mesh (in `<level>-vis.go`) until a walker is back at a point it left before, and that stretch repeats. They patrol as if Jak stood close by unnoticed.
  - They are lit by the mood, not by stored colours (`uMood` in `nwo/levels/vertex_lit.py`), and their shine is a second pass.
  - The viewer's own choices: the repeat; random numbers from the actor's own number; a fish keeps one speed and one line beside its path. In the one world, a level's actors are left out from 150 m off, and a model whose nearest actor is under 4 pixels.
  - Not shown: who hides until Jak comes near (sharks, snakes, spiders on threads, the yeti), who comes later in the story, and flocks (seagulls, bats, the pelican). These stand still where the game moves them: puffers, balloon lurkers, wall platforms, cave elevators, windmills in the wind. The reasons are in the log.
- **Not drawn in levels:** the shine of environment maps on the scenery, and the particles that placed objects launch themselves, such as Jak's zoomer. Scenery in the wind stands still.

Without `goal_src` in the install a level opens with its first palette and no fog, sky or sea, and says so.

## Values that are easy to get wrong

- **An actor's `scale`:** `process-drawable-from-entity!` sets the size to one, so the `scale` in a level's file does not count, except where a type reads it itself (`SIZED` in `objects.py`).
- **Joint numbers in the source:** `node-list data` starts with the process itself, so its numbers are one higher than the joints of an art group.
- 4096 units are a metre. Texture and vertex alpha run to 128, which is opaque or a whole.
- The picture is texture x vertex colour x light x 2 (`merc2.vert`, `merc2.frag`).
- A character vertex's matrix `n` is joint `n - 1`.
- An environment-map mode leaves bits unset: its alpha-test field means nothing while the test is off.
- The alpha test in a character's draw mode is not what cuts holes: it is on for the parts with a shine alone, and OpenGOAL's renderer does not read it. There the texture's alpha is the strength of the shine. In the other parts `merc2.frag` discards a pixel under 0.128, but in Jak II not where the part's `ignore-alpha` bit is set.
- The effects of a `merc-ctrl` begin at byte 160 in Jak II and 112 in Jak 1. Their triangle counts agree with the FR3 file's, which proves the place.
- An art group names the textures of eyes by other numbers than the FR3 file. The level's `bsp-header` holds the table between them (`art.remap`); in some levels it has rows twice, and in some it is empty.
- A mood table's `env-color` in Jak 1 is not what a shine gets: `time-of-day.gc` halves it, once, after the tables are read.
- A light's stored alpha means nothing: the game sets it to 1 for the ambient light and 0 for the others, so how see-through a pool is comes from its own colour.
- Vertices of draws in the wind are not placed; they need their instance's matrix.
- Background strips do not all face the same way. OpenGOAL draws both sides.

## Skeletons and clips

`JakSource.rig(key)` gives a model's skeleton, its clips and its number of blend shapes; `Rig.track(index)` decodes a clip. A clip can be in another file than its skeleton, and is matched by its art group and joints.

- A clip of Jak II gives the number of its joints without their names. Many have their frames packed with LZO, in one stream without the bytes that fill up the last block of 16 (`art.lzo`).
- `anim.eyes` reads a clip's track for the eyes: where the iris is, how far the lid is shut, and the sizes.
- The first two joints hold matrices. `align` is the clip's movement through the world; `prejoint` carries the character and often sizes it.
- A joint does not take on its parent's scale, so place joints with `anim.worlds` and not with a plain parent chain.
- Frames per second are the clip's `speed` x 60, and the game mixes neighbouring frames (`anim.sample`).
- A blend shape's weight is (stored byte - 64) / 128.

OpenGOAL's GLB export leaves out the first two joints' matrices and the scale rule. It proves the joints' own tracks and the bind poses, not the final pose, which follows the game's source.

## Checks

```bash
python -m nwo.games.jak.inspect --game <data folder> --output-root <folder> --summary --verify
```

`--verify` decodes every model, skeleton, clip, texture and level, loads every level scene, and lists each failure by cause; it leaves out the level scenes of Jak II, and names its model `squid-lights`, which has no triangles. `tests/test_jak_*.py` run on built data; the parts that read an install need `JAK1_OPENGOAL`, the data folder of Jak 1 (`<install>/active/jak1/data`), or `JAK2_OPENGOAL`, that of Jak II, and skip without them.
