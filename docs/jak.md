# Jak and Daxter (OpenGOAL)

The browser reads Jak and Daxter: The Precursor Legacy through a user's own [OpenGOAL](https://opengoal.dev/) install, in place: nothing is written to it. OpenGOAL extracts the game from the user's disc when it installs it, so the browser does not read the disc image. The later Jak games are recognised and refused with a message.

The reader is `nwo/games/jak/`; `nwo/games/jak_game.py` registers the game as `jak1`. It follows OpenGOAL's source at v0.4.3 (ISC, notice in `nwo/games/jak/__init__.py`), and each module names the files it follows.

## Picking the game

Install the game in OpenGOAL first, then pick `<install>/active/jak1/data` as **Source**; `<install>/active/jak1` and `<install>` work too. The game is recognised by `out/jak1/fr3/GAME.fr3`. The default output root is `Documents\NWO Asset Browser\Jak and Daxter Output`, and the index is kept under `.cache/`.

The level files (FR3) are compressed with zstd, which Python 3.14 has built in. Python 3.11 to 3.13 needs the package `backports.zstd`.

**Versions.** The FR3 layout changes with OpenGOAL's releases. `fr3.VERSIONS` lists the ones this build reads (44, OpenGOAL v0.4.3); any other is refused, with its number in the message.

## What is supported

- **Shown:** characters and objects at rest in the 3D view with their levels of detail, and the Textures tab with export. The shading is a labelled preview: the texture times the vertex colour (`nwo/viewer/vertex_tint.py`; a decal is the texture alone), lit by the viewer, with the texels cut out that the draw mode discards.
- **Read, not shown yet:** skeletons, animation clips, blend shapes, environment-map passes, and the levels' terrain, scenery, foliage, collision, wind and eight time-of-day palettes.
- **Not read yet:** placed objects, cutscene clips, eye tracks, fog, sun, sky, ocean, particles, moods.
- **Not available yet:** model export and the level viewer.

The preview uses the viewer's light, not the game's, and leaves out the alpha of the vertices, which differs from a whole in about 2% of the draws. The game composes eyes while it runs, so many characters have blank ones.

## Files

| Path under the data folder | Contents | Module |
| --- | --- | --- |
| `out/jak1/fr3/<level>.fr3` | A level's textures, terrain (tfrag), instanced pieces (tie), foliage (shrub), collision and characters (merc). `GAME.fr3` holds what all levels share | `fr3.py`, `draw_mode.py` |
| `decompiler_out/jak1/raw_obj/*-ag.go` | Art groups: skeletons and clips | `art.py`, `anim.py` |

An install without the art groups still shows its models at rest.

**Names.** `models/<name>`, `textures/<page>/<name>`, `levels/<file>`. Copies in several levels are one entry when their contents agree; one that differs gets `@<level>`. `-lod0`, `-lod1` and so on are levels of detail of one entry. OpenGOAL's own level `test-zone` is left out.

## Values that are easy to get wrong

- 4096 units are a metre. Texture and vertex alpha run to 128, which is opaque or a whole.
- The picture is texture x vertex colour x light x 2 (`merc2.vert`, `merc2.frag`).
- A character vertex's matrix `n` is joint `n - 1`.
- An environment-map mode leaves bits unset: its alpha-test field means nothing while the test is off.
- Vertices of draws in the wind are not placed; they need their instance's matrix.
- Background strips do not all face the same way. OpenGOAL draws both sides.

## Skeletons and clips

`JakSource.rig(key)` gives a model's skeleton, its clips and its number of blend shapes; `Rig.track(index)` decodes a clip. A clip can be in another file than its skeleton, and is matched by its art group and joints.

- The first two joints hold matrices. `align` is the clip's movement through the world; `prejoint` carries the character and often sizes it.
- A joint does not take on its parent's scale, so place joints with `anim.worlds` and not with a plain parent chain.
- Frames per second are the clip's `speed` x 60, and the game mixes neighbouring frames (`anim.sample`).
- A blend shape's weight is (stored byte - 64) / 128.

OpenGOAL's GLB export leaves out the first two joints' matrices and the scale rule. It proves the joints' own tracks and the bind poses, not the final pose, which follows the game's source.

## Checks

```bash
python -m nwo.games.jak.inspect --game <data folder> --output-root <folder> --summary --verify
```

`--verify` decodes every model, skeleton, clip, texture and level, and lists each failure by cause. `tests/test_jak_*.py` run on built data; the parts that read an install need `JAK1_OPENGOAL`, the data folder of Jak 1 (`<install>/active/jak1/data`), and skip without it.
