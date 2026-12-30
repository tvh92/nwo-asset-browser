# NWO Asset Browser — agent guide

A Windows desktop tool, made for New Wiki Order (NWO) wiki renders, that reads game files directly (the Ratchet & Clank series and Jak and Daxter now; more series later): an asset browser with an interactive 3D model, level and Flash UI viewer, plus exporters (glTF/GLB/OBJ, FBX/USD/.blend through Blender, and a validated research Blender pipeline). The code is the Python package `nwo/`.

It reads sixteen games. The folder or disc image picked as the source decides which one (`nwo/games/`, [docs](docs/rift-apart.md#how-the-browser-picks-the-game)). What each reader supports is in the README and its doc:

- **Ratchet & Clank: Rift Apart** (PC install, `rcra/`): active; [docs](docs/rift-apart.md).
- **Ratchet & Clank 2016** (PS4, extracted `CUSA01073`): maintained only. Do not start new 2016 decode, capture or shader work unless asked.
- **PS3 games** (Tools of Destruction to Into the Nexus, `luna/`): a port of ReLunacy (GPL-3.0), so every module ported from it names ReLunacy and the files it follows; [docs](docs/ps3.md). Full Frontal Assault is checked on its trial (`NPUA80642`), the only copy on the development machine.
- **PS2 games** (R&C 1 to Deadlocked, `ps2/`): written from Wrench (GPL-3.0-or-later) and OpenRAC's notes (MIT), so every module names what it follows; [docs](docs/ps2.md).
- **Size Matters and Secret Agent Clank** (PS2 and PSP, `hig/`): [docs](docs/hig.md). Secret Agent Clank on PS2 has other files than the other three discs, read by the `san*.py` modules.
- **Jak and Daxter and Jak II** (through the user's OpenGOAL install, `jak/`; Jak II without its levels): follows OpenGOAL's source (ISC), so every module names the files it follows; [docs](docs/jak.md). The install is read only, and OpenGOAL's own extractor writes into its project folder, so never run it on the install itself. Tables in its `goal_src/` (moods, fog, ocean, particles) are game data: read them from the install at run time, never copy them into the repo.

History and evidence live in the local-only `Research/` folder inside this checkout; it is gitignored and never committed (index and sorting rules: [Research/research.md](Research/research.md)).

The repository layout is in the [README](README.md#repository-layout).

Before changing a subsystem, read the section of its doc that covers the code you are touching: [viewer](docs/viewer.md), [levels](docs/levels.md), [pipeline](docs/pipeline.md), [animation](docs/animation.md), [shading](docs/shading.md), [Rift Apart](docs/rift-apart.md), [PS3](docs/ps3.md), [PS2](docs/ps2.md), [Size Matters](docs/hig.md), [Jak and Daxter](docs/jak.md). The code is the source of truth when a doc and the code disagree; fix the doc.

## Working rules

- Diagnose a failure from its log before retrying; prefer targeted inspection and deterministic checks over long trial loops, and reuse validated mappings and scripts.
- Never add game data to the repository: no extracted assets, `.model`/`.texture`/`.material` files, DDS or PNG exports, renders, `.blend` outputs, reports or logs. It holds code, small configuration/profile data, docs and the CC0 HDRI.
- Nothing writes into the tracked repository or the source folders. Runtime output goes to the user's output root, caches to `.cache/` (ignored), settings to `%APPDATA%/NWO Asset Browser/`. Scripts, smoke tests and manual runs must pass an explicit `--output-root` (or `APPDATA`), never the default: a folder under `Research/<category>/<YYYY-MM-DD>_<topic>/` (categories in [Research/research.md](Research/research.md)); Rift Apart research goes under `Research/rift-apart/<category>/<YYYY-MM-DD>_<topic>/`, PS2 research under `Research/ps2/<category>/<YYYY-MM-DD>_<topic>/` (reference projects in `Research/ps2/tooling/`), PS3 research under `Research/ps3/<category>/<YYYY-MM-DD>_<topic>/` (the pinned ReLunacy reference copy is in `Research/ps3/tooling/`), Jak research under `Research/jak/<category>/<YYYY-MM-DD>_<topic>/` (roadmap and plan in `Research/jak/`). The session scratchpad is too long a path for `run.py`.
- Paths such as `Research/.../`, `decodes/...` or `*_DECODE.md` in code comments and evidence strings cite notes in the local `Research/` folder. They are provenance, not files in git; do not link them from tracked docs.
- Never present an inferred shader or lighting value as decoded game data. Keep unknown parameters, runtime tints, time-driven terms and VFX as visible limitations.
- Many tracked files are CRLF. Keep each file's line endings (check and write with Python, never `sed`); `git diff --stat` must show only the lines you meant to change. Count `b'\r\n'` against lone `b'\n'` in bytes (`grep -c` is unreliable here), open files for writing with `newline=''` or in binary mode, and write patch scripts with the Write tool rather than Bash heredocs (backslashes get mangled).
- For GUI checks never screenshot the desktop (`ImageGrab`); check Tk widget geometry or use the viewer's GL `capture_png`.
- Run everything that opens a window (level and model captures, GUI smoke tests, the test modules that use Tk, the full suite) through `python -m nwo.quiet <script.py or -m module> [arguments]`. It puts the windows on an invisible desktop, so none covers the user's work or takes the focus, and `capture_png` gives the same pixels. Open a window on the user's desktop only when they ask to see it.

## Materials and pipeline

Never mix rules between games: 2016 material rules, graph translations, slot meanings and the 2016 BRDF never apply to Rift Apart, PS3, PS2 or Jak materials.

Before changing materials, shading, exports or the Blender pipeline, read [.claude/rules/materials.md](.claude/rules/materials.md) and [.claude/rules/pipeline.md](.claude/rules/pipeline.md). Claude Code loads them by itself when it opens matching files; other agents must open them.

## Testing

Run from the repository root (`python -m pip install ruff` once). Scale the checks to the change:

- **Default:** ruff, the tests for the code you touched (its own test module plus any that exercise the same functions), and one real-archive check of the affected asset (viewer render, export, or a pipeline build with reopen validation). This is enough to commit and push.
- **Full suite** (the unittest command below): only when the change touches shared code broadly, such as archive/format decoders, the shared BRDF or lighting, the viewport or shading plumbing used by every material, the pipeline driver, or a refactor across modules. A new or changed per-graph rule is not broad.
- Don't rerun a check that already passed on the same code, and don't hold a commit for a failure in another session's uncommitted changes; name it in the report.

```bash
python -m nwo.quiet -m unittest discover -s tests -t .
python -m ruff check nwo tests
```

- Headless GUI smoke tests (Tkinter, background workers) run under a timeout, must not set the `'source'` setting (it starts a scan that can stall the run), and use a temporary `APPDATA`.
- Tests that need game files read `RC2016_RESEARCH` (the R&C 2016 archive folder, `CUSA01073`) `RCRA_GAME` (the Rift Apart install folder) or `RCF_TOD_GAME` / `RCF_QFB_GAME` / `RCF_ACIT_GAME` / `RCF_A4O_GAME` / `RCF_ITN_GAME` (the title folders of Tools of Destruction, Quest for Booty, A Crack in Time, All 4 One and Into the Nexus) or `RAC1_ISO` / `RAC2_ISO` / `RAC3_ISO` / `RAC4_ISO` (the PS2 disc images) or `RACSM_PS2_ISO` / `RACSM_PSP_ISO` / `SAC_PSP_ISO` / `SAC_PS2_ISO` (Size Matters and Secret Agent Clank) or `JAK1_OPENGOAL` / `JAK2_OPENGOAL` (the data folders of Jak 1 and Jak II in an OpenGOAL install) and skip without them; tests that need saved evidence read `Research/` and skip when it is absent.
- **The R&C 2016 archive is available locally again.** Set `RC2016_RESEARCH` to its `CUSA01073` folder and run the 2016 real-archive checks (the one-asset check, the scan, the pipeline build) like any other. `Research/rc2016-pending-tests.txt` lists checks logged while it was gone; run them when the work touches that code. The `source` setting may still point at an old path.
- Changes to the archive, index or model-listing code also need a scan (`python nwo/pipeline/run.py --extracted-root <game> --output-root <folder> --blender <blender.exe> --list-models-json <file>`). Changes to the Rift Apart reader need `python -m nwo.games.rcra.inspect --game <install> --output-root <folder> --summary --verify`, and changes to the PS3 reader `python -m nwo.games.luna.inspect --game <title folder> --output-root <folder> --summary --verify`, and changes to the PS2 reader `python -m nwo.games.ps2.inspect --game <disc image> --output-root <folder> --summary --verify`, and changes to the High Impact Games reader the same with `nwo.games.hig.inspect`, and changes to the Jak reader `python -m nwo.games.jak.inspect --game <data folder> --output-root <folder> --summary --verify`.
- Changes to shared code reached through the game seam (`viewer/loader.py`, `export/models.py`, `app/window.py`) need the tests for every game (`tests/test_games.py`, and the `test_rcra_*`, `test_luna_*`, `test_ps2_*`, `test_hig_*` and `test_jak_*` modules). Blender-side modules (`builder.py`, `game_shader.py`, weapon merges) only import inside Blender.

## Git and GitHub

- Remote: `https://github.com/tvh92/nwo-asset-browser` (public), branch `main`. The user leaves git management to agents. No force-pushes or history rewrites.
- Check `git status` at the start of a task. Several sessions can share this checkout, so staged and modified files are often not yours: commit only your own paths (`git commit -o <paths>`, or a temporary `GIT_INDEX_FILE` when a file mixes your hunks with another session's), never a plain `git commit -a`. After a change passes its tests, commit it as a focused commit with a clear message and push.
- `.gitattributes` stores files byte for byte (`* -text`); keep it, because `run.py` hashes its own sources.
- Keep docs in step with behaviour: reference style, no dated change logs, no personal paths or machine-specific locations.
