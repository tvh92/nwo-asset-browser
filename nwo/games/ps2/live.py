"""Records what a running level makes (``runtime``) for the level viewer: a few seconds of its water and other drawn effects,
its particles, the point lights and the objects its code creates, played as a loop. Its pools and rain are left out: they are
written out by hand (``effects``), and only what they need to know is taken from the running level.

A level program runs at a fraction of the console's speed here, so it runs in a process of its own (``Recorder``) that sends
each frame as it is made, and the finished loop is kept in the cache. Everything is in the viewer's Y-up axes.

A frame is a dict: ``positions`` (V, 3), ``uvs`` (V, 2) and ``colours`` (V, 4: bytes, 0x80 as full) of its triangles, and
``runs`` of them that share a texture and a blend [(texture key or None, blend, clamp, keep, first vertex, count)];
``particles``: None or ``runtime.Program._particles``' arrays; ``lights`` [(position, radius, colour, back factor)];
``objects`` [dict(slot, number, position, rotation, scale, alpha, adds, colour,
select)], in the games' axes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import pickle
import time
import zlib

import numpy as np

from nwo.games.ps2.mesh import AXES

TICKS = 2                 # ticks (1/60 s) between two frames
SETTLE, BLENDED, FRAMES = 5, 15, 105   # frames left out at the start, led into again at the loop's end, and kept
SECONDS = 120.0           # recording longer than this, a slow level keeps a shorter loop
SHORTEST = 30
SOURCES = ('ee.py', 'runtime.py', 'live.py', 'liquids.py', 'glows.py', 'nearby.py', 'particles.py', 'lights.py', 'gs.py', 'level.py', 'wad.py')
# Ratchet and what he carries follow him, not the level: his wrench, Clank, and Clank's packs.
CARRIED = frozenset({71, 601, 607, 1146, 1204})


def supported(game):
    from nwo.games.ps2.runtime import GAMES
    return game in GAMES


# -- frames ----------------------------------------------------------------------------------------------

def picture_key(program, texture, textures, notes):
    """The name of a ``runtime.Batch``'s texture, '' for one that does not decode; ``textures`` gains its picture."""
    try:
        picture = program.picture(texture)
    except (ValueError, KeyError, IndexError) as error:
        notes.add(f'an effect texture does not decode: {error}')
        return ''
    key = f'{picture.shape[1]}x{picture.shape[0]}_{hashlib.md5(picture.tobytes()).hexdigest()[:16]}'
    textures.setdefault(key, picture)
    return key


def pack(program, frame, textures):
    """The viewer's form of a ``runtime.Frame``; ``textures`` {key: RGBA bytes} gains the ones it names first."""
    runs, first, keys = [], 0, {}
    for batch in frame.batches:
        key = None
        if batch.texture is not None:
            key = keys.get(batch.texture)
            if key is None:
                key = keys[batch.texture] = picture_key(program, batch.texture, textures, frame.notes)
            if not key:
                continue
        count, state = len(batch.positions), (key, batch.blend, batch.clamp, batch.keep)
        if runs and runs[-1][0][:4] == state and runs[-1][1] is not None:
            runs[-1][0] = (*state, runs[-1][0][4], runs[-1][0][5] + count)
            runs[-1][1].append(batch)
        else:
            runs.append([(*state, first, count), [batch]])
        first += count
    batches = [batch for _run, members in runs for batch in members]
    empty = (np.zeros((0, 3), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 4), np.uint8))
    positions, uvs, colours = ((np.concatenate([getattr(b, name) for b in batches]) for name in ('positions', 'uvs', 'colours'))
                               if batches else empty)
    order = list(AXES)
    particles = frame.particles
    if particles is not None:
        particles = dict(particles, position=particles['position'][:, order], end=particles['end'][:, order])
    return dict(positions=positions[:, order].astype(np.float32), uvs=uvs.astype(np.float32), colours=colours,
                runs=[run for run, _members in runs], particles=particles,
                lights=[(np.asarray(at, np.float64)[order].tolist(), radius, colour, back)
                        for at, radius, colour, back in frame.lights],
                objects=[{k: v for k, v in item.items() if k != 'rows'} for item in frame.spawned
                         if item['number'] not in CARRIED])


def own_effects(program):
    """``runtime.Program.own_effects`` with its textures named, and {name: RGBA bytes} of them."""
    found, textures = program.own_effects(), {}
    for tile in found['water']['tiles'] if found['water'] else ():
        tile['layers'] = [(picture_key(program, texture, textures, set()) or None if texture else None, blend)
                          for texture, blend in tile['layers']]
    return found, textures


def _toward(frame, other, share):
    """``frame`` with its triangles moved a ``share`` of the way to ``other``'s, where both draw the same runs."""
    if [r[1:] for r in frame['runs']] != [r[1:] for r in other['runs']] or not frame['runs']:
        return frame
    uvs, target = frame['uvs'], other['uvs'].copy()
    for *_state, first, count in frame['runs']:   # a scrolling texture may be whole repeats further
        target[first:first + count] += np.round((uvs[first:first + count] - target[first:first + count]).mean(axis=0))
    mixed = {name: a + (b.astype(np.float32) - a) * share for name, a, b in (
        ('positions', frame['positions'], other['positions']), ('uvs', uvs, target),
        ('colours', frame['colours'].astype(np.float32), other['colours']))}
    return dict(frame, positions=mixed['positions'], uvs=mixed['uvs'].astype(np.float32),
                colours=np.rint(mixed['colours']).astype(np.uint8))


def loop(frames, blended=BLENDED):
    """The frames as a loop: the first ``blended`` come before its start, and its end moves over into them, so that water and
    other steady surfaces have no seam."""
    if len(frames) < blended * 2 + 1:
        return frames
    kept = frames[blended:]
    for i in range(blended):
        at = len(kept) - blended + i
        kept[at] = _toward(kept[at], frames[i], (i + 1) / (blended + 1))
    return kept


# -- recording -------------------------------------------------------------------------------------------

def record(image, number, send):
    """Run level ``number`` of a disc image and ``send`` ('frame', packed frame, new textures, share done) as it goes, then
    ('done', the loop, notes); ('failed', why) when it does not start. ('own', settings, textures) comes before the frames."""
    from nwo.games.ps2 import disc, ee, level as level_mod, runtime
    opened = disc.Disc(image)
    try:
        level = level_mod.Level(opened, number)
        program = runtime.Program(level)
        particles = runtime.particle_pictures(level)
        own = own_effects(program)
    except (ee.Stop, ValueError, IndexError, KeyError, StopIteration) as error:
        return send(('failed', f'{type(error).__name__}: {error}'))
    finally:
        opened.close()
    send(('particle_textures', particles))
    send(('own', *own))
    frames, notes, known, started, wanted = [], set(), {}, time.monotonic(), BLENDED + FRAMES
    if program.asleep:
        notes.add('some objects far from the start are asleep, as in the game')
    try:
        for i in range(SETTLE + wanted):
            for _ in range(TICKS - 1):
                program.run_tick()
            frame = program.tick()
            if i < SETTLE and i:
                continue
            textures = {}
            packed = pack(program, frame, textures)
            fresh = {k: v for k, v in textures.items() if k not in known}
            known.update(fresh)
            notes |= frame.notes
            if i >= SETTLE:
                frames.append(packed)
            send(('frame', packed, fresh, len(frames) / wanted))
            if time.monotonic() - started > SECONDS and len(frames) >= BLENDED + SHORTEST:
                notes.add(f'the loop is {(len(frames) - BLENDED) * TICKS / 60:.1f} s long: the level runs slowly')
                break
    except (ee.Stop, ValueError, IndexError) as error:   # what was recorded still plays
        notes.add(f'the level stopped after {len(frames)} frames: {error}')
    return send(('done', loop(frames), sorted(notes)))


def _work(image, number, pipe):
    try:
        record(image, number, pipe.send)
    except (BrokenPipeError, EOFError, OSError):   # the viewer went on to another level
        pass
    finally:
        pipe.close()


# -- the viewer's side -----------------------------------------------------------------------------------

def cache_path(source, number):
    code = hashlib.sha256()
    for name in SOURCES:
        code.update(Path(__file__).with_name(name).read_bytes() if Path(__file__).with_name(name).is_file() else name.encode())
    code.update(repr((source.disc.identity.serial, number)).encode())
    return source.cache_dir / 'level_effects' / f'{source.disc.identity.serial}_{number:02d}_{code.hexdigest()[:20]}.bin'


class Recorder:
    """Gives a level's recording as messages: from the cache, or from a process that makes it now."""

    def __init__(self, source, number):
        self.path, self.process, self.pipe = cache_path(source, number), None, None
        self.saved = self._load()
        if self.saved is None:
            import multiprocessing
            context = multiprocessing.get_context('spawn')
            self.pipe, child = context.Pipe(duplex=False)
            self.process = context.Process(target=_work, args=(str(source.image_path), number, child), daemon=True,
                                           name='nwo-level-effects')
            self.process.start()
            child.close()

    def _load(self):
        from nwo.common import extended
        try:
            with open(extended(self.path), 'rb') as f:
                return pickle.loads(zlib.decompress(f.read()))
        except Exception:   # absent or unreadable: record again
            return None

    def _store(self, data):
        from nwo.common import extended
        import os
        try:
            os.makedirs(extended(self.path.parent), exist_ok=True)
            part = self.path.with_suffix(f'.{os.getpid()}.part')
            with open(extended(part), 'wb') as f:
                f.write(zlib.compress(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL), 1))
            os.replace(extended(part), extended(self.path))
        except OSError:
            pass

    def messages(self, cancel):
        """Yield ``record``'s messages, all textures with the last one, until ``cancel`` is set."""
        if self.saved is not None:
            yield ('particle_textures', self.saved['particles'])
            yield ('own', *self.saved['own'])
            yield ('done', self.saved['frames'], self.saved['notes'], self.saved['textures'])
            return
        textures, particles, own = {}, {}, ({}, {})
        try:
            while not cancel.is_set():
                if not self.pipe.poll(0.2):
                    if not self.process.is_alive() and not self.pipe.poll(0):
                        yield ('failed', 'the recording process ended')
                        return
                    continue
                message = self.pipe.recv()
                if message[0] == 'frame':
                    textures.update(message[2])
                elif message[0] == 'particle_textures':
                    particles = message[1]
                elif message[0] == 'own':
                    own = message[1:]
                elif message[0] == 'done':
                    self._store(dict(frames=message[1], notes=message[2], textures=textures, particles=particles, own=own))
                    message = (*message, textures)
                yield message
                if message[0] in ('done', 'failed'):
                    return
        except (EOFError, OSError):
            yield ('failed', 'the recording process ended')
        finally:
            self.close()

    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.pipe.close()
            self.process = None
