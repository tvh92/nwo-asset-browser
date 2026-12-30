"""Jak and Daxter's levels in the level viewer (nwo.games.jak.scene) and the time of day they are read with (goal), on built data."""
import os
from pathlib import Path
import queue
import tempfile
import threading
import unittest

import numpy as np

from nwo.games.jak import draw_mode, fr3, goal, scene, source as jak_source
from tests.test_jak_fr3 import MODE, count, level, zstd

DATA = os.environ.get('JAK1_OPENGOAL')
# Two of a day's 24 hours differ: hour 12 goes from snapshot 2 to 3, hour 13 stays at 3.
HOURS = ' '.join(["(new 'static 'sky-color-hour :snapshot1 2 :snapshot2 3 :morph-end 0.5)" if h == 12 else
                  "(new 'static 'sky-color-hour :snapshot1 3 :snapshot2 3)" for h in range(24)])
FOGS = ' '.join(f"(new 'static 'mood-fog :fog-color (new 'static 'vector :x {i * 51}.0 :w 128.0) :fog-dists "
                "(new 'static 'vector :x 4096.0 :y 40960.0 :z 255.0 :w 51.0))" for i in range(8))
TABLES = f"""
;; a comment with a ( in it
(define *t* (new 'static 'sky-color-day :hour (new 'static 'inline-array sky-color-hour 24 {HOURS})))
(define *f* (new 'static 'mood-fog-table :data (new 'static 'inline-array mood-fog 8 {FOGS})))
(define *m* (new 'global 'mood-context))
(set! (-> *m* mood-fog-table) *f*)
(set! (-> *m* fog-interp) *t*)
(set! (-> *m* palette-interp) *t*)
"""


def info(name, function):
    return f"(define {name} (new 'static 'level-load-info :name '{name} :mood '*m* :mood-func '{function} :sky #t))\n"


def write_source(folder):
    """A goal_src/jak1 folder with the level of ``test_jak_fr3.level`` and a cave."""
    for name, text in (('gfx/mood/mood-tables.gc', TABLES), ('level/level-info.gc', info('village', 'update-mood-village1') + info('cave', 'update-mood-darkcave'))):
        path = Path(folder) / 'engine' / name
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding='utf-8')


class GoalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        write_source(tmp.name)
        self.moods = goal.Moods(tmp.name)

    def test_forms(self):
        self.assertEqual(goal.parse("(a 'b \"c ) d\" ; (\n (e #| ( |# 1.5))"), [['a', 'b', '"c ) d"', ['e', '1.5']]])
        for text in ('(a', 'a)'):
            with self.assertRaises(ValueError):
                goal.parse(text)

    def test_the_hour_picks_and_mixes_the_palettes(self):
        self.assertEqual(self.moods.light('village').weights, (0, 0, 1, 0, 0, 0, 0, 0))
        self.assertEqual(self.moods.light('village', 12.5).weights, (0, 0, 0.75, 0.25, 0, 0, 0, 0))
        self.assertEqual(self.moods.light('village', 13).weights, (0, 0, 0, 1, 0, 0, 0, 0))
        self.assertEqual(self.moods.light('cave').weights, (1, 0, 0, 0, 0, 0, 0, 0))   # caves do not ask for the hour

    def test_fog(self):
        fog = self.moods.light('village').fog
        np.testing.assert_allclose((*fog['colour'], fog['near'], fog['far'], fog['near_keep'], fog['far_keep']), (0.4, 0, 0, 1, 10, 1, 0.2))
        with self.assertRaises(KeyError):
            self.moods.light('elsewhere')


class SurfaceTests(unittest.TestCase):
    def flags(self, value):
        return scene.surface(draw_mode.decode(value))

    def test_every_mode_the_levels_use(self):
        blend, fb_only = 1 << 20, 1 << 21
        test = MODE & ~(0xFF << 8 | 3 << 16)   # without its reference and test
        self.assertEqual(self.flags(MODE), dict(cut=0x26 / 127))
        self.assertEqual(self.flags(MODE & ~(1 << 18)), dict(opaque=True))
        trans = test | blend | 1 << 24 | 126 << 8 | 2 << 16 | fb_only
        self.assertEqual(self.flags(trans), dict(soft=True, after=True, solid=126 / 127))
        self.assertEqual(self.flags(test | blend | 1 << 24 | fb_only)['solid'], scene.NEVER)          # NEVER: no depth
        self.assertEqual(self.flags(test | blend | 1 << 24 | 1 << 16 | fb_only)['solid'], 0.0)        # ALWAYS: all of it
        added = self.flags(trans & ~(7 << 24) | 3 << 24)
        self.assertEqual((added['blend'], added['opaque']), (1, True))
        with self.assertRaises(ValueError):
            self.flags(trans | 7 << 24)

    def test_the_palettes_are_mixed_in_64ths(self):
        colours = np.zeros((8, 1, 4), np.uint8)
        colours[2], colours[3] = (100, 200, 255, 128), (50, 200, 255, 255)
        self.assertEqual(scene.palette(colours, (0, 0, 0.75, 0.25, 0, 0, 0, 0)).tolist(), [[87, 200, 255, 128]])


def load(source, path, *zones):
    out = queue.Queue()
    scene.load_level(source, path, out, threading.Event(), list(zones) or None)
    return list(out.queue)


@unittest.skipUnless(zstd, 'no zstd')
class SceneTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data = Path(tmp.name) / 'data'
        (data / 'out/jak1/fr3').mkdir(parents=True)
        blob = level()
        for name in ('GAME', 'VI1'):
            (data / f'out/jak1/fr3/{name}.fr3').write_bytes(count(len(blob)) + zstd.compress(blob))
        self.goal = data / 'goal_src/jak1'
        write_source(self.goal)
        self.source = jak_source.JakSource(data, Path(tmp.name) / 'out', cache_dir=Path(tmp.name) / 'cache')
        self.addCleanup(self.source.close)

    def test_a_level(self):
        ground = np.zeros(3, fr3.COLLISION_VERTEX)
        ground['position'] = (0, 0, 0), (0, 0, 4096), (4096, 0, 0)
        self.source.level('VI1').collision = ground
        events = load(self.source, 'levels/VI1')
        # The built level has no sky textures: it says so, and the fog's colour stands behind it.
        self.assertEqual([e[1] for e in events if e[0] in ('error', 'fatal')], ['sky'])
        events = [e for e in events if e[0] != 'error']
        self.assertEqual(events[0][0], 'world')
        self.assertIsNone(events[0][1]['sky'])
        self.assertEqual(events[0][1]['background'], events[0][1]['fog']['colour'])
        self.assertEqual(events[-1][0], 'done')
        models = {e[1]: e for e in events if e[0] == 'model'}
        self.assertEqual(set(models), {'terrain/village/trans0', 'ties/village/0', 'ties/village/0_wind', 'shrubs/village/0', 'collision/village'})
        self.assertEqual([path for path, e in models.items() if e[3]], ['collision/village'])   # hidden at first
        self.assertEqual(models['collision/village'][2]['instance_colours'][0].tolist(), [[120, 120, 120, 128]] * 3)
        for _kind, _path, shape, _hidden, _zones in models.values():
            self.assertEqual(shape['instance_colours'].shape, (1, len(shape['positions']) // 3, 4))
        # Noon is palette 2, whose colour c is (2, c, 7, 128).
        self.assertEqual(models['terrain/village/trans0'][2]['instance_colours'][0].tolist(), [[2, c, 7, 128] for c in (0, 1, 2, 4)])

    def test_a_shape_without_area_is_left_out(self):
        self.assertNotIn('collision/village', [e[1] for e in load(self.source, 'levels/VI1') if e[0] == 'model'])   # three points in a line

    def test_what_sways_stands_where_its_instance_does(self):
        shape = next(e[2] for e in load(self.source, 'levels/VI1', 'ties') if e[1:2] == ('ties/village/0_wind',))
        places = np.array(shape['positions']).reshape(-1, 3) * fr3.METRE
        np.testing.assert_allclose(sorted(map(tuple, places.round(3))), sorted((x + a, y, 0) for x in (5, 6) for a, y in ((1, 0), (0, 1), (0, 0))), atol=1e-3)

    def test_draws_that_wrap_a_texture_otherwise_have_their_own_copy(self):
        entries = {path: entry for e in load(self.source, 'levels/VI1') if e[0] == 'materials' for path, entry in e[1].items()}
        for path, entry in entries.items():
            self.assertNotIn('vertex_tint', entry, path)
            if entry['_c']:
                self.assertTrue(entry['_c']['path'].endswith('#{}{}'.format(*entry['_c']['sampler']['address'])))

    def test_without_the_games_source_a_level_still_opens(self):
        for path in self.goal.rglob('*.gc'):
            path.unlink()
        events = load(self.source, 'levels/VI1')
        self.assertEqual([e[1] for e in events if e[0] == 'error'], ['time of day'])
        self.assertIsNone(next(e[1] for e in events if e[0] == 'world')['fog'])
        self.assertEqual(load(self.source, 'levels/none')[0][0], 'fatal')


@unittest.skipUnless(DATA and zstd, 'JAK1_OPENGOAL is not set')
class InstallTests(unittest.TestCase):
    def test_every_level_has_its_light(self):
        moods = goal.Moods(Path(DATA) / 'goal_src/jak1')
        for path in sorted((Path(DATA) / 'out/jak1/fr3').glob('*.fr3')):
            if path.stem not in ('GAME', 'test-zone'):
                self.assertAlmostEqual(sum(moods.light(path.stem).weights), 1, msg=path.stem)


if __name__ == '__main__':
    unittest.main()
