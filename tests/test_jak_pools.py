"""The pools of Jak and Daxter's levels (nwo.games.jak.pools), on built tables; every pool of an install with ``JAK1_OPENGOAL``."""
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import types
import unittest

import numpy as np

from nwo.games.jak import goal, pools, source as jak_source
from tests.test_jak_fr3 import zstd

DATA = os.environ.get('JAK1_OPENGOAL')
WATER_ANIM = """
(defskelgroup *a-sg* art-a a-lod0-jg -1 ((a-lod0-mg (meters 999999))) :bounds (static-spherem 1 0 -2.5 40))
(defskelgroup *b-sg* art-b b-lod0-jg -1 ((b-lod0-mg (meters 20)) (b-lod1-mg (meters 999999))) :bounds (static-spherem 0 0 0 7))
(define *water-anim-look* (new 'static 'boxed-array :type water-anim-look
  (new 'static 'water-anim-look :skel-group '*a-sg* :anim 24 :ambient-sound-spec (static-sound-spec "x" :fo-min 70))
  (new 'static 'water-anim-look :skel-group '*b-sg* :anim 2 :ambient-sound-spec #f)))
"""


def waves(name, *rows, scale=''):
    rows = ' '.join(f"(new 'static 'ripple-wave {row})" for row in (*rows, ''))
    return f"(define ripple-for-{name} (the-as object (new 'static 'ripple-wave-set :count {rows.count(':scale')} :converted #f {scale} " \
           f":wave (new 'static 'inline-array ripple-wave 4 {rows}))))\n"


MUD = waves('mud', ':scale 64.0 :xdiv 1 :speed 1.5', ':scale 32.0 :xdiv -1 :zdiv 1', scale=':normal-scale 2.0') + waves('small-mud', ':scale 20.0 :xdiv 2') + """
(defmethod water-vol-method-22 ((this other)) (set! (-> x global-scale) 1.0))
(defmethod water-vol-method-22 ((this mud))
  (let ((gp-0 (new 'process 'ripple-control)))
    (set! (-> this draw ripple) gp-0)
    (set! (-> gp-0 global-scale) 4096.0)
    (set! (-> gp-0 waveform) ripple-for-mud)
    (set-vector! (-> this draw color-mult) 0.1 0.2 0.3 0.75)
    (case (-> this look)
      ((1 5) (set! (-> gp-0 close-fade-dist) 40960.0) (set! (-> gp-0 far-fade-dist) 81920.0) (set! (-> gp-0 waveform) (the-as x ripple-for-small-mud))))))
"""


def pool(**changes):
    """Two vertices, a metre apart, of a pool ten metres up."""
    matrix = np.eye(4)[:3]
    matrix[1, 3] = 10
    light = goal.Light((1.0,), None, False, ambient=(0.5, 0.5, 0.5), lights=(((0.0, 1.0, 0.0), (0.5, 0.25, 0.0)),), shine=(1.0, 0.5, 194 / 255))
    values = dict(name='p', style=pools.Style(pools.Waves(1.0, ((64.0, 1, 0, 1.0),)), 2.0, 10.0, 20.0), dark_eco=0.0, matrices=np.stack([matrix] * 2),
                  flat=np.array([(0.0, 0.0), (1.0, 0.0)]), offset=0.0, grid=np.array([(0, 0), (20, 0)]), up=1.0, rest_uvs=np.zeros((2, 2)),
                  colours=np.ones((2, 4)), tris=np.zeros((0, 3), int), picture=None, decal=False, blended=True, shine=(-1 / 4096, 2.0, (128, 128, 192)),
                  shine_picture=None, centre=np.array((0.0, 10.0, 0.0)), radius=5.0, level=10.0, light=light)
    return pools.Pool(**(values | changes))


class TableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, text in (('engine/common-obs/water-anim.gc', WATER_ANIM), ('levels/misty/mud.gc', MUD)):
            path = Path(tmp.name) / name
            path.parent.mkdir(parents=True)
            path.write_text(text, encoding='utf-8')
        self.folder, self.tables = Path(tmp.name), pools.Tables(tmp.name)

    def test_a_look_names_its_model_and_clip(self):
        group, model, clip, (centre, radius) = self.tables.look(0)
        self.assertEqual((group, model, clip, centre.tolist(), radius), ('art-a', 'a-lod0', 24, [1, 0, -2.5], 40))
        self.assertEqual(self.tables.look(1)[1], 'b-lod0')

    def test_a_kind_sets_its_waves_by_its_look(self):
        style = self.tables.style('mud', 0)
        self.assertEqual((style.scale, style.near, style.colour), (1.0, 1e6, (0.1, 0.2, 0.3, 0.75)))
        self.assertEqual(style.waves, pools.Waves(2.0, ((64.0, 1, 0, 1.5), (32.0, -1, 1, 0.0))))
        style = self.tables.style('mud', 5)
        self.assertEqual((style.near, style.far, style.waves.terms), (10, 20, ((20.0, 2, 0, 0.0),)))

    def test_the_actors_of_a_level(self):
        path = self.folder / 'decompiler_out/jak1/entities/x-actors.json'
        path.parent.mkdir(parents=True)
        install = SimpleNamespace(data_path=self.folder)
        self.assertEqual(pools.entities(install, 'x'), [])
        path.write_text(json.dumps([dict(etype='mud', lump=dict(look=1)), dict(etype='mud', lump={}), dict(etype='crate', lump=dict(look=1))]))
        self.assertEqual(len(pools.actors(pools.entities(install, 'x'))), 1)
        path.write_text('null')
        self.assertEqual(pools.entities(install, 'x'), [])


class PoolTests(unittest.TestCase):
    def test_waves_are_the_games_sum_of_sines(self):
        table = pools.Waves(1.0, ((10.0, 1, 0, 0.0), (5.0, 5, 3, 2.0))).table(0.5)
        # ripple-create-wave-table and ripple-update-waveform-offs, at column 3 of row 7
        multiple, delta = 4096.0, -2.0 * math.sqrt(34) * 4096 / 60
        phase = (delta * 30) % 65536 + 3 * 5 * multiple + 7 * 3 * multiple
        self.assertAlmostEqual(table[7, 3], 10 * math.cos(2 * math.pi * 3 / 16) + 5 * math.cos(2 * math.pi * phase / 65536), places=6)

    def test_the_grid_turns_about_its_corner(self):
        places = np.array([(100.0, 0, 200.0), (110.0, 0, 200.0), (100.0, 0, 220.4)])
        self.assertEqual(pools.grid_places(places, (100.0, 200.0, 10.0, 0.0)).tolist(), [[0, 0], [1, 0], [0, 2]])
        self.assertEqual(pools.grid_places(places, (100.0, 200.0, 10.0, 16384.0)).tolist(), [[0, 0], [0, 0], [2, 0]])   # none under 0

    def test_the_place_of_an_actor(self):
        actor = dict(etype='mud', quat=(0, 0, 0, 1), trans=(1, 2, 3, 0), lump={'rotoffset': 16384.0, 'trans-offset': [4096.0, 0.0, -8192.0, 1.0]})
        np.testing.assert_allclose(pools.placement(actor) @ (0, 0, 1, 1), (3, 2, 1, 1), atol=1e-12)
        np.testing.assert_allclose(pools.placement(dict(actor, quat=(0, 1, 0, 0))) @ (0, 0, 1, 1), (1, 2, 1, 1), atol=1e-12)
        self.assertEqual(pools.placement(dict(actor, etype='helix-water'))[1, 3], -10)

    def test_the_surface_takes_the_height_of_the_waves(self):
        found = pool()
        positions, normals, _colours = found.surface(np.array((0.0, 12.0, 0.0)), 0)
        np.testing.assert_allclose(positions, [(0, 11, 0), (1, 10, 0)], atol=1e-9)      # 64 of 128, times 2 metres; column 20 is 4 again
        slope = 64 * (1 - math.cos(math.pi / 8)) / 128
        np.testing.assert_allclose(normals[0], np.array((slope, 1, 0)) / math.hypot(slope, 1))
        half = found.surface(np.array((0.0, 30.0, 0.0)), 0)[0]                            # 15 metres from its sphere
        np.testing.assert_allclose(half[0], (0, 10.5, 0))
        np.testing.assert_allclose(found.surface(np.array((0.0, 90.0, 0.0)), 0)[1], [(0, 1, 0)] * 2)
        self.assertTrue(found.hidden((0, 7.9, 0)))
        self.assertFalse(found.hidden((0, 8.1, 0)))

    def test_an_offset_is_as_small_as_the_waves(self):
        np.testing.assert_allclose(pool(offset=-64.0).surface(np.array((0.0, 12.0, 0.0)), 0)[0][0], (0, 10, 0), atol=1e-9)

    def test_dark_eco_swells(self):
        self.assertEqual(pool().swell(3), (2.0, 1.0))
        self.assertEqual(pool(dark_eco=3.0).swell(0), (6.0, 1.0))
        scale, slope = pool(dark_eco=3.0).swell(16384 / 5 / 300 + 1 / 600)
        self.assertAlmostEqual(scale, 3.0, places=3)
        self.assertAlmostEqual(slope, 0.5, places=3)

    def test_light_and_colour(self):
        style = pools.Style(pools.Waves(1.0, ()), 1.0, colour=(1.0, 0.5, 1.0, 0.75))
        up = np.array([(0.0, 1.0, 0.0)])
        np.testing.assert_allclose(pool(style=style, colours=np.ones((1, 4))).lit(up, 0), [(1.0, 0.375, 0.5, 0.75)])
        np.testing.assert_allclose(pool(style=style, colours=np.full((1, 4), 9.0)).lit(up, 0)[0, 0], 255 / 128)
        self.assertEqual(pool(decal=True).lit(up, 0).tolist(), [[1, 1, 1, 1]])

    def test_a_shine_has_half_of_the_moods_colour(self):
        near, far = np.array((0.0, 12.0, 0.0)), np.array((0.0, 16.5, 0.0))
        np.testing.assert_allclose(pool().shine_colour(near), (1.0, 0.5, 146 / 128))     # the last: 194 / 255 x 192, cut to a whole byte
        np.testing.assert_allclose(pool().shine_colour(far), (0.5, 0.25, 73 / 128))      # half as strong, 1.5 metres off
        self.assertEqual(pool(shine=None).shine_colour(near), (0, 0, 0))

    def test_deadly_water_goes_on_and_off(self):
        found = pool(period=(4.0, 0.0, 0.5))
        self.assertEqual([found.danger(t) for t in (0, 0.0625, 1, 2, 2.0625, 3, 5)], [0, 0.5, 1, 1, 0.5, 0, 1])
        style = pools.Style(pools.Waves(1.0, ()), 1.0, deadly_colour=(0.0, 0.0, 0.0, 0.5), deadly_light=(0.3, 0.6, 0.0, 1.0))
        times, more = pool(style=style, deadly=True).tint(0)
        self.assertEqual((times.tolist(), more.tolist()), ([0, 0, 0, 0.5], [0.3, 0.6, 0, 1]))
        style.glow = (0.0, 0.0, 0.0, 1.0)      # adds to the alpha while it is safe, too
        self.assertEqual(pool(style=style).tint(0)[1].tolist(), [0, 0, 0, 1])

    def test_a_pool_that_cannot_be_read_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            for name, text in (('goal/engine/common-obs/water-anim.gc', WATER_ANIM), ('goal/levels/misty/mud.gc', MUD),
                               ('decompiler_out/jak1/entities/x-actors.json', json.dumps([dict(etype='mud', lump=dict(look=9, name='mud-1'))]))):
                path = data / name
                path.parent.mkdir(parents=True)
                path.write_text(text, encoding='utf-8')
            source = types.SimpleNamespace(data_path=data, moods=types.SimpleNamespace(folder=data / 'goal'), level=lambda _stem: types.SimpleNamespace(name='x'))
            errors = []
            self.assertEqual(pools.read_pools(source, 'X', None, lambda name, error: errors.append((name, type(error)))), [])
            self.assertEqual(errors, [('mud-1', IndexError)])


@unittest.skipUnless(DATA and zstd, 'JAK1_OPENGOAL is not set')
class InstallTests(unittest.TestCase):
    def test_every_pool_of_the_install(self):
        with tempfile.TemporaryDirectory() as folder:
            source = jak_source.JakSource(DATA, folder, cache_dir=folder)
            self.addCleanup(source.close)
            errors, count = [], 0
            for path in source.levels:
                stem = path.split('/', 1)[1]
                name = source.level(stem).name
                for found in pools.read_pools(source, stem, source.moods.light(name), lambda *row: errors.append(row)):
                    count += 1
                    positions, normals, colours = found.surface(found.centre + (0, 5, 0), 1.0)
                    self.assertTrue(np.isfinite(np.hstack([positions, normals, colours])).all(), found.name)
                    self.assertGreaterEqual(found.grid.min(), 0, found.name)      # as in the art groups
            self.assertEqual((errors, count), ([], 49))


if __name__ == '__main__':
    unittest.main()
