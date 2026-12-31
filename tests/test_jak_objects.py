"""What Jak and Daxter's levels place (nwo.games.jak.objects, catalogue and roamers), on built data; a level of an install with ``JAK1_OPENGOAL``."""
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from nwo.games.jak import catalogue, goal, objects, roamers, scene, source as jak_source
from nwo.levels import jak_draw
from nwo.levels.level_motion import Motion

DATA = os.environ.get('JAK1_OPENGOAL')
SOURCE = """
(deftype process-drawable (process) ((a int)))
(deftype nav-enemy (process-drawable) ((a int)))
(deftype hog (nav-enemy) ((a int)))
(deftype lamp (process-drawable) ((a int)))
(deftype money (process-drawable) ((a int)))
(defskelgroup *hog-sg* hog hog-lod0-jg hog-idle-ja ((hog-lod0-mg (meters 20)) (hog-lod1-mg (meters 999999))))
(defskelgroup *lamp-sg* lamp lamp-lod0-jg lamp-idle-ja ((lamp-lod0-mg (meters 999999))))
(defskelgroup *crate-wood-sg* crate crate-wood-lod0-jg crate-idle-ja ((crate-wood-lod0-mg (meters 999999))))
(defskelgroup *crate-iron-sg* crate crate-iron-lod0-jg crate-idle-ja ((crate-iron-lod0-mg (meters 999999))))
(define *hog-nav-enemy-info* (new 'static 'nav-enemy-info :idle-anim 5 :walk-anim 6 :walk-travel-speed (meters 3) :walk-rotate-speed (degrees 360)
  :walk-turn-time (seconds 0.5) :use-align #t))
(defmethod init-from-entity! ((this hog) (arg0 entity-actor)) (initialize-skeleton this *hog-sg* '()) (go nav-enemy-idle) (none))
(defmethod init-from-entity! ((this lamp) (arg0 entity-actor)) (initialize-skeleton this *lamp-sg* '()) (go lamp-broken) (go lamp-idle) (none))
(defstate nav-enemy-idle (nav-enemy) :code (behavior () (loop (suspend) (ja :num! (loop! 1.0)))))
(defstate lamp-idle (lamp) :code (behavior () (ja :group! lamp-swing-ja :num! min) (suspend)))
"""


def actor(kind='hog', quat=(0.0, 0.0, 0.0, 1.0), **lump):
    return dict(aid=7, etype=kind, trans=[1.0, 2.0, 3.0, 1.0], quat=quat, lump=lump)


def square(size=10.0):
    """A ``roamers.Mesh`` of two triangles on the ground."""
    mesh = roamers.Mesh.__new__(roamers.Mesh)
    mesh.vertices = np.array([(0, 0, 0), (size, 0, 0), (size, 0, size), (0, 0, size)], float)
    mesh.polys, mesh.next = [[0, 1, 2], [0, 2, 3]], [[255, 255, 1], [0, 255, 255]]
    mesh.gap, mesh.count, mesh.flat = np.zeros(2, bool), 2, [(x, z) for x, _y, z in mesh.vertices.tolist()]
    corners = [mesh.vertices[[row[i] for row in mesh.polys]][:, (0, 2)] for i in range(3)]
    mesh._edges = [(p, q - p) for p, q in zip(corners, corners[1:] + corners[:1])]
    ways = [[3, 2], [0, 3]]       # the edge of a triangle that leads to another
    bits = sum(ways[start][end] << 2 * (end + 2 * start) for start in range(2) for end in range(2))
    mesh.routes = bytes([bits])
    return mesh


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ('levels', 'engine'):
            (Path(tmp.name) / name).mkdir()
        (Path(tmp.name) / 'levels/things.gc').write_text(SOURCE, encoding='utf-8')
        self.found = catalogue.Catalogue(tmp.name)

    def test_the_setup_names_the_model_and_the_state_the_clip(self):
        hog, = self.found.looks('hog', 'beach', {})
        self.assertEqual((hog.group, hog.model, hog.clip, hog.runs), ('hog', 'hog-lod0', 'hog-idle', True))
        lamp, = self.found.looks('lamp', 'beach', {})       # not the state for a broken one
        self.assertEqual((lamp.clip, lamp.runs), ('lamp-swing', False))
        self.assertEqual((self.found.zone('hog'), self.found.zone('lamp')), ('enemies', 'objects'))

    def test_a_crate_with_a_scout_fly_is_iron(self):
        self.assertEqual([self.found.looks('crate', '', lump)[0].model for lump in ({}, {'eco-info': [8, 1]})], ['crate-wood-lod0', 'crate-iron-lod0'])

    def test_who_is_not_there_yet_shows_nothing(self):
        self.assertEqual(self.found.looks('sharkey', '', {}), ())
        with self.assertRaises(KeyError):
            self.found.looks('wizard', '', {})

    def test_the_record_of_a_patrol(self):
        info = roamers.Info.read(goal.fields(self.found.records['*hog-nav-enemy-info*']))
        self.assertEqual((info.idle, info.walk, info.speed, info.turn_time, info.aligned), (5, 6, 3.0, 0.5, True))
        self.assertAlmostEqual(info.rotate, 2 * math.pi)


class PlaceTests(unittest.TestCase):
    def test_a_size_in_the_file_does_not_count_except_where_the_type_asks(self):
        np.testing.assert_allclose(objects.placement(actor(scale=[2.0] * 4)), [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
        self.assertAlmostEqual(objects.placement(actor('rounddoor', scale=[2.0] * 4))[0, 0], 2.0)

    def test_what_a_type_does_with_its_place(self):
        half = math.sqrt(0.5)
        out = objects.placement(actor('gnawer', quat=(0.0, half, 0.0, half)))      # its turn is left out
        np.testing.assert_allclose(out[:3, :3], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(out[1, 3], 1.5)
        ground = roamers.Ground([(-9, 0, -9), (9, 0, -9), (0, 0, 20)])
        self.assertAlmostEqual(objects.placement(actor('bully'), lambda: ground)[1, 3], 0.0)

    def test_paths(self):
        straight = objects.Path([(0, 0, 0, 1), (4096, 0, 0, 1), (4096, 4096 * 3, 0, 1)])
        np.testing.assert_allclose(straight.at([0, 0.25, 0.75, 1]), [(0, 0, 0), (0.5, 0, 0), (1, 1.5, 0), (1, 3, 0)])
        self.assertAlmostEqual(straight.length, 4.0, 2)
        points = [(4096.0 * x, 0, 4096.0 * x * x, 1) for x in range(6)]
        curve = objects.Path(points, [0, 0, 0, 0, 1, 2, 3, 3, 3, 3])
        np.testing.assert_allclose(curve.at([0, 1]), [(0, 0, 0), (5, 0, 25)], atol=1e-9)
        # The middle of the middle stretch, from the uniform-end blending functions of a cubic B-spline.
        x, _y, z = curve.at(0.5)
        self.assertAlmostEqual(x, 2.5)
        self.assertGreater(z, 6.25)
        with self.assertRaises(ValueError):
            objects.Path([(0, 0, 0, 1)])

    def test_a_platform_goes_there_and_back_and_slows_at_the_ends(self):
        self.assertEqual([round(objects.eased(p), 6) for p in (0, 0.25, 0.5, 0.75)], [0, 0.5, 1, 0.5])
        self.assertLess(objects.eased(0.02), 0.02)
        self.assertAlmostEqual(objects.eased(0.1), objects.eased(0.9))

    def test_back_and_forth_faces_ahead(self):
        path = objects.Path([(0, 0, 0, 1), (0, 0, 40960, 1)])
        rows = objects.back_and_forth(path, 20.0, 200, 0.0, 1.0)
        np.testing.assert_allclose(rows[50, :, 3], (0, 0, 5), atol=1e-6)
        self.assertGreater(rows[50, 2, 2], 0.99)
        self.assertLess(rows[150, 2, 2], -0.99)


class RoamTests(unittest.TestCase):
    INFO = roamers.Info(0, 1, -1, -1, -1, 3.0, math.radians(720), 0.1, 1.0, False, False, True, 0.0, 0.0, 0.0)

    def test_the_way_over_a_mesh(self):
        mesh = square()
        self.assertEqual((mesh.find(8, 2), mesh.find(2, 8), mesh.find(-1, 5)), (0, 1, None))
        self.assertEqual(mesh.nearest(12, 2)[1:], (10.0, 2.0))
        self.assertEqual(mesh.way(8, 2, 0, (2, 8), 1)[0], (2, 8))
        np.testing.assert_allclose(mesh.heights([(2, 9, 8)], 5.0), [0.0])

    def test_a_patrol_repeats_without_a_jump_and_stays_on_the_mesh(self):
        clip = SimpleNamespace(frames=31, speed=0.5, first=0.0, step=1.0)
        points = [(1.0, 0.0, 1.0), (9.0, 0.0, 2.0), (5.0, 0.0, 9.0), (1.0, 0.0, 1.0)]
        for seed in range(4):
            walker = roamers.Walker(square(), points, (1.0, 0.0, 1.0), 0.0, self.INFO, roamers.Clips({0: clip, 1: clip}), seed)
            way = walker.run(walker.patrol())
            steps = np.linalg.norm(np.diff(np.concatenate([way.places, way.places[:1]]), axis=0), axis=1)
            self.assertLess(steps.max(), 3.0 / roamers.RATE * 1.6)
            self.assertTrue(((way.places[:, (0, 2)] > -0.3) & (way.places[:, (0, 2)] < 10.3)).all())
            self.assertGreaterEqual(way.seconds, roamers.LEAST / roamers.STEPS)
            self.assertLess(abs(math.remainder(way.yaws[0] - way.yaws[-1], 2 * math.pi)), 0.9)
            frames = np.tile(np.eye(4)[:3], (31, 2, 1, 1))
            self.assertEqual(roamers.poses(way, {0: frames, 1: frames}).shape, (len(way.places), 2, 3, 4))


class DrawTests(unittest.TestCase):
    def test_a_bridge_hangs_between_its_ends(self):
        out = objects.hanging(np.array([(-1.0, 2.0), (0.0, 4.0)]), 2.0, 4.0, 6)
        np.testing.assert_allclose(out[2:6, 1:3, 3], [(0, -4), (0, -2), (-1, 0), (0, 2)], atol=1e-12)

    def test_far_or_resting_objects_are_left_out(self):
        ready = jak_draw.Ready.__new__(jak_draw.Ready)
        ready.placed = [(None, ('objects', 'a'), [('x', 2)], ['one']), (None, ('objects', 'b'), [('y', 1)], ['two'])]
        ready.places, ready.starts, ready.sizes = np.array([(0, 0, 90.0), (0, 0, 5), (0, 0, 80)]), np.array([0, 2]), np.array([1.0, 1.0])
        self.assertEqual(ready.in_picture({}), ['one', 'two'])
        self.assertEqual(ready.in_picture({'x': 0}), ['two'])
        self.assertEqual(ready.in_picture({}, {('objects', 'a')}), ['two'])
        self.assertEqual(ready.in_picture({}, smallest=(np.zeros(3), 0.1)), ['one'])      # the nearest of its two counts

    def test_the_same_track_from_different_keys(self):
        motion = Motion(dict(positions=np.zeros((1, 3)), normals=np.zeros((1, 3)), joints=None), 2)
        motion.track_all(np.tile(np.eye(4)[:3], (4, 1, 1)), 30.0, [1, 3])
        self.assertEqual(motion.rows[:, 1].tolist(), [[4, 4, 30, 1], [4, 4, 30, 3]])


@unittest.skipUnless(DATA, 'JAK1_OPENGOAL is not set')
class RealTests(unittest.TestCase):
    def test_a_level(self):
        import queue
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            source, problems = jak_source.JakSource(DATA, tmp), []
            stage = objects.Stage(source, 'misty', lambda *problem: problems.append(problem))
            groups = stage.groups()
            self.assertEqual(problems, [])
            roaming = [a for group in groups for a in group.actors if a.pose]
            self.assertGreater(len(roaming), 20)
            for one in roaming:      # they walk over the ground without a jump, and the last key leads into the first
                places = one.track[0][:, :, 3]
                self.assertLess(np.linalg.norm(np.diff(np.concatenate([places, places[:1]]), axis=0)[:, (0, 2)], axis=1).max(), 1.0)
                found = stage.ground().heights(places, 0.6, 0.6)
                self.assertGreater(np.isfinite(found).mean(), 0.9)
            out = queue.Queue()
            scene.load_level(source, 'levels/misty', out, threading.Event(), objects.ZONES)
            items = list(out.queue)
            done = next(item[1] for item in items if item[0] == 'done')
            self.assertEqual((done['actors']['unresolved'], done['actors']['reasons']), (0, {}))
            self.assertEqual(done['actors']['resolved'], sum(len(group.actors) for group in groups))
            self.assertEqual([item for item in items if item[0] in ('error', 'fatal')], [])


if __name__ == '__main__':
    unittest.main()
