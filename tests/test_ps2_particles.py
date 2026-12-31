"""The hand-written particles and point lights of Ratchet & Clank on built data, and what the levels of the real disc give them.

The real-disc tests read RAC1_ISO and skip without it.
"""
import collections
import math
import os
import types
import unittest
from pathlib import Path

import numpy as np

from nwo.games.ps2 import attacks, effects, glows, lights, liquids, particles, spawned
from nwo.levels import live_effects

ISO = os.environ.get('RAC1_ISO', '')
AHEAD = np.array([1.0, 0, 0])


class Steady(particles.Emitter):
    """Gives ``count`` particles that stay in place a tick at each place in reach."""
    reach = 50.0

    def __init__(self, places, count=1, life=20):
        super().__init__(places)
        self.count, self.life, self.asked = count, life, []

    def tick(self, e, on):
        self.asked.append(len(on))
        n = len(on) * self.count
        e.make(59, n, colour=0x80FFFFFF, life=self.life, size=particles.UNIT, position=np.repeat(self.places[on], self.count, 0), far=64)


class EngineTests(unittest.TestCase):
    def engine(self, *emitters):
        return particles.Particles(list(emitters), lambda _kind: [7])

    def test_a_timer_fires_at_one_and_rests_at_nought(self):
        values = np.array([3, 1, 0], np.int16)
        self.assertEqual(particles.timer(values).tolist(), [False, True, True])
        self.assertEqual(values.tolist(), [2, 0, 0])

    def test_only_places_in_reach_give(self):
        emitter = Steady([[0, 0, 0], [500, 0, 0]])
        self.engine(emitter).step(1, (0, 0, 0), AHEAD)
        self.assertEqual(set(emitter.asked), {1})

    def test_the_first_step_fills_the_level_and_later_ones_do_not(self):
        emitter = Steady([[0, 0, 0]])
        engine = self.engine(emitter)
        engine.step(1, (0, 0, 0), AHEAD)
        self.assertEqual(len(emitter.asked), particles.WARM_UP)
        engine.step(2, (1, 0, 0), AHEAD)
        self.assertEqual(len(emitter.asked), particles.WARM_UP + 2)

    def test_particles_end(self):
        engine = self.engine(Steady([[0, 0, 0]], life=20))
        engine.step(1, (0, 0, 0), AHEAD)
        self.assertLessEqual(len(engine), 21)
        self.assertGreater(len(engine), 15)

    def test_a_flame_stops_at_a_wall(self):
        grid = types.SimpleNamespace(around=lambda _low, _high: np.array([[(1, -9, -9), (1, 9, -9), (1, 0, 20)]], float))
        engine = particles.Particles([], lambda _kind: [7])
        engine.collision, engine.eye = grid, np.zeros(3)
        particles.flames(engine, np.zeros((2, 3)), np.array([(0.3, 0, 0), (-0.3, 0, 0)]), 0x40, 18)
        engine.step(6, engine.eye, AHEAD)
        stopped, free = engine.living[40].position[:, 0]
        self.assertTrue(0.85 < stopped < 0.95)                         # 0.055 before it, and crawling back
        self.assertLess(free, -1.7)

    def test_a_cloud_of_fire_sets_off_more_and_ends(self):
        engine = particles.Particles([], lambda _kind: [7])
        engine.eye = np.array([90.0, 0, 0])
        particles.blazes(engine, np.zeros((1, 3)), np.zeros(3), particles.HOT[0], particles.BURNT[0], 20, 1200000, 9 / 60)
        counts = []
        for _ in range(200):
            engine.step(1, engine.eye, AHEAD)
            counts.append(len(engine))
        self.assertEqual((counts[0], max(counts), counts[-1]), (1, 31, 0))       # one, its five and their five each

    def test_an_explosion_has_less_near_the_camera(self):
        for away, clouds in ((30.0, 6), (5.0, 4), (1.0, 0)):
            engine = particles.Particles([], lambda _kind: [7])
            engine.eye = np.array([away, 0, 0])
            particles.explosion(engine, np.zeros(3), 3, 3, 5)
            self.assertEqual([sum(map(len, engine.new.get(kind, []))) for kind in (15, 11, 8)], [3, clouds, 5])

    def test_too_many_shorten_the_reach(self):
        engine = self.engine(Steady([[k / 4, 0, 0] for k in range(200)], count=5, life=30))
        engine.step(400, (0, 0, 0), AHEAD)
        self.assertLess(engine.share, 1.0)
        self.assertLessEqual(len(engine), particles.MOST)

    def test_a_frame_has_what_is_drawn(self):
        engine = self.engine(Steady([[1, 2, 3]]))
        engine.step(1, (0, 0, 0), AHEAD)
        found = engine.frame((0, 0, 0), AHEAD)['particles']
        self.assertEqual({len(v) for v in found.values()}, {len(engine)})
        self.assertEqual(set(found['texture'].tolist()), {7})
        self.assertEqual(set(found['far'].tolist()), {64.0})
        self.assertTrue(np.allclose(found['position'], [2, 3, 1]))   # the viewer's axes, Y up


class ShipTests(unittest.TestCase):
    """What moves trails its particles from where it is at each tick."""

    def engine(self, where):
        numbers = (0.75, 0.5, 1.5, 20, 10, 7, 0.5, 0.3, 0.8, 1.0, 1.7, 0x600080FF, 0x6020A0C0, 0x20802040, 0x20601020)
        ship = particles.Trails(1, where, [[-2.0, 0, 0]], numbers, 288)
        return particles.Particles([ship], lambda _kind: [7])

    def test_a_ship_leaves_a_row_of_sparks(self):
        engine = self.engine(lambda tick: (np.array([[tick * 0.5, 0, 0]]), np.eye(3)[None]))
        engine.clock = 1000
        engine.step(1, (500, 0, 0), AHEAD)
        x = engine.frame(None, None)['particles']['position'][:, 2]   # the viewer's third axis is the game's first
        self.assertGreater(len(x), 10)
        self.assertAlmostEqual(x.max(), 1001 * 0.5 - 2, delta=0.5)
        self.assertGreater(x.max() - x.min(), 5)

    def test_a_ship_that_is_away_or_starts_anew_gives_nothing(self):
        away = self.engine(lambda _tick: (np.full((1, 3), np.nan), np.eye(3)[None]))
        away.step(5, (0, 0, 0), AHEAD)
        self.assertEqual(len(away), 0)
        jumping = self.engine(lambda tick: (np.array([[100.0 * (tick % 2), 0, 0]]), np.eye(3)[None]))
        jumping.step(5, (0, 0, 0), AHEAD)
        self.assertEqual(len(jumping), 0)

    def test_hidden_classes_give_nothing(self):
        steady = Steady([[0, 0, 0]])
        steady.number = 1134
        engine = particles.Particles([steady], lambda _kind: [7])
        engine.hidden = frozenset({1134})
        engine.step(1, (0, 0, 0), AHEAD)
        self.assertEqual(len(engine), 0)


class LightTests(unittest.TestCase):
    def flicker(self, box=None):
        return lights.Flicker(np.zeros(3), np.array([[1.0, 0, 0], [0, 1.0, 0]]), (5, 9), 40.0, 15.0, 0.0, box, np.random.default_rng(1))

    def test_a_flicker_stays_between_its_colours_and_moves_smoothly(self):
        light = self.flicker()
        colours = np.array([light.tick(np.zeros(3))[2] for _ in range(300)])
        self.assertTrue(np.allclose(colours.sum(1), 1))
        self.assertLess(colours.min(), 0.05)
        self.assertLess(np.abs(np.diff(colours, axis=0)).max(), 0.4)

    def test_a_flicker_fades_in_the_last_quarter_of_its_reach(self):
        self.assertAlmostEqual(self.flicker().tick(np.array([35.0, 0, 0]))[2].sum(), 0.5)
        self.assertAlmostEqual(self.flicker().tick(np.array([20.0, 0, 90.0]))[2].sum(), 1.0)   # height does not count
        self.assertIsNone(self.flicker().tick(np.array([40.0, 0, 0])))

    def test_a_flicker_needs_its_box(self):
        box = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0], [0, 0, 0]])
        self.assertIsNotNone(self.flicker(box).tick(np.array([1.9, 0, 0])))
        self.assertIsNone(self.flicker(box).tick(np.array([2.1, 0, 0])))

    def test_a_runner_rests_at_the_end_of_its_wire(self):
        made = lights.Lights([lights.Runner(spawned.Wire(np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])))])
        places = []
        for tick in range(1, 301):
            made.level_time = tick * effects.TICK
            made.step(1, None, None)
            places.append(made.lit[0][0] if made.lit else None)
        self.assertIsNone(places[0])
        self.assertAlmostEqual(places[12][0], 1.0)
        self.assertEqual(sum(place is None for place in places[1:160]), spawned.Wire.REST)

    def test_eight_lights_circle_a_nanotech_ball(self):
        orbits = particles.Orbits([dict(position=(1.0, 2, 3), rotation=(0, 0, 0.5)), dict(position=(9.0, 9, 9), rotation=(0, 0, 0))])
        on = np.arange(2)
        for tick in (0, 17):
            spots = orbits.spots(tick, on)
            self.assertEqual(spots.shape, (2, 8, 3))
            middles = orbits.places + [0, 0, 0.5] + (np.sin(orbits.phases + tick * glows.Balls.SWING) * glows.Balls.BOB)[:, None] * [0, 0, 1]
            self.assertTrue(np.allclose(np.linalg.norm(spots - middles[:, None], axis=2), orbits.RADIUS))
        self.assertFalse(np.allclose(orbits.spots(0, on), orbits.spots(17, on)))

    def test_balls_and_their_glows_go_together(self):
        wire = spawned.Wire(np.array([[0.0, 0, 0], [3, 0, 0], [6, 0, 0], [6, 3, 0]]))
        group, engine = spawned.Balls([wire]), particles.Particles([particles.Glowing([wire])], lambda _kind: [7])
        engine.eye = np.zeros(3)
        for tick in range(1, 140):
            engine.step(1, (0, 0, 0), AHEAD)
        matrices = group.at(tick * effects.TICK, None)[0]
        balls = matrices[np.abs(matrices[:, :3]).sum((1, 2)) > 0, 3]
        glows_ = engine.frame(None, None)['particles']['position'][:, np.argsort(effects._ORDER)]
        self.assertGreater(len(balls), 5)
        self.assertTrue(all(np.linalg.norm(glows_ - ball, axis=1).min() < 1e-3 for ball in balls))

    def test_the_viewer_keeps_the_eight_nearest(self):
        effects = live_effects.Effects.__new__(live_effects.Effects)
        own = types.SimpleNamespace(lights=lambda: [((float(k), 0.0, 0.0), 1.0, (1, 1, 1), 0.0) for k in range(12)])
        effects.made, effects.frames, effects.looped = [own], [], False
        view = types.SimpleNamespace(_eye=(11.0, 0.0, 0.0), _hidden_zones=set())
        self.assertEqual(sorted(light[0][0] for light in effects.lights(view)), [float(k) for k in range(4, 12)])


@unittest.skipUnless(ISO and Path(ISO).exists(), 'RAC1_ISO is not set')
class DiscTests(unittest.TestCase):
    def level(self, number):
        from nwo.games.ps2 import disc, level
        return level.Level(disc.Disc(ISO), number)

    def test_the_emitters_of_some_levels(self):
        for number, names in ((0, {'Smoke', 'Sparkling'}), (15, {'Sparkling'}), (2, {'Vents', 'Rays'}), (6, {'Cables', 'Gas', 'Rays'}), (8, {'Burning', 'Foam', 'Directed'}), (14, {'Beams', 'Crackles'}),
                              (5, {'Boards'}), (11, {'Drippings'}), (13, {'Towers'}), (16, {'Boards'}), (10, {'Torches', 'Directed', 'Points', 'Drops', 'Scanners', 'Rays'}),
                              (12, {'Snow', 'Rays'})):
            with self.subTest(level=number):
                engine, = particles.made(self.level(number))
                self.assertLessEqual(names, {type(emitter).__name__ for emitter in engine.emitters})

    def test_the_lights_of_the_fleets_beams_run_from_their_ends_and_fade(self):
        engine, = particles.made(self.level(17))
        engine.emitters = [emitter for emitter in engine.emitters if isinstance(emitter, particles.Running)]
        beams, engine.now, engine.random = engine.emitters[0], 0, np.random.default_rng(1)
        beams.tick(engine, np.array([0]))
        rows = particles.Rows(np.concatenate(engine.new[79]))
        self.assertEqual(len(rows.w), beams.MANY + 1)
        starts, ends = beams.beams.reaches(0)
        way = starts[0] - ends[0]
        share = (rows.position - ends[0]) @ way / (way @ way)
        self.assertTrue(((share > -0.001) & (share < 0.901)).all())
        before = rows.colour >> 24
        particles.running(rows, engine)
        self.assertTrue(((rows.colour >> 24) < before).all())

    def test_the_sparks_of_a_beam_start_on_it(self):
        level = self.level(14)
        engine, = particles.made(level)
        engine.emitters = [emitter for emitter in engine.emitters if isinstance(emitter, particles.Beams)]
        engine.eye = engine.emitters[0].places[0]                       # so that no ticks before the first are made
        engine.step(1, engine.eye, AHEAD)                               # they all strike at this one
        spots = engine.frame(None, None)['particles']['position'][:, np.argsort(effects._ORDER)]
        drawn = glows.bolts(glows.Reader(level, lambda _number: 'a'))[0x301FA8][0]
        points = np.concatenate([drawn.strikes.at(k, 1)[0]['points'] for k in range(24)])
        self.assertEqual(len(spots) % 6, 0)
        self.assertLess(np.linalg.norm(spots[:, None] - points, axis=2).min(1).max(), 0.05)
        rests = np.mean([drawn.strikes.at(0, tick) is None for tick in range(9000)])
        self.assertTrue(0.1 < rests < 0.3)                              # strikes start for 60 ticks of 90, and last 10 to 40

    def test_gaspars_impacts_and_quartus_bursts(self):
        engine, = particles.made(self.level(9))
        impacts, = [emitter for emitter in engine.emitters if isinstance(emitter, particles.Impacts)]
        when, fall = next((began * 60 + fall.end, fall) for _row, began, fall, _size in impacts.asteroids.flights(20.0) if fall.struck)
        engine.eye, given = fall.at(fall.end) + (50, 0, 0), []
        for engine.now in range(math.ceil(when) - 1, math.ceil(when) + 1):
            impacts.tick(engine, [0])
            given.append(sum(map(len, engine.new.get(11, []))))
        self.assertGreaterEqual(given[1] - given[0], 8)
        engine, = particles.made(self.level(15))
        bursts, = [emitter for emitter in engine.emitters if isinstance(emitter, particles.Bursts)]
        engine.eye, times = bursts.places[0] + (30, 0, 0), []
        for engine.now in range(700):
            bursts.tick(engine, [0, 1])
            times += [engine.now] if engine.new else []
            engine.new = {}
        self.assertEqual(times, [269, 388, 479, 598, 689])                       # the game's: 270, 388, 479, 599, 689

    def test_the_lightning_and_its_sparks_are_one(self):
        level = self.level(14)
        sparks, = [emitter for emitter in particles.made(level)[0].emitters if isinstance(emitter, particles.Crackles)]
        arc, = glows.lightning(glows.Reader(level, lambda number: number))[0x2EDC18]
        self.assertIs(sparks.arc, arc)
        self.assertEqual(arc.textures, (0x2D, 0x2C))
        engine = self.engine_of(sparks)
        eye, ends = arc.path[0] - (60, 0, 0), []
        for _ in range(400):
            arc.step(1, eye, AHEAD)
            hits = list(arc.hits)
            sparks.tick(engine, [0])
            made = engine.new.pop(53, [])
            self.assertEqual(sum(map(len, made)), 6 * len(hits))
            for hit in hits:
                ends.append(np.linalg.norm(np.concatenate([particles.Rows(rows).position for rows in made]) - hit, axis=1).max())
        self.assertTrue(ends)
        self.assertLess(max(ends), 1.0)

    def test_what_drips_from_the_tankers_splashes(self):
        level = self.level(11)
        splashes, = [emitter for emitter in particles.made(level)[0].emitters if isinstance(emitter, particles.Drippings)]
        drips, = spawned.drips(glows.Reader(level, lambda _number: 'a'))
        self.assertIs(splashes.drips, drips)
        engine, eye = self.engine_of(splashes), np.array([480.0, 690, 235])
        for tick in range(600):
            drips.at(tick / 60, eye)
            splashes.tick(engine, [0])
            self.assertFalse(drips.news)
        self.assertLessEqual({2, 34, 35, 46}, set(engine.new))
        rings = particles.Rows(np.concatenate(engine.new[46]))
        self.assertLess(np.abs(rings.position[:, 2] - drips.sea - 0.05).max(), 0.001)

    def test_the_bombs_of_novalis(self):
        level = self.level(1)
        reader = glows.Reader(level, lambda _number: 'a')
        bombs, = attacks.bombs(reader)
        (_n, first, aim), = bombs.shots(150)
        self.assertLessEqual(abs(first.began - 141), 1)              # as in the running level, and there in 64 ticks
        self.assertEqual(first.end - first.began, 64)
        self.assertLess(np.abs(aim - (144.58, 337.82, 39.88)).max(), 0.01)
        self.assertLess(np.abs(first.step - (-0.287, 2.615, -0.438)).max(), 0.02)
        self.assertLess(np.linalg.norm(first.place + first.step * (first.end - first.began + 1) - aim), bombs.SPEED * 1.5)
        self.assertEqual(bombs.shots(150 + bombs.course.lap)[0][0], 4)              # a lap later the same point again
        flying, = [group for group in spawned.made(level, reader)[0] if group.number == 686]
        self.assertEqual(flying.at(150 / 60, np.zeros(3))[1].sum(), 1)
        self.assertEqual(flying.at((first.end + 5) / 60, np.zeros(3))[1].sum(), 0)
        fire, = [emitter for emitter in particles.made(level)[0].emitters if isinstance(emitter, particles.Bombing)]
        engine = self.engine_of(fire)
        engine.eye = aim + (0, -60, 20)
        for engine.now in range(first.began, first.end + 1):
            fire.tick(engine, [0])
        self.assertEqual({kind: sum(map(len, rows)) for kind, rows in engine.new.items()}, {4: 8 * 65, 59: 2 * 64, 11: 10, 8: 5, 15: 40})

    def test_the_numbers_in_orxons_locks(self):
        numbers, = [emitter for emitter in particles.made(self.level(10))[0].emitters if isinstance(emitter, particles.Numbers)]
        self.assertEqual([[digit for digit, _aside in row] for row in numbers.digits], [[3], [6], [6], [6], [1, 0]])
        engine = particles.Particles([numbers], lambda _kind: list(range(12)))
        engine.eye, engine.new = numbers.places[4] + (0, 0, 10), {}
        numbers.tick(engine, None)
        made = particles.Rows(np.concatenate(engine.new[41]))
        self.assertEqual(made.b[:, 2].tolist(), [3, 2])
        self.assertLess(np.abs(made.position[:, :2] - ((269.974, 194.5), (269.424, 194.5))).max(), 0.001)      # as in the running level

    def test_what_drips_into_the_pools_of_novalis(self):
        level = self.level(1)
        reader = glows.Reader(level, lambda _number: 'a')
        pools, = spawned.pools(reader)
        drop, ring = spawned.dripping(reader)
        falls = spawned.shared(level, 'falls', None)
        eye, sizes = pools.boxes[0][3], []
        self.assertEqual(drop.at(0.0, eye)[1].sum(), 0)
        for tick in range(1, 100):
            drop.at(tick / 60, eye)
            sizes.append(ring.at(tick / 60, eye)[1][0])
        self.assertEqual(len(falls), 1)                              # one drop met the water and left a ring for 37 ticks
        self.assertAlmostEqual(max(sizes), 0x70 / 128)
        self.assertEqual(np.count_nonzero(sizes), 37)
        pooling, = [emitter for emitter in particles.made(level)[0].emitters if isinstance(emitter, particles.Pooling)]
        engine = self.engine_of(pooling)
        engine.now = 100
        pooling.tick(engine, [0])
        self.assertEqual(sum(map(len, engine.new[35])), 16)
        drop.at(100 / 60, pools.boxes[5][3])                         # the foam of the other pool shows from its own box
        engine.eye = pooling.places[0] + (0, 0, 10)
        for engine.now in range(101, 161):
            pooling.tick(engine, [0])
        self.assertEqual(len(engine.new[57]), 60)
        self.assertIn(56, engine.new)

    def test_the_rockets_of_batalia(self):
        level = self.level(8)
        reader = glows.Reader(level, lambda _number: 'a')
        rockets, = attacks.rockets(reader)
        found = {(lane, number): (tick - since, places) for tick in range(0, 3000, 100) for lane, number, since, places, _turns in rockets.flights(tick)}
        self.assertEqual({lane for lane, _number in found}, {0, 1, 2, 3})
        for (lane, number), (began, places) in found.items():
            before = found[lane, number - 1][0] if number else 0
            self.assertTrue(299 <= began - before <= 600)
            self.assertLess(np.abs(np.linalg.norm(np.diff(places, axis=0), axis=1) - 1 / 3).max(), 1e-6)
            self.assertTrue((places[-1] < 5).any() or (places[-1] > 500).any() or len(places) == rockets.MOST)
        raid, = attacks.raids(reader)
        self.assertEqual(raid.end, 123)                              # as in the running level, and the places at two ticks
        for tick, place in ((15, (175.56, 159.54, 48.75)), (105, (173.1, 195.32, 39.26))):
            self.assertLess(np.linalg.norm(raid.rocket(tick)[3] - place), 0.6)
        self.assertIsNone(raid.rocket(130))
        groups, _notes = spawned.made(level, reader)
        pieces = [group for group in groups if group.number in (782, 783)]
        for clock, count in ((1.0, 0), (2.2, 30), (5.0, 0)):
            self.assertEqual(sum((group.at(clock, np.zeros(3))[1] > 0).sum() for group in pieces), count)

    def test_the_ceilings_of_novalis_crumble_where_one_stands(self):
        rubble, = attacks.rubble(glows.Reader(self.level(1), lambda _number: 'a'))
        boxes, place = rubble.vents[3]
        end = rubble.bombs.shots(150)[0][1].end
        for eye, expected in ((place + (0, 0, 500), False), (boxes[0][3], True)):
            rubble.tick, rubble.news = end - 1, collections.deque()
            for tick in range(end, end + 60):
                rubble.step(tick / 60, eye)
            self.assertEqual(any(row[0] == 'dust' for row in rubble.news), expected)

    def engine_of(self, *emitters):
        engine = particles.Particles(list(emitters), lambda _kind: [7])
        engine.eye, engine.new = np.zeros(3), {}
        return engine

    def test_ships_trail_once_they_move(self):
        still = lambda count: lambda tick: (np.tile([100.0 + tick * 0.3, 100, 100], (count, 1)), np.tile(np.eye(3), (count, 1, 1)))
        for number, counts in ((1, {660: 10}), (2, {1212: 6, 1213: 6}), (3, {116: 35}), (8, {438: 25}), (10, {1973: 5}), (16, {1667: 18, 1669: 18, 1671: 18})):
            with self.subTest(level=number):
                level = self.level(number)
                engine, = particles.made(level, {name: still(count) for name, count in counts.items()})
                engine.emitters = [emitter for emitter in engine.emitters if isinstance(emitter, particles.Flying)]
                self.assertEqual({emitter.number for emitter in engine.emitters}, set(counts))
                engine.step(1, (100, 100, 100), AHEAD)
                self.assertGreater(len(engine), 50)

    def test_orxon_runs_within_its_limits(self):
        engine, = particles.made(self.level(10))
        engine.step(300, engine.emitters[0].places[0], AHEAD)
        found = engine.frame(None, None)['particles']
        self.assertGreater(len(engine), 100)
        self.assertLess(len(engine), particles.LIMIT)
        self.assertTrue(np.isfinite(found['position']).all() and np.isfinite(found['size']).all())
        self.assertLess(found['size'].max(), 100)

    def test_the_recording_leaves_them_out(self):
        for number in (0, 1, 5, 6, 10, 11, 13, 14, 16):
            with self.subTest(level=number):
                level = self.level(number)
                self.assertTrue(liquids.drawn_here(level))
                self.assertTrue(particles.drawn(level))
        self.assertEqual(lights.drawn(self.level(6)), lights.MADE[6])

    def test_the_lights_of_the_levels(self):
        for number, kinds in ((0, []), (1, ['Flicker']), (8, ['Flashes'] * 6), (6, ['Flicker'] * 4), (10, ['Runner'] * 2), (15, ['Shocks', 'Flashes', 'Flashes']), (17, ['Shocks'])):
            with self.subTest(level=number):
                made = lights.made(self.level(number))
                self.assertEqual([type(source).__name__ for effect in made for source in effect.sources], kinds)


if __name__ == '__main__':
    unittest.main()
