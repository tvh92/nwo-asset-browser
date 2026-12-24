"""The kinds of placed PS2 mobys, and the zones that open switched off."""
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from nwo.games.ps2 import kinds, world
from nwo.games.ps2.source import load_names
from nwo.levels.panel import LevelPanel


class KindTests(unittest.TestCase):
    def test_what_each_game_calls_a_character_or_a_crate(self):
        for game, characters, crates, neither in (
                ('rac1', (0, 573, 866), (13, 500, 1134), (75, 1564, 822)), ('rac2', (2404, 4304, 2506), (500, 1134, 2709), (2487, 4718)),
                ('rac3', (5821, 7005), (500, 6898), (3734, 7238, 6431)), ('rac4', (8353, 9215), (511, 9278), (9233, 9481, 4290))):
            found = kinds.load(game)
            self.assertEqual({found.get(n) for n in characters}, {kinds.CHARACTERS}, game)
            self.assertEqual({found.get(n) for n in crates}, {kinds.CRATES}, game)
            self.assertEqual({found.get(n) for n in neither}, {None}, game)

    def test_only_a_class_without_a_name_is_told_by_its_look(self):
        for game in ('rac2', 'rac3', 'rac4'):
            names = load_names(game)
            for line in (kinds.DATA / f'{game}.kinds').read_text(encoding='utf-8').splitlines():
                if not line.startswith('#'):
                    number = int(line.split('=')[0].split('.')[1])
                    self.assertNotEqual(('moby', number) in names, line.endswith('(look)'), (game, number))

    def test_missions_add_a_zone_for_their_parts_only(self):
        zones = [kinds.zone(kind, mission) for mission in (-1, 3, 12) for kind in (kinds.MOBYS, kinds.CHARACTERS, kinds.CRATES)]
        self.assertEqual(zones, ['mobys', 'characters', 'crates', 'mobys_mission_03', 'characters_missions', 'crates_missions',
                                 'mobys_mission_12', 'characters_missions', 'crates_missions'])
        self.assertEqual([z for z in zones[:6] if kinds.starts_off(z)], ['characters', 'crates', 'characters_missions', 'crates_missions'])
        self.assertTrue(kinds.starts_off(kinds.HIDDEN))


class ColourTests(unittest.TestCase):
    def test_classes_that_set_their_own_colour(self):
        placed = world.Placed(np.array([758, 231, 5]), None, None, np.full((3, 3), 0x20))
        self.assertEqual(world.recoloured(placed, 13).colours[:, 0].tolist(), [0xC0, 0x80, 0x20])
        self.assertEqual(world.recoloured(placed, 6).colours[:, 0].tolist(), [0xC0, 0x20, 0x20])   # 231 is another class there
        self.assertEqual(placed.colours[0, 0], 0x20)


class PanelTests(unittest.TestCase):
    def rows(self, *args):
        shown = {}
        panel = SimpleNamespace(tk=mock.Mock(BooleanVar=lambda value: SimpleNamespace(get=lambda: value)), ttk=mock.Mock(), zone_list=None,
                                view=mock.Mock(set_zone_visible=shown.__setitem__), zone_vars={}, zone_rows={})
        LevelPanel._add_zone_rows(panel, *args)
        return {zone: var.get() for zone, var in panel.zone_vars.items()}, shown

    def test_a_loader_can_let_zones_start_off(self):
        self.assertEqual(self.rows(['l/mobys', 'l/crates'], ['l/crates']), ({'l/mobys': True, 'l/crates': False}, {'l/crates': False}))

    def test_other_loaders_start_with_every_zone(self):
        self.assertEqual(self.rows(['l/a', 'l/b']), ({'l/a': True, 'l/b': True}, {}))


if __name__ == '__main__':
    unittest.main()
