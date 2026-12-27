"""The standalone level viewer's Saved games: which games a remembered folder lists, what is remembered, and the
panel's switch to a game (its level, or the first listed when none is given or the given one is not listed)."""
from types import SimpleNamespace
import unittest

from nwo.games import JAK1, RAC1, RC2016, RCRA
from nwo.levels import viewer
from nwo.levels.panel import LevelPanel


class SavedGamesTests(unittest.TestCase):
    def test_lists_only_games_with_levels_and_prefers_the_viewers_own_memory(self):
        own = {f'game.{RC2016.id}.source': 'C:/own', f'game.{RC2016.id}.level': 'levels/novalis/novalis.level',
               f'game.{RCRA.id}.source': 'C:/rift'}
        browser = {f'game.{RC2016.id}.source': 'C:/browser', f'game.{RAC1.id}.source': 'C:/rac1',
                   f'game.{JAK1.id}.source': 'C:/jak', f'game.{RCRA.id}.source': 'C:/rift'}
        rows = [(game.id, folder, level) for game, folder, level in viewer.saved_games(own, browser)]
        # Rift Apart has no level reader, so its folders are left out; R&C 2016's level comes from the viewer's memory.
        self.assertEqual(rows, [(RC2016.id, 'C:/own', 'levels/novalis/novalis.level'), (RAC1.id, 'C:/rac1', ''),
                                (JAK1.id, 'C:/jak', '')])

    def test_a_level_goes_only_with_the_folder_it_was_remembered_with(self):
        own = {f'game.{RAC1.id}.level': 'levels/x.level'}   # no folder of its own: the level is not carried over
        browser = {f'game.{RAC1.id}.source': 'C:/rac1'}
        self.assertEqual(viewer.saved_games(own, browser)[0][1:], ('C:/rac1', ''))

    def test_remember_game_sets_the_folder_and_the_level_of_one_game(self):
        values = viewer.remember_game({'source': 'C:/a', 'level': 'l'}, JAK1, 'C:/jak', 'levels/x.level')
        self.assertEqual(values, {'source': 'C:/a', 'level': 'l', f'game.{JAK1.id}.source': 'C:/jak',
                                  f'game.{JAK1.id}.level': 'levels/x.level'})


def stub_panel(listed=None):
    """A LevelPanel without Tk or GL: the methods the switch uses are recorded instead of run."""
    panel = LevelPanel.__new__(LevelPanel)
    panel.source_root = lambda: 'C:/game'
    panel.listed_root, panel.levels, panel.loaded_level, panel.progress = listed, [], None, {}
    panel.open_pending, panel.generation = None, 0
    import threading
    panel.cancel = threading.Event()
    panel.calls, panel.shown = [], []
    panel.list_levels = lambda: (panel.calls.append('list'), setattr(panel, 'listed_root', 'C:/game'))
    panel.load = lambda: panel.calls.append('load')
    panel._clear_zones = lambda: panel.calls.append('clear')
    panel._fill_level_list = lambda levels: panel.shown.append(list(levels))
    panel._use_world = lambda world: None
    panel.view = SimpleNamespace(clear=lambda message: panel.calls.append(('view', message)))
    panel.level_var = SimpleNamespace(set=lambda value: setattr(panel, 'level', value))
    panel.status_var = SimpleNamespace(set=lambda text: None)
    return panel


LISTED = ['levels/a.level', 'levels/b.level']


class OpenGameTests(unittest.TestCase):
    def test_the_chosen_level_loads_once_the_list_arrives(self):
        panel = stub_panel()
        panel.open_game('levels/b.level')
        self.assertEqual(panel.calls, ['list'])
        panel._handle(('levels', LISTED, 'C:/game'))
        self.assertEqual((panel.level, panel.calls), ('levels/b.level', ['list', 'load']))
        self.assertIsNone(panel.open_pending)

    def test_without_a_level_or_when_it_is_not_listed_the_first_level_loads(self):
        for wanted in (None, 'levels/gone.level'):
            panel = stub_panel()
            panel.open_game(wanted)
            panel._handle(('levels', LISTED, 'C:/game'))
            self.assertEqual(panel.level, 'levels/a.level')
            self.assertEqual(panel.calls.count('load'), 1)

    def test_an_empty_list_loads_nothing(self):
        panel = stub_panel()
        panel.open_game(None)
        panel._handle(('levels', [], 'C:/game'))
        self.assertEqual(panel.calls, ['list'])
        self.assertIsNone(panel.open_pending)

    def test_a_failed_list_drops_the_pending_level(self):
        panel = stub_panel()
        panel.open_game(None)
        panel._handle(('list_error', 'boom', 'C:/game'))
        panel._handle(('levels', LISTED, 'C:/game'))   # a later list must not load a level by itself
        self.assertEqual(panel.calls, ['list'])

    def test_switching_from_another_game_clears_the_old_level_first(self):
        panel = stub_panel(listed='C:/old')
        panel.loaded_level = 'levels/old.level'
        panel.open_game('levels/b.level')
        self.assertIsNone(panel.loaded_level)
        self.assertEqual(panel.calls[:2], ['clear', ('view', 'Choose a level from the list.')])
        self.assertEqual(panel.calls[-1], 'list')


if __name__ == '__main__':
    unittest.main()
