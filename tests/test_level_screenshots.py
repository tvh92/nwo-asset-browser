from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from nwo.levels.panel import LevelPanel
from nwo.levels.screenshots import level_title, next_screenshot
from nwo.levels.viewport import LevelViewport


class NameTests(unittest.TestCase):
    def test_titles(self):
        for path, title in {"levels/novalis/novalis.level": "Novalis", "levels/deplanetizer_exterior/deplanetizer_exterior.level": "Deplanetizer Exterior",
                            "levels/06_Nebula_G34": "Nebula G34", "levels/16_Kalebo_III": "Kalebo III", "levels/15": "Level 15",
                            "levels/level03_airboard_race": "Level03 Airboard Race", "levels\\x\\art.zone": "Art"}.items():
            self.assertEqual(level_title(path), title)

    def test_numbers_follow_the_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            name = lambda: next_screenshot(folder, "levels/novalis/novalis.level").name
            self.assertEqual(name(), "Novalis screen 1.png")
            for other in ("Aridia screen 7.png", "Novalis screen 9.jpg", "Novalis screen x.png", "My Novalis screen 8.png"):
                (Path(folder) / other).touch()
            self.assertEqual(name(), "Novalis screen 1.png")
            for number in (1, 2, 10):
                (Path(folder) / f"Novalis screen {number}.png").touch()
            self.assertEqual(name(), "Novalis screen 11.png")   # by number, not by text, and past the gap
            self.assertEqual(next_screenshot(Path(folder) / "missing", "levels/01_Novalis").name, "Novalis screen 1.png")


class PanelTests(unittest.TestCase):
    def panel(self, folder, level="levels/novalis/novalis.level"):
        panel = object.__new__(LevelPanel)
        self.outlined = []

        def capture(path):
            self.outlined.append(panel.view.selected)
            Path(path).write_bytes(b"png")
            return True
        panel.view = SimpleNamespace(selected="a.model", capture_png=capture)
        panel.view.select = lambda path: setattr(panel.view, "selected", path)
        panel.output_root, panel.loaded_level, panel.progress = (lambda: folder), level, dict(models=3)
        panel.picked_var = SimpleNamespace(set=lambda text: setattr(self, "note", text))
        return panel

    def test_saves_in_order_without_the_outline(self):
        with tempfile.TemporaryDirectory() as folder:
            panel = self.panel(str(Path(folder) / "new"))
            self.assertEqual([panel.screenshot().name for _ in range(2)], ["Novalis screen 1.png", "Novalis screen 2.png"])
            self.assertEqual((self.outlined, panel.view.selected), ([None, None], "a.model"))
            self.assertIn("Novalis screen 2.png", self.note)

    def test_says_why_nothing_was_saved(self):
        self.assertIsNone(self.panel(None).screenshot())
        self.assertIn("output folder", self.note)
        self.assertIsNone(self.panel("unused", level=None).screenshot())
        self.assertIn("load a level", self.note)


class KeyTests(unittest.TestCase):
    def test_a_held_key_takes_one_picture(self):
        view, shots = object.__new__(LevelViewport), []
        view._keys, view._release_pending, view.on_screenshot = set(), {}, lambda: shots.append(1)
        press = SimpleNamespace(keysym="F12", state=0)
        for _ in range(3):
            self.assertEqual(LevelViewport._key_down(view, press), "break")
        self.assertEqual(len(shots), 1)
        view._keys.discard("f12")   # what _key_up does
        LevelViewport._key_down(view, press)
        self.assertEqual(len(shots), 2)


if __name__ == "__main__":
    unittest.main()
