import io
from pathlib import Path
import queue
import tempfile
from types import SimpleNamespace
import unittest

from nwo.levels.panel import LevelPanel
from nwo.levels.screenshots import SIZE, encode, level_title, next_screenshot, save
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
            (Path(folder) / "Novalis screen 11.webp").touch()
            self.assertEqual(next_screenshot(folder, "levels/01_Novalis", {Path(folder) / "Novalis screen 12.png"}).name, "Novalis screen 13.png")
            self.assertEqual(next_screenshot(Path(folder) / "missing", "levels/01_Novalis").name, "Novalis screen 1.png")


class FileTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            self.skipTest("needs Pillow and NumPy")
        self.Image = Image
        ramp = np.add.outer(np.arange(90) * 3, np.arange(160)) % 256
        noise = np.random.default_rng(1).integers(0, 24, (90, 160, 3))
        self.pixels = ((ramp[..., None] + noise) % 256).astype(np.uint8)
        self.image = Image.fromarray(self.pixels)

    def opened(self, data):
        return self.Image.open(io.BytesIO(data)).convert("RGB")

    def test_png_then_lossless_webp_then_smaller(self):
        png, suffix, size = encode(self.image)
        self.assertEqual((suffix, size, self.opened(png).tobytes()), (".png", (160, 90), self.pixels.tobytes()))
        webp, suffix, size = encode(self.image, limit=len(png))   # the limit itself is too large
        self.assertEqual((suffix, size, self.opened(webp).tobytes()), (".webp", (160, 90), self.pixels.tobytes()))
        small, suffix, size = encode(self.image, limit=len(webp) // 2)
        self.assertLess(len(small), len(webp) // 2)
        self.assertEqual((suffix, self.opened(small).size), (".webp", size))
        self.assertLess(size[0], 160)

    def test_save_turns_the_rows_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "Novalis 1.5 screen 1.png"
            saved, count, size = save(self.pixels[::-1].tobytes(), (160, 90), path)
            self.assertEqual((saved, count, size), (path, path.stat().st_size, (160, 90)))
            self.assertEqual(self.opened(path.read_bytes()).tobytes(), self.pixels.tobytes())
            with self.assertRaises(FileExistsError):
                save(self.pixels.tobytes(), (160, 90), path)


class PanelTests(unittest.TestCase):
    def panel(self, folder, level="levels/novalis/novalis.level"):
        panel = object.__new__(LevelPanel)
        self.outlined, self.jobs = [], []

        def capture(width, height):
            self.outlined.append((width, height, panel.view.selected))
            return bytes(width * height * 3)
        panel.view = SimpleNamespace(selected="a.model", capture_image=capture)
        panel.view.select = lambda path: setattr(panel.view, "selected", path)
        panel.output_root, panel.loaded_level, panel.progress = (lambda: folder), level, dict(models=3)
        panel.picked_var = SimpleNamespace(set=lambda text: setattr(self, "note", text))
        panel.screenshots_pending, panel.events = set(), queue.Queue()
        panel.frame = SimpleNamespace(update_idletasks=lambda: None)
        panel.screenshot_worker = SimpleNamespace(submit=self.jobs.append)
        return panel

    def finish(self, panel):
        for job in self.jobs:
            job()
            panel._handle(panel.events.get_nowait()[1])
        self.jobs.clear()

    def test_saves_4k_in_order_without_the_outline(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("needs Pillow")
        with tempfile.TemporaryDirectory() as folder:
            panel = self.panel(str(Path(folder) / "new"))
            names = ["Novalis screen 1.png", "Novalis screen 2.png"]   # the second while the first is still being written
            self.assertEqual([panel.screenshot().name for _ in range(2)], names)
            self.finish(panel)
            self.assertEqual(sorted(p.name for p in (Path(folder) / "new").iterdir()), names)
            self.assertEqual((self.outlined, panel.view.selected), ([(*SIZE, None)] * 2, "a.model"))
            self.assertIn("Novalis screen 2.png", self.note)
            self.assertIn("3840 x 2160", self.note)
            self.assertFalse(panel.screenshots_pending)

    def test_says_why_nothing_was_saved(self):
        self.assertIsNone(self.panel(None).screenshot())
        self.assertIn("output folder", self.note)
        self.assertIsNone(self.panel("unused", level=None).screenshot())
        self.assertIn("load a level", self.note)
        panel = self.panel("unused")
        panel.view.capture_image = lambda *_size: 1 / 0
        self.assertIsNone(panel.screenshot())
        self.assertIn("failed", self.note)
        self.assertEqual((panel.view.selected, panel.screenshots_pending), ("a.model", set()))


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
