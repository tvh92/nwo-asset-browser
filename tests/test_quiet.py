"""The launcher that keeps the windows of captures and GUI checks off the user's desktop (nwo.quiet)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
WINDOW = """
import ctypes, sys, tkinter
root = tkinter.Tk(); root.update()
user, name = ctypes.WinDLL('user32'), ctypes.create_unicode_buffer(64)
user.GetThreadDesktop.restype = ctypes.c_void_p
desktop = ctypes.c_void_p(user.GetThreadDesktop(ctypes.windll.kernel32.GetCurrentThreadId()))
user.GetUserObjectInformationW(desktop, 2, name, 128, None)
print(name.value, root.winfo_viewable(), sys.argv[1])
sys.exit(3)
"""


@unittest.skipUnless(os.name == 'nt', 'Windows desktops')
class QuietTests(unittest.TestCase):
    def test_windows_open_on_the_invisible_desktop(self):
        done = subprocess.run([sys.executable, '-m', 'nwo.quiet', '-c', WINDOW, 'two words'], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual((done.stdout.strip(), done.returncode), ('nwo-quiet 1 two words', 3), done.stderr)

    def test_ending_the_launcher_ends_the_script(self):
        with tempfile.TemporaryDirectory() as folder:
            beat = Path(folder) / 'beat'
            script = f'import time\nwhile True:\n    open({str(beat)!r}, "a").write("x"); time.sleep(0.05)'
            launcher = subprocess.Popen([sys.executable, '-m', 'nwo.quiet', '-c', script], cwd=ROOT)
            try:
                limit = time.monotonic() + 30
                while not beat.exists() and time.monotonic() < limit:
                    time.sleep(0.05)
            finally:
                launcher.kill()
                launcher.wait()
            time.sleep(0.5)
            size = beat.stat().st_size
            time.sleep(0.5)
            self.assertEqual(beat.stat().st_size, size)


if __name__ == '__main__':
    unittest.main()
