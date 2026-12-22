"""Exports that must not lose earlier files, and the window's rules for its folder, queue, cancel and settings."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nwo import common
from nwo.app import settings as app_settings
from nwo.app import window as app_window
from nwo.app.batch import ExportBatchRunner, PipelineModelCandidate
from nwo.export import blend_group, blend_index
from nwo.export import models as export_models
from nwo.export.models import ExportOptions, ModelExporter


class BlendExportTests(unittest.TestCase):
    """ModelExporter.export with its decoding replaced: which files it writes, keeps and skips."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / 'out'
        self.exporter = ModelExporter(self.tmp.name, self.out)
        self.built = []

        def export_into(folder, stem, model_id, source_path, options, *_rest):
            self.built.append(model_id)
            folder.mkdir(parents=True, exist_ok=True)
            if 'blend' in options.formats:
                (folder.parent / f'{folder.name}.blend').write_text(model_id)
            else:
                (folder / f'{stem}.glb').write_text(model_id)
                (folder / 'export.json').write_text(json.dumps(dict(model_id=model_id)))
            return dict(status='exported', folder=str(folder), message='', notes=[])
        self.exporter._export_into = export_into
        self.options = ExportOptions(formats=('blend',), blender=sys.executable, skip_existing=True)

    def export(self, model_id, path='a/chair.model', **changes):
        return self.exporter.export(model_id, path, replace(self.options, **changes) if changes else self.options)

    def test_a_blend_export_keeps_the_folder_of_an_earlier_export(self):
        self.exporter.export('1' * 16, 'a/chair.model', ExportOptions(formats=('glb',)))
        (self.out / 'chair' / 'notes.txt').write_text('mine')
        result = self.export('1' * 16)
        self.assertEqual(Path(result['folder']), self.out.resolve() / 'chair.blend')
        self.assertEqual({p.name for p in (self.out / 'chair').iterdir()}, {'chair.glb', 'export.json', 'notes.txt'})

    def test_two_models_of_one_name_get_two_files(self):
        first, second = self.export('1' * 16), self.export('2' * 16, 'b/chair.model')
        self.assertEqual(Path(first['folder']).read_text(), '1' * 16)
        self.assertEqual(Path(second['folder']).name, 'chair_22222222.blend')
        self.assertEqual(Path(self.export('2' * 16, 'b/chair.model')['folder']).name, 'chair_22222222.blend')

    def test_an_unchanged_blend_is_skipped_and_recognised(self):
        self.export('1' * 16)
        self.assertEqual(self.export('1' * 16)['status'], 'skipped')
        self.assertEqual(self.export('1' * 16, skeleton=False)['status'], 'exported')
        self.assertEqual(blend_index.exported_ids(self.out), {'1' * 16})
        (self.out / 'chair.blend').unlink()
        self.assertEqual(blend_index.exported_ids(self.out), set())
        self.assertEqual(self.export('1' * 16, skeleton=False)['status'], 'exported')

    def test_a_blend_of_older_code_is_built_again(self):
        self.export('1' * 16)
        with patch.object(blend_index, 'code_stamp', lambda: 'newer'):
            self.assertEqual(self.export('1' * 16)['status'], 'exported')

    def test_an_edited_or_unrecorded_blend_is_kept_beside_the_new_one(self):
        self.out.mkdir()
        (self.out / 'chair.blend').write_text('from before the records')
        result = self.export('1' * 16)
        self.assertIn('chair_previous.blend', result['notes'][0])
        (self.out / 'chair.blend').write_text('edited in Blender')
        self.export('1' * 16)
        self.assertEqual((self.out / 'chair_previous.blend').read_text(), 'from before the records')
        self.assertEqual((self.out / 'chair_previous2.blend').read_text(), 'edited in Blender')
        self.assertEqual((self.out / 'chair.blend').read_text(), '1' * 16)

    def test_a_failed_export_leaves_the_old_blend(self):
        self.export('1' * 16)

        def fail(*_args):
            raise export_models.Cancelled()
        self.exporter._export_into = fail
        with self.assertRaises(export_models.Cancelled):
            self.export('1' * 16, skeleton=False)
        self.assertEqual((self.out / 'chair.blend').read_text(), '1' * 16)


class CancelTests(unittest.TestCase):
    SLEEP = [sys.executable, '-c', 'import time; time.sleep(60)']

    def test_a_captured_process_is_killed_on_cancel(self):
        start = time.monotonic()
        code, _text = common.run_captured(self.SLEEP, cancelled=lambda: True)
        self.assertNotEqual(code, 0)
        self.assertLess(time.monotonic() - start, 20)

    def test_a_captured_process_returns_its_output(self):
        self.assertEqual(common.run_captured([sys.executable, '-c', 'print("hi")'])[1].strip(), 'hi')

    def test_cancelling_a_batch_stops_the_running_blender(self):
        started = threading.Event()
        real = export_models.subprocess.Popen

        def popen(_command, **kwargs):
            process = real(self.SLEEP, **kwargs)
            started.set()
            return process

        def export(exporter, *_args):
            return exporter._blender_convert(Path(exporter.output_root) / 'a', 'a', {}, b'', ['fbx'], 'blender')
        events = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(ModelExporter, 'export', export), \
                patch.object(export_models, 'write_glb', lambda *a: None), patch.object(export_models, 'tag_model', lambda *a: None), \
                patch.object(export_models.subprocess, 'Popen', popen):
            runner = ExportBatchRunner([PipelineModelCandidate('1', 'x/a.model'), PipelineModelCandidate('2', 'x/b.model')],
                                       Path(tmp) / 'in', Path(tmp) / 'out', ExportOptions(formats=('fbx',)),
                                       event=lambda kind, **values: events.append((kind, values)))
            worker = threading.Thread(target=runner.run, daemon=True)
            worker.start()
            self.assertTrue(started.wait(20))
            runner.cancel()
            worker.join(20)
            self.assertFalse(worker.is_alive())
        self.assertEqual([v['status'] for k, v in events if k == 'model_done'], ['cancelled'])
        self.assertTrue(events[-1][1]['summary']['cancelled'])

    def test_a_cancelled_group_is_not_built(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(common, 'run_captured', lambda *_a: (1, '')):
            member = Path(tmp) / 'a.blend'
            member.write_text('x')
            with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                blend_group.build_group_blend([member], 'g', tmp, 'blender', lambda _m: None, cancelled=lambda: True)
            self.assertFalse((Path(tmp) / 'groups' / 'g.blend').exists())


class SettingsFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'app' / 'settings.json'

    def test_an_interrupted_save_keeps_the_old_settings(self):
        common.write_settings(self.path, {'a': '1'})
        with patch.object(common.os, 'replace', side_effect=OSError('power cut')):
            common.write_settings(self.path, {'a': '2'})
        self.assertEqual(common.read_settings(self.path), {'a': '1'})

    def test_a_damaged_file_is_kept_aside(self):
        self.path.parent.mkdir()
        self.path.write_text('{"source": "D:/ga')
        self.assertEqual(common.read_settings(self.path), {})
        common.write_settings(self.path, {'b': '1'})
        self.assertEqual(self.path.with_name('settings.json.damaged').read_text(), '{"source": "D:/ga')


class WindowTests(unittest.TestCase):
    """The real window, hidden, with temporary settings and a stand-in game."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.tmp.cleanup)
        base = Path(cls.tmp.name)
        for patcher in (patch.dict(os.environ, {'APPDATA': cls.tmp.name}),
                        patch.object(app_settings, 'SETTINGS_PATH', base / 'NWO Asset Browser' / 'settings.json')):
            patcher.start()
            cls.addClassCleanup(patcher.stop)
        try:
            cls.app = app_window.AssetBrowserApp()
        except Exception as error:   # no Tk runtime or no display
            raise unittest.SkipTest(f'Tk unavailable: {error}')
        cls.app.root.withdraw()
        cls.app._variant_names_worker = lambda *_a: None   # the stand-in game folder is empty: nothing to read or show
        cls.app.browser.select_asset = lambda _record: None

        def close():
            cls.app.browser.close()
            cls.app.root.destroy()
            common._REMEMBERED.clear()
        cls.addClassCleanup(close)
        cls.good, cls.bad, cls.out = base / 'game', base / 'other', base / 'out'
        for folder in (cls.good, cls.bad, cls.out):
            folder.mkdir()

    def setUp(self):
        app = self.app
        from nwo.games import RCRA
        self.boxes = []
        app.messagebox = SimpleNamespace(**{name: lambda *a, _n=name, **_k: self.boxes.append((_n, *a))
                                            for name in ('showinfo', 'showerror')})
        app.runner = app.worker = None
        app.pending_batches = []
        app.queue_tree.delete(*app.queue_tree.get_children())
        app.output_var.set(str(self.out))
        app._use_game(RCRA, str(self.good))
        self.records = [PipelineModelCandidate(str(n) * 16, f'x/m{n}.model') for n in range(3)]
        app._handle_event('scan_done', {'records': self.records})
        app.clear_selection()

    def busy(self):
        cancelled = []
        self.app.runner = SimpleNamespace(cancel=lambda: cancelled.append(True))
        return cancelled

    def test_a_folder_that_is_no_game_leaves_the_listed_one_in_use(self):
        app = self.app
        app.source_text_var.set(str(self.bad))
        self.assertEqual(app.source_var.get(), str(self.good))
        app._handle_event('scan_error', {'message': 'not a game'})
        self.assertEqual((app.source_var.get(), app.source_text_var.get()), (str(self.good), str(self.good)))
        self.assertEqual(len(app.records), 3)

    def test_a_game_whose_list_fails_goes_back_to_the_listed_one(self):
        from nwo.games import RC2016
        app, game = self.app, self.app.game
        app._use_game(RC2016, str(self.bad))
        app._handle_event('scan_error', {'message': 'damaged index'})
        self.assertEqual((app.game, app.source_var.get(), app.output_var.get()), (game, str(self.good), str(self.out)))

    def test_the_folder_cannot_change_during_an_extraction(self):
        self.busy()
        self.app.filedialog = SimpleNamespace(askdirectory=lambda **_k: self.fail('no folder should be asked for'))
        self.app._browse_source()
        self.assertEqual(self.app.source_var.get(), str(self.good))
        self.assertEqual(self.boxes[0][:2], ('showinfo', 'Busy'))

    def test_saved_games_lists_each_games_last_location_and_opens_it(self):
        from nwo.games import RC2016, RCF_TOD, RCRA
        app = self.app
        app_window._save_settings({f'game.{RC2016.id}.source': str(self.bad), f'game.{RCRA.id}.source': str(self.good),
                                   f'game.{RCF_TOD.id}.source': str(self.good / 'moved')})
        self.addCleanup(app_window._save_settings, {})
        app._fill_saved_games()
        menu = app.saved_games_menu
        rows = [(menu.entrycget(i, 'label'), str(menu.entrycget(i, 'state'))) for i in range(menu.index('end') + 1)]
        self.assertEqual(rows, [(f'{RC2016.title}  —  {self.bad}', 'normal'), (f'✓ {RCRA.title}  —  {self.good}', 'normal'),
                                (f'{RCF_TOD.title}  —  {self.good / "moved"}  (not found)', 'disabled')])
        opened = []
        with patch.object(app, 'scan', lambda: opened.append(app.source_text_var.get())):
            menu.invoke(0)
            self.assertEqual((opened, app.source_var.get()), ([str(self.bad)], str(self.good)))
            app.source_text_var.set(str(self.good))
            self.busy()
            menu.invoke(0)
        self.assertEqual((len(opened), app.source_text_var.get(), self.boxes[0][1]), (1, str(self.good), 'Busy'))

    def test_saved_games_says_when_there_are_none(self):
        app_window._save_settings({})
        self.app._fill_saved_games()
        menu = self.app.saved_games_menu
        self.assertEqual((menu.index('end'), menu.entrycget(0, 'label')), (0, 'No games opened yet'))

    def queue(self, record):
        self.app.selected_map = {self.app._record_key(record): record}
        self.app.table.selection_set(self.app.item_by_path[record.archive_path])
        self.app.extract_or_queue()

    def test_a_queued_extraction_keeps_its_options_and_shows_in_the_queue(self):
        app = self.app
        self.busy()
        app.export_textures_var.set(True)
        app.look_picker_var.set(False)
        self.queue(self.records[0])
        app.export_textures_var.set(False)
        self.addCleanup(app.export_textures_var.set, True)
        tree = app.queue_tree
        self.assertEqual([tree.item(i, 'text') for i in tree.get_children()], ['m0'])
        app._queue_finish('failed')
        self.assertEqual(tree.set(tree.get_children()[0], 'status'), 'queued')
        made = []

        class Runner:
            def __init__(self, records, source, output, options, **_kwargs):
                made.append(([r.archive_path for r in records], source, options.textures))

            def run(self):
                pass
        app.runner = None
        with patch.object(app_window, 'ExportBatchRunner', Runner):
            app._start_next_queued()
        app.worker.join(5)
        self.assertEqual(made, [(['x/m0.model'], self.good, True)])

    def test_cancel_drops_the_queued_extractions(self):
        cancelled = self.busy()
        self.queue(self.records[0])
        self.app.cancel_batch()
        self.assertEqual((cancelled, self.app.pending_batches, self.app.queue_tree.get_children()), ([True], [], ()))

    def finish(self, *statuses):
        app, record = self.app, self.records[0]
        app.selected_map = {app._record_key(record): record}
        app.table.selection_set(app.item_by_path[record.archive_path])
        app.batch_records, app.batch_extracted = [record], set()
        app.batch_left = app_window.Counter({app._queue_key(record.archive_path): 2})
        for job, status in enumerate(statuses):
            app._handle_event('model_done', dict(status=status, message='', model=record.archive_path, job=job))
        app._batch_finished(False)
        return app._record_key(record) in app.selected_map

    def test_a_model_stays_selected_until_every_look_is_exported(self):
        self.assertTrue(self.finish('exported', 'failed'))
        self.assertTrue(self.finish('failed', 'exported'))
        self.assertTrue(self.finish('exported'))   # cancelled before the second look
        self.assertFalse(self.finish('exported', 'skipped'))

    def test_a_blend_export_shows_as_exported(self):
        (self.out / 'm1.blend').write_text('x')
        blend_index.record(self.out, 'm1.blend', self.records[1].model_id, 'x/m1.model', {})
        self.app._scan_exported()
        states = [self.app._record_status(record, self.out)[0] for record in self.records]
        self.assertEqual(states, ['READY', 'EXPORTED', 'READY'])

    def test_a_narrow_toolbar_moves_the_list_tools_to_their_own_row(self):
        app = self.app
        app.asset_type_var.set('Model')
        app.browser.show_asset_type('Model')
        for width, row in ((900, 1), (3000, 0), (900, 1)):
            with patch.object(app.toolbar, 'winfo_width', lambda width=width: width):
                app._arrange_toolbar()
            self.assertEqual(int(app.model_tools.grid_info()['row']), row)
        app.model_tools.grid_remove()   # as for a type without list tools: still hidden after a move
        with patch.object(app.toolbar, 'winfo_width', lambda: 3000):
            app._arrange_toolbar()
        self.assertEqual(app.model_tools.winfo_manager(), '')
        app.model_tools.grid()

    def test_the_window_and_the_options_fit_a_small_screen(self):
        app = self.app
        with patch.object(app.root, 'winfo_screenwidth', lambda: 1366), patch.object(app.root, 'winfo_screenheight', lambda: 768):
            app._fit_minimum()
            width, height = app.root.minsize()
            self.assertLessEqual((width, height), (1366, 688))
            self.assertGreater(width, app.model_tools.winfo_reqwidth())
            self.assertEqual(app._default_geometry(), '1346x668')
            app.options_scroll.request(768 - app.options_footer.winfo_reqheight() - 130)
        app.options_window.update_idletasks()
        self.assertLess(app.options_window.winfo_reqheight(), 768 - 100)
        self.assertGreater(app.options_scroll.inner.winfo_reqheight(), app.options_window.winfo_reqheight())
        app.options_scroll.request(5000)   # a tall screen shows them all
        app.options_window.update_idletasks()
        self.assertGreaterEqual(app.options_window.winfo_reqheight(), app.options_scroll.inner.winfo_reqheight())

    def test_the_grid_leaves_the_keyboard_to_a_text_box(self):
        gallery = self.app.browser.gallery
        for kind, taken in (('TEntry', 0), ('TButton', 1)):
            with patch.object(gallery.canvas, 'focus_get', lambda kind=kind: SimpleNamespace(winfo_class=lambda: kind)), \
                    patch.object(gallery.canvas, 'focus_set') as focus_set:
                gallery._take_focus()
            self.assertEqual(focus_set.call_count, taken)


if __name__ == '__main__':
    unittest.main()
