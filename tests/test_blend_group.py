import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nwo.app.batch import ExportBatchRunner
from nwo.export.blend_group import blend_of, member_labels
from nwo.export.models import ExportOptions


class GroupHelperTests(unittest.TestCase):
    def test_labels_are_file_stems_made_unique(self):
        self.assertEqual(member_labels(['out/tree.blend', 'out/tree_topiary.blend', 'other/tree.blend']),
                         ['tree', 'tree_topiary', 'tree #2'])

    def test_blend_of_a_blend_only_export_is_the_result_itself(self):
        self.assertEqual(blend_of('out/tree.blend'), Path('out/tree.blend'))

    def test_blend_of_a_model_folder_sits_beside_it(self):
        self.assertEqual(blend_of('out/tree'), Path('out/tree.blend'))


class FakeExporter:
    def __init__(self, root, output, log=None):
        self.output = Path(output)

    def export(self, model_id, path, options):
        if model_id == 'bad':
            raise RuntimeError('broken model')
        return dict(status='exported', folder=str(self.output / f'{model_id}.blend'), message='ok', notes=[])

    def close(self):
        pass


class RunnerGroupTests(unittest.TestCase):
    def run_batch(self, ids, formats=('blend',), group='trees'):
        records = [SimpleNamespace(model_id=i, archive_path=f'props/{i}.model') for i in ids]
        calls, events = [], []
        with tempfile.TemporaryDirectory() as tmp, \
                patch('nwo.export.models.ModelExporter', FakeExporter), \
                patch('nwo.export.blend_group.build_group_blend',
                      lambda blends, name, root, blender, log: calls.append((list(blends), name)) or Path(root) / 'g.blend'):
            runner = ExportBatchRunner(records, Path(tmp), Path(tmp) / 'out', ExportOptions(formats=formats, blender='b.exe'),
                                       event=lambda kind, **v: events.append((kind, v)), group_blend=group)
            summary = runner.run()
            out = Path(tmp).resolve() / 'out'
        return calls, summary, out

    def test_exported_blends_are_grouped_in_selection_order_skipping_failures(self):
        calls, summary, out = self.run_batch(['tree', 'bad', 'tree_topiary'])
        self.assertEqual(calls, [([out / 'tree.blend', out / 'tree_topiary.blend'], 'trees')])
        self.assertEqual(summary['failed'], 1)
        self.assertIn('group', summary)

    def test_no_group_without_a_name_or_the_blend_format(self):
        self.assertEqual(self.run_batch(['tree'], group='')[0], [])
        self.assertEqual(self.run_batch(['tree'], formats=('glb',))[0], [])


if __name__ == '__main__':
    unittest.main()
