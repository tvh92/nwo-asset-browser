import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nwo.app.batch import ExportBatchRunner, export_jobs, look_suffix
from nwo.app.look_picker import LookSelection
from nwo.export.blend_group import blend_of, group_file_stem, group_title, member_labels, member_title
from nwo.export.models import ExportOptions, ModelExporter, variant_looks


class GroupHelperTests(unittest.TestCase):
    def test_labels_are_file_stems_made_unique(self):
        self.assertEqual(member_labels(['out/tree.blend', 'out/tree_topiary.blend', 'other/tree.blend']),
                         ['tree', 'tree_topiary', 'tree #2'])

    def test_blend_of_a_blend_only_export_is_the_result_itself(self):
        self.assertEqual(blend_of('out/tree.blend'), Path('out/tree.blend'))

    def test_blend_of_a_model_folder_sits_beside_it(self):
        self.assertEqual(blend_of('out/tree'), Path('out/tree.blend'))


class GroupNameTests(unittest.TestCase):
    def test_member_titles_drop_the_category_prefix_and_platform(self):
        self.assertEqual(member_title('enm_sandshark_ps4'), 'sandshark')
        self.assertEqual(member_title('enm_sandshark_ps4_skeleton'), 'sandshark skeleton')
        self.assertEqual(member_title('enm_puffer_fish_ps4_blizar'), 'puffer fish blizar')
        self.assertEqual(member_title('hero_ratchet'), 'hero ratchet')   # not a category prefix
        self.assertEqual(member_title('enm'), 'enm')
        self.assertEqual(member_title('ps4'), 'ps4')   # nothing would be left

    def test_group_title_lists_the_members(self):
        self.assertEqual(group_title(['enm_sandshark_ps4', 'enm_sandshark_ps4_skeleton']), 'sandshark, sandshark skeleton')
        self.assertEqual(group_title(['tree', 'tree']), 'tree')
        self.assertEqual(group_title([]), 'group')

    def test_a_long_group_title_counts_the_rest(self):
        title = group_title([f'enm_model_number_{i:02d}' for i in range(20)], limit=60)
        self.assertTrue(title.startswith('model number 00, model number 01'), title)
        self.assertRegex(title, r' and \d+ more$')
        self.assertLessEqual(len(title), 80)

    def test_group_file_stem_keeps_spaces_and_commas(self):
        self.assertEqual(group_file_stem('sandshark, sandshark skeleton'), 'sandshark, sandshark skeleton')
        self.assertEqual(group_file_stem('a/b:c?'), 'a_b_c_')
        self.assertEqual(group_file_stem(' . '), 'group')
        self.assertEqual(group_file_stem('CON'), '_CON')


class FakeExporter:
    def __init__(self, root, output, log=None, cancelled=None):
        self.output = Path(output)

    def export(self, model_id, path, options):
        if model_id == 'bad':
            raise RuntimeError('broken model')
        stem = model_id + (f'_{options.variant}' if options.variant else '')
        return dict(status='exported', folder=str(self.output / f'{stem}.blend'), message=f'look {options.look}', notes=[])

    def close(self):
        pass


class RunnerGroupTests(unittest.TestCase):
    def run_batch(self, ids, formats=('blend',), group='trees', looks=None):
        records = [SimpleNamespace(model_id=i, archive_path=f'props/{i}.model') for i in ids]
        calls, events = [], []
        with tempfile.TemporaryDirectory() as tmp, \
                patch('nwo.export.models.ModelExporter', FakeExporter), \
                patch('nwo.export.blend_group.build_group_blend',
                      lambda blends, name, root, blender, log, cancelled: calls.append((list(blends), name)) or Path(root) / 'g.blend'):
            runner = ExportBatchRunner(records, Path(tmp), Path(tmp) / 'out', ExportOptions(formats=formats, blender='b.exe'),
                                       event=lambda kind, **v: events.append((kind, v)), group_blend=group, looks=looks)
            summary = runner.run()
            out = Path(tmp).resolve() / 'out'
        return calls, summary, out, events

    def test_exported_blends_are_grouped_in_selection_order_skipping_failures(self):
        calls, summary, out, _events = self.run_batch(['tree', 'bad', 'tree_topiary'])
        self.assertEqual(calls, [([out / 'tree.blend', out / 'tree_topiary.blend'], 'trees')])
        self.assertEqual(summary['failed'], 1)
        self.assertIn('group', summary)

    def test_no_group_without_the_option_or_the_blend_format(self):
        self.assertEqual(self.run_batch(['tree'], group=None)[0], [])
        self.assertEqual(self.run_batch(['tree'], formats=('glb',))[0], [])

    def test_an_empty_name_leaves_the_name_to_the_group(self):
        calls, *_rest = self.run_batch(['tree'], group='')
        self.assertEqual(calls[0][1], '')

    def test_each_ticked_look_is_its_own_export_and_member(self):
        looks = {'puffer': [(0, 'Default'), (5, 'blizar')]}
        calls, summary, out, events = self.run_batch(['puffer', 'tree'], group='', looks=looks)
        self.assertEqual(calls, [([out / 'puffer.blend', out / 'puffer_blizar.blend', out / 'tree.blend'], '')])
        self.assertEqual(summary['total'], 3)
        done = [v for kind, v in events if kind == 'model_done']
        self.assertEqual([(v['job'], v['message'].split(' ->')[0]) for v in done],
                         [(0, 'look 0'), (1, 'look 5'), (2, 'look 0')])

    def test_a_model_with_no_look_ticked_is_left_out(self):
        records = [SimpleNamespace(model_id='a'), SimpleNamespace(model_id='b')]
        self.assertEqual([(r.model_id, i) for r, i, _n in export_jobs(records, {'a': []})], [('b', 0)])
        self.assertEqual(look_suffix(0, 'Default'), '')
        self.assertEqual(look_suffix(3, ''), 'look3')


class LookTests(unittest.TestCase):
    @staticmethod
    def look(index, name, *lods):
        rows = [dict(index=i, start=0, count=len(m), meshes=list(m)) for i, m in enumerate(lods)]
        return dict(index=index, name=name, lods=rows + [dict(index=len(rows), start=0, count=0, meshes=[])])

    def test_variant_looks_keep_distinct_versions_with_geometry(self):
        looks = [self.look(0, 'Default', [0], [1]), self.look(1, 'squishy', [0], [1]), self.look(2, 'robot', [6], [10]),
                 self.look(3, 'topiary'), self.look(4, 'geo_armor1_chunk', [7]), self.look(5, 'blizar', [8, 9], [12, 13])]
        self.assertEqual(variant_looks(looks), [(0, 'Default'), (2, 'robot'), (5, 'blizar')])
        self.assertEqual(variant_looks(looks, 'Lowest'), [(0, 'Default'), (2, 'robot'), (5, 'blizar')])
        self.assertEqual(variant_looks(looks, 'All'), [])

    def test_the_games_variants_come_before_their_parts(self):
        looks = [self.look(0, 'Default', [0]), self.look(1, 'legs', [1]), self.look(2, 'gun', [2]),
                 dict(self.look(3, 'Shooter', [1, 2]), members=[1, 2])]
        self.assertEqual(variant_looks(looks), [(0, 'Default'), (3, 'Shooter'), (1, 'legs'), (2, 'gun')])

    def test_effects_can_be_left_out_unless_they_are_all_there_is(self):
        from nwo.export.models import selected_meshes
        decoded = dict(looks=[self.look(0, 'Default', [0, 1, 2]), self.look(1, 'glow', [2])], mesh_record_count=2,
                       meshes=[dict(index=i) for i in range(3)], effects=[dict(effect='thruster')])
        shown = lambda look, effects: [m['index'] for m in selected_meshes(decoded, 'Highest', look, effects)]   # noqa: E731
        self.assertEqual((shown(0, True), shown(0, False), shown(1, False)), ([0, 1, 2], [0, 1], [2]))
        self.assertNotIn('effects', ExportOptions().key())   # keys of earlier exports still match
        self.assertIs(ExportOptions(effects=False).key()['effects'], False)

    def test_the_export_folder_carries_the_look(self):
        with tempfile.TemporaryDirectory() as tmp:
            exporter = ModelExporter(tmp, tmp)
            stem, folder = exporter.model_folder('id', 'a/enm_puffer_fish_ps4.model', 'blizar')
        self.assertEqual(stem, 'enm_puffer_fish_ps4_blizar')
        self.assertEqual(folder.name, stem)
        self.assertNotIn('variant', ExportOptions().key())
        self.assertEqual(ExportOptions(look=5, variant='blizar').key()['variant'], 'blizar')

    def test_selection_ticks_the_default_and_the_shown_look(self):
        record = SimpleNamespace(model_id='puffer')
        other = SimpleNamespace(model_id='shark')
        looks = [(0, 'Default'), (2, 'robot'), (5, 'blizar')]
        selection = LookSelection([(record, looks), (other, [(0, 'Default'), (2, 'skeleton')])], {'puffer': {5}})
        self.assertEqual(selection.result(), {'puffer': [(0, 'Default'), (5, 'blizar')], 'shark': [(0, 'Default')]})
        selection.toggle(1)   # the model row ticks every look
        selection.toggle(0, 0)
        self.assertEqual(selection.result(), {'puffer': [(5, 'blizar')], 'shark': [(0, 'Default'), (2, 'skeleton')]})
        selection.toggle(1)   # all ticked: the model row unticks them
        self.assertEqual(selection.result()['shark'], [])
        self.assertEqual(selection.exports(), 1)


if __name__ == '__main__':
    unittest.main()
