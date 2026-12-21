"""What a model wears (games.setup): paint numbers, attached models and the Attach… window's rules."""
import json
import os
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nwo.app.attach_dialog import attach_points, matching, numbers, ordered_clips
from nwo.export.models import ExportOptions
from nwo.games.rcra import dress, material
from nwo.games.setup import ModelSetup, Prop

GAME = os.environ.get('RCRA_GAME')
BOT = 'npc_helper_bot.model'
CENTIPEDE, PILOT = 'enm_sargasso_centipede.model', 'enm_neo_nefarious_shooter.model'


def container(values):
    """A material asset holding one serialized section with the float parameters ``values``."""
    base = 40 + 8 * len(values)
    records = b''.join(struct.pack('<HHI', 4 * i, 4, key) for i, key in enumerate(values))
    size = base + 4 * len(values)
    section = struct.pack('<8I', size, len(values), base, 0, size, 0, size, size) + b'\0' * 8 + records
    section += struct.pack(f'<{len(values)}f', *values.values())
    body = struct.pack('<IIIHH', 0x44415431, 0, 0, 1, 0) + struct.pack('<3I', material.SERIALIZED, 32, size)
    return b'\0' * 36 + body + b'\0' * (32 - len(body)) + section


class SetupRules(unittest.TestCase):
    def test_empty_setup_is_nothing(self):
        self.assertFalse(ModelSetup())
        self.assertTrue(ModelSetup(paint=0))   # paint 0 is a choice
        self.assertEqual(ModelSetup(2, (Prop('a/tablet.model', 'hand'),) * 2).suffix(), 'paint2_with_tablet')

    def test_export_key_holds_the_setup_only_when_there_is_one(self):
        self.assertNotIn('setup', ExportOptions().key())   # keys of exports that predate it still match
        key = ExportOptions(setup=ModelSetup(2, (Prop('a.model', 'hand'),))).key()
        self.assertEqual(key, json.loads(json.dumps(key)))
        self.assertEqual((key['setup']['paint'], key['setup']['props'][0]['point']), (2, 'hand'))

    def test_parameters_are_replaced_and_added(self):
        data = container({1: 5.0, 2: 6.0})
        self.assertEqual({k: v[0] for k, v in material.material_parameters(data).items()}, {1: 5.0, 2: 6.0})
        changed = material.material_parameters(dress.with_parameters(data, {2: 7.0, 3: 8.0}))
        self.assertEqual({k: v[0] for k, v in changed.items()}, {1: 5.0, 2: 7.0, 3: 8.0})

    def test_posed_moves_vertices_and_turns_normals(self):
        matrices = np.array([[[0, -1, 0, 2], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]], float)
        mesh = dict(positions=[[1, 0, 0]], normals=[[1, 0, 0]], tangents=[[0, 1, 0]], weights=[[(0, 1.0)]])
        out = dress.posed(mesh, matrices)
        np.testing.assert_allclose(out['positions'], [[2, 1, 0]])
        np.testing.assert_allclose(out['normals'], [[0, 1, 0]])


class AttachRules(unittest.TestCase):
    def test_points_and_search(self):
        payload = dict(locators=[dict(name='hand'), dict(name='')], joint_names=['root', 'hand'])
        self.assertEqual(attach_points(payload), ['hand', 'root'])
        records = [SimpleNamespace(model_id=str(i), archive_path=p, display_name=Path(p).stem, no_geometry=e)
                   for i, (p, e) in enumerate([('prop/tablet_anim.model', False), ('prop/tablet.model', False), ('prop/tablet_x.model', True)])]
        self.assertEqual([r.display_name for r in matching(records, 'Prop tablet')], ['tablet', 'tablet_anim'])
        self.assertEqual(matching(records, ' '), [])

    def test_clips_naming_the_host_come_first(self):
        self.assertEqual(ordered_clips(['idle', 'Centipede_pilot', 'run'], 'centipede'), ['Centipede_pilot', 'idle', 'run'])

    def test_numbers(self):
        self.assertEqual(numbers('0, 1.5 -2', 3, 'Offset'), (0, 1.5, -2))
        for text in ('1, 2', 'x', '1, 2, nan', ''):
            with self.assertRaisesRegex(ValueError, 'Offset'):
                numbers(text, 3, 'Offset')


@unittest.skipUnless(GAME, 'Rift Apart install not configured')
class RealSetups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nwo.viewer.loader import SourcePreviewLoader
        cls.loader = SourcePreviewLoader()
        cls.root = Path(GAME)
        cls.archive = cls.loader._ensure_archive(cls.root)
        cls.paths = {cls.archive.entries[k]['path'].rsplit('/', 1)[-1]: (k, cls.archive.entries[k]['path']) for k in cls.archive.ids_of_type('model')}

    def load(self, name, setup=None, look=0):
        key, path = self.paths[name]
        return self.loader.load(self.root, key, path, 'Highest', look, None, True, effects=False, setup=setup)

    def test_paint_reaches_the_materials(self):
        plain, painted = self.load(BOT), self.load(BOT, ModelSetup(4))
        self.assertEqual(plain['paint'], painted['paint'])   # 'own' stays what the materials hold
        self.assertEqual(plain['paint']['count'], 32)
        self.assertFalse(painted['setup_notes'])
        archive = self.loader._recent[self.loader.identity]['archive']
        for key in archive.painted_keys:
            values = material.material_parameters(archive.asset_data(key))
            self.assertEqual([values[k][0] for k in dress.PAINT_KEYS], [4.0] * 4)
            self.assertNotEqual(archive.asset_data(key), self.archive.asset_data(key))

    def test_pilot_sits_in_the_centipede(self):
        clip = 'enm_sargasso_centipede_pilot: aggro_idle_pilot_neo_nefarious_shooter'
        self.assertIn(clip, self.loader.prop_clips(self.root, self.paths[PILOT][1]))
        plain = self.load(CENTIPEDE)
        seated = self.load(CENTIPEDE, ModelSetup(props=(Prop(self.paths[PILOT][1], 'igLoc_chair_swivel', clip=clip),)))
        self.assertFalse(seated['setup_notes'])
        self.assertGreater(len(seated['vertices']), len(plain['vertices']))
        self.assertGreater(len(seated['selected_mesh_indices']), len(plain['selected_mesh_indices']))

    def test_a_missing_point_is_reported(self):
        payload = self.load(CENTIPEDE, ModelSetup(props=(Prop(self.paths[PILOT][1], 'nowhere'),)))
        self.assertIn('no attach point nowhere', payload['setup_notes'][0])


if __name__ == '__main__':
    unittest.main()
