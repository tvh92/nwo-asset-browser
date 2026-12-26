"""Rift Apart level zones: placed models, their groups and the objects assembled from them (nwo.games.rcra.zones, dress)."""
import os
from pathlib import Path
import struct
import unittest

import numpy as np

from nwo.games.rcra import zones
from nwo.games.setup import Assembly, ModelSetup

GAME = os.environ.get('RCRA_GAME')
DOME = 'environment/sargasso/prop/sar_prop_flag_ship_set_01/sar_prop_flag_ship_dome_01/sar_prop_flag_ship_dome_01.model'
BRIDGE = ('environment/police/architecture/pol_arch_ext_prisonship_hull_set_01/os_pol_ext_prisonship_bridge_01/'
          'os_pol_ext_prisonship_bridge_01.model')


def record(matrix=None, group=0, model=0, first=zones.NONE, bounds=(0, 0, 0, 1, 1, 1, 1)):
    raw = bytearray(zones.RECORD)
    raw[:64] = np.asarray(np.eye(4) if matrix is None else matrix, '<f4').T.tobytes()
    struct.pack_into('<7f', raw, 0x40, *bounds)
    struct.pack_into('<QI', raw, 0x108, group, model)
    struct.pack_into('<I', raw, 0x134, first)
    return bytes(raw)


def zone(models, records, overrides=()):
    chunks = {zones.HEAP: b''.join(records),
              zones.OFFSETS: struct.pack(f'<{len(records)}I', *(i * zones.RECORD for i in range(len(records)))),
              zones.MODELS: struct.pack(f'<{len(models)}Q', *models) + bytes(4 * len(models)),
              zones.OVERRIDES: b''.join(struct.pack('<IIQ', 0, *row) for row in overrides)}
    at, table, body = 16 + 12 * len(chunks), b'', b''
    for tag, chunk in sorted(chunks.items()):
        table += struct.pack('<III', tag, at + len(body), len(chunk))
        body += chunk
    return bytes(36) + b'1TAD' + struct.pack('<IIHH', 0, at + len(body), len(chunks), 0) + table + body


def turned(degrees, axis='z', move=(0, 0, 0), scale=1.0):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    out = np.eye(4)
    out[:3, :3] = {'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis]
    out[:3, :3] *= scale
    out[:3, 3] = move
    return out


class ZoneFormat(unittest.TestCase):
    def test_instances_read_their_model_group_and_matrix(self):
        place = turned(30, move=(1, 2, 3))
        found = zones.decode_zone(zone([11, 22], [record(), record(place, group=7, model=1)]))
        self.assertEqual([(i.model, i.group, i.overrides) for i in found], [(11, 0, ()), (22, 7, ())])
        np.testing.assert_allclose(found[1].matrix, place, atol=1e-6)

    def test_override_rows_run_to_the_next_start(self):
        rows = [(1, 101), (2, 102), (3, 103)]
        found = zones.decode_zone(zone([11], [record(first=2), record(first=0), record(first=0), record()], rows))
        self.assertEqual([i.overrides for i in found], [((3, 103),), ((1, 101), (2, 102)), ((1, 101), (2, 102)), ()])

    def test_the_model_index_is_16_bits(self):
        raw = bytearray(record(model=1))
        struct.pack_into('<H', raw, 0x112, 2)   # another field: 0 in most records
        self.assertEqual([i.model for i in zones.decode_zone(zone([11, 22], [bytes(raw)]))], [22])

    def test_bad_data_raises(self):
        with self.assertRaisesRegex(ValueError, 'names model 3 of 1'):
            zones.decode_zone(zone([11], [record(model=3)]))
        with self.assertRaisesRegex(ValueError, 'no DAT1'):
            zones.decode_zone(bytes(64))

    def test_a_tilted_object_stands_upright_in_its_own_frame(self):
        level = turned(20, move=(500, 40, -9))
        parts = [np.eye(4), turned(90, move=(4, 0, 0)), turned(0, move=(-4, 0, 0))]
        found = zones.decode_zone(zone([11], [record(level @ part, 1, bounds=(0, 0, 0, 9 if i == 0 else 1, 2, 1, 1))
                                              for i, part in enumerate(parts)]))
        frame = zones.group_frame(found)
        self.assertAlmostEqual(np.linalg.det(frame[:3, :3]), 1.0, places=5)
        np.testing.assert_allclose(frame[:3, 1], level[:3, 1], atol=1e-5)
        np.testing.assert_allclose(frame[:3, 3], level[:3, 3] + level[:3, :3] @ (-.5, 0, 0), atol=1e-3)

    def test_a_setup_with_an_assembly_is_named_after_it(self):
        setup = ModelSetup(assembly=Assembly('levels/a/pub_art.zone', 0x0123456789ABCDEF, 3))
        self.assertTrue(setup)
        self.assertEqual(setup.suffix(), 'in_pub_art_01234567')
        self.assertFalse(ModelSetup())


@unittest.skipUnless(GAME, 'Rift Apart install not configured')
class RealShips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nwo.viewer.loader import SourcePreviewLoader
        cls.loader, cls.root = SourcePreviewLoader(), Path(GAME)
        cls.archive = cls.loader._ensure_archive(cls.root)

    def load(self, path, parts):
        row = next(r for r in self.loader.assemblies(self.root, path) if r['parts'] == parts)
        setup = ModelSetup(assembly=Assembly(row['zone'], row['group'], row['parts']))
        shown = self.loader.load(self.root, self.archive.resolve(path)[0], path, 'Highest', 0, None, True, effects=False,
                                 setup=setup, defer_materials=True)
        return row, shown, self.loader.current

    def test_the_sargasso_flagship(self):
        row, shown, decoded = self.load(DOME, 83)
        self.assertEqual((row['copies'], shown['setup_notes'], shown['joint_count']), (10, [], 0))
        self.assertEqual((len(decoded['meshes']), len(decoded['materials'])), (518, 33))
        size = np.ptp(np.asarray(shown['vertices']).reshape(-1, 3), axis=0)   # the view's axes: z is up
        np.testing.assert_allclose(size, (74.2, 148.6, 70.6), atol=0.5)

    def test_the_prison_ship(self):
        _row, shown, decoded = self.load(BRIDGE, 62)
        self.assertEqual(shown['setup_notes'], [])
        self.assertTrue(all(m['path'] for m in decoded['materials']))
        size = np.ptp(np.asarray(shown['vertices']).reshape(-1, 3), axis=0)
        np.testing.assert_allclose(size, (1572.8, 818.2, 410.5), atol=1.0)


if __name__ == '__main__':
    unittest.main()
