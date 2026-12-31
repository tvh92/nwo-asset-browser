"""Merged normals of PS2 exports (nwo.export.merge_normals). The real-disc test reads RAC1_ISO and skips without it."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nwo.export.merge_normals import merge_parts, merged
from nwo.export.models import ExportOptions


def bent(degrees):
    """Two unit squares that share an edge and bend there, each with vertices and flat normals of its own."""
    a = np.radians(degrees)
    out = np.array([np.cos(a), 0, -np.sin(a)])
    first = np.array([[-1, 0, 0], [0, 0, 0], [0, 1, 0], [-1, 1, 0]], float)
    second = np.array([[0, 0, 0], out, out + (0, 1, 0), [0, 1, 0]], float)
    normals = np.concatenate([np.tile([0.0, 0, 1], (4, 1)), np.tile([np.sin(a), 0, np.cos(a)], (4, 1))])
    return np.concatenate([first, second]), normals, np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])


class MergeTests(unittest.TestCase):
    def test_a_gentle_bend_gets_one_normal_along_its_edge_only(self):
        positions, normals, triangles = bent(30)
        result, count = merged(positions, normals, triangles)
        half = [np.sin(np.radians(15)), 0, np.cos(np.radians(15))]
        for vertex in (1, 2, 4, 7):
            np.testing.assert_allclose(result[vertex], half, atol=1e-9)
        np.testing.assert_allclose(result[[0, 3, 5, 6]], normals[[0, 3, 5, 6]])
        self.assertEqual(count, 4)

    def test_sharp_edges_and_both_sides_of_a_sheet_stay(self):
        for degrees in (45, 90, 179):
            positions, normals, triangles = bent(degrees)
            result, count = merged(positions, normals, triangles)
            np.testing.assert_allclose(result, normals, atol=1e-9)
            self.assertEqual(count, 0)

    def test_a_texture_seam_is_smoothed_and_another_layer_is_not_mixed_in(self):
        positions, normals, triangles = bent(30)

        def parts():
            return [dict(arrays=dict(positions=positions[k:k + 4], normals=normals[k:k + 4].astype(np.float32), triangles=triangles[:2]))
                    for k in (0, 4)]
        seam, layers = parts(), parts()
        self.assertEqual(merge_parts(seam, ['body', 'body']), 4)
        np.testing.assert_allclose(seam[0]['arrays']['normals'][1], seam[1]['arrays']['normals'][0])
        self.assertEqual(merge_parts(layers, ['body', 'metal layer']), 0)

    def test_the_option_is_on_and_left_out_of_the_key(self):
        self.assertTrue(ExportOptions().merge_normals)
        self.assertNotIn('merge_normals', ExportOptions().key())   # keys of earlier exports still match
        self.assertIs(ExportOptions(merge_normals=False).key()['merge_normals'], False)


@unittest.skipUnless(os.environ.get('RAC1_ISO'), 'RAC1_ISO is not set')
class DiscTests(unittest.TestCase):
    def test_the_blimp_is_smooth_only_with_the_option(self):
        from nwo.export.models import ModelExporter
        from nwo.games.ps2.source import Ps2Source
        with tempfile.TemporaryDirectory() as tmp:
            source = Ps2Source(os.environ['RAC1_ISO'], Path(tmp) / 'index', cache_dir='.cache/ps2_rac1')
            row = next(r for r in source.index['models'] if r['number'] == 795 and r['kind'] == 'moby')
            source.close()
            notes = {}
            for on in (True, False):
                exporter = ModelExporter(os.environ['RAC1_ISO'], Path(tmp) / str(on))
                result = exporter.export(row['key'], row['path'], ExportOptions(formats=('glb',), animations='none', merge_normals=on))
                notes[on] = [n for n in json.loads((Path(result['folder']) / 'export.json').read_text(encoding='utf-8'))['notes'] if 'share the normal' in n]
                exporter.close()
        self.assertEqual((len(notes[True]), notes[False]), (1, []))


if __name__ == '__main__':
    unittest.main()
