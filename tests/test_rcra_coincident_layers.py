"""Blended layers lying on an opaque surface are lifted off it in the exported .blend (rcra_blender.lift_coincident_layers)."""
import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLENDER = os.environ.get('RC2016_BLENDER') or r'C:\Program Files\Blender Foundation\Blender 5.0\blender.exe'


@unittest.skipUnless(os.path.isfile(BLENDER), 'Blender is not installed')
class CoincidentLayerTests(unittest.TestCase):
    def test_only_blended_faces_on_the_surface_move(self):
        script = textwrap.dedent('''
            import json, sys, bpy
            sys.path.insert(0, ROOT)
            from nwo.export import rcra_blender as R
            out = sys.argv[sys.argv.index('--') + 1]

            def quad(x, z0, z1):   # from height z0 at y = 0 to z1 at y = 0.1
                return [(x, 0, z0), (x + 0.1, 0, z0), (x + 0.1, 0.1, z1), (x, 0.1, z1)]
            points = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
            points += quad(0.0, 0, 0) + quad(0.3, 0.01, 0.01) + quad(0.6, 0, 0.1)   # on it, above it, standing on it
            faces = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)]
            mesh = bpy.data.meshes.new('m')
            mesh.from_pydata(points, [], faces)
            for name, mode in (('leather', 'opaque'), ('stitches', 'blended')):
                material = bpy.data.materials.new(name)
                material['rc_rcra_blend'] = mode
                mesh.materials.append(material)
            for face in mesh.polygons[1:]:
                face.material_index = 1
            obj = bpy.data.objects.new('o', mesh)
            obj.scale = (2, 2, 2)
            bpy.context.scene.collection.objects.link(obj)
            obj.shape_key_add(name='Basis')
            key = obj.shape_key_add(name='smile')
            for point in key.data:
                point.co.x += 0.5
            bpy.context.view_layer.update()
            count = R.lift_coincident_layers()
            json.dump(dict(count=count, lift=R.LAYER_LIFT, before=points, after=[list(v.co) for v in mesh.vertices],
                           key=[list(p.co) for p in key.data]), open(out, 'w'))
        ''').replace('ROOT', repr(str(ROOT)))
        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp) / 'lift_test.py', Path(tmp) / 'out.json'
            path.write_text(script)
            env = dict(os.environ, PYTHONPATH=str(ROOT), BLENDER_USER_RESOURCES=str(Path(tmp) / 'user'))
            run = subprocess.run([BLENDER, '--background', '--factory-startup', '--python-exit-code', '1', '--python',
                                  str(path), '--', str(out)], capture_output=True, text=True, env=env, timeout=600)
            self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr[-2000:])
            result = json.loads(out.read_text())
        self.assertEqual(result['count'], 4)
        for index, (before, after, key) in enumerate(zip(result['before'], result['after'], result['key'])):
            lift = result['lift'] / 2 if 4 <= index < 8 else 0.0   # the object is scaled by 2: the lift is in metres
            for got, shift in ((after, 0.0), (key, 0.5)):
                for value, want in zip(got, (before[0] + shift, before[1], before[2] + lift)):
                    self.assertAlmostEqual(value, want, places=6, msg='vertex %d' % index)


if __name__ == '__main__':
    unittest.main()
