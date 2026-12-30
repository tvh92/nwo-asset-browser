"""Jak and Daxter's art groups: the object file's links, skeletons, compressed clips, blend-shape tracks and what plays what.

Built files stand in for an install. The real-file tests read JAK1_OPENGOAL, the data folder of Jak 1 in an OpenGOAL install
(<install>/active/jak1/data), and skip without it. The comparison with OpenGOAL's own extractor is
Research/jak/probes/compare_anim.py.
"""
import os
from pathlib import Path
import re
import struct
import tempfile
import unittest

import numpy as np

from nwo.games.jak import anim, art, source as jak_source
from tests.test_jak_fr3 import level, zstd
from tests.test_jak_game import install

DATA = os.environ.get('JAK1_OPENGOAL')
TURN = (0, 0, 23170, 23170)     # a quarter turn about z, as stored


class Builder:
    """An object file: words, and where they point or name a type."""

    def __init__(self, slots):
        self.words, self.pointers, self.types = bytearray(32 + 4 * slots), [], {'art-group': [0]}
        self.point(8, self.text('test'))
        struct.pack_into('<i', self.words, 12, slots)

    def add(self, data, kind=None):
        """Data at the next 16 bytes, behind a word for the type; where it stands."""
        self.words += bytes(-len(self.words) % 16)
        at = len(self.words)
        if kind:
            self.types.setdefault(kind, []).append(at)
            data = bytes(4) + data
        self.words += data + bytes(-len(data) % 4)
        return at

    def point(self, at, target, basic=True):
        struct.pack_into('<I', self.words, at, target + 4 * basic)
        self.pointers.append(at)

    def text(self, value):
        return self.add(struct.pack('<I', len(value)) + value.encode() + b'\0', 'string')

    def skeleton(self, name, joints):
        """``joints``: (name, parent or None, bind pose as 16 stored numbers)."""
        at = self.add(bytes(28 + 4 * len(joints)), 'art-joint-geo')
        struct.pack_into('<i', self.words, at + 12, len(joints))
        self.point(at + 8, self.text(name))
        places = []
        for i, (joint, parent, bind) in enumerate(joints):
            places.append(self.add(struct.pack('<4xi4x16f', i, *bind), 'joint'))
            self.point(places[i] + 4, self.text(joint))
            if parent is not None:
                self.point(places[i] + 12, places[parent])
            self.point(at + 32 + 4 * i, places[i])
        return at

    def model(self, name, joints, shapes=0):
        at = self.add(bytes(16) + struct.pack('<i36xI', joints, shapes) + bytes(32), 'merc-ctrl')
        self.point(at + 8, self.text(name))
        return at

    def clip(self, name, group, joints, fixed, frames, slot=0, speed=0.5, shapes=None):
        """``fixed`` and ``frames``: the bytes behind their headers, made by ``streams``."""
        at = self.add(bytes(44 + 4 * len(joints)), 'art-joint-anim')
        struct.pack_into('<i4x3f', self.words, at + 12, len(joints), speed, 10.0, 2.0)
        struct.pack_into('<i', self.words, at + 36, slot)
        self.point(at + 8, self.text(name))
        self.point(at + 32, self.text(group))
        for i, joint in enumerate(joints):
            track = self.add(struct.pack('<4x2h', i, len(frames)), 'joint-anim-compressed')
            self.point(track + 4, self.text(joint))
            self.point(at + 48 + 4 * i, track)
        control = self.add(struct.pack('<3I', len(frames), len(fixed) // 16, len(frames[0]) // 16) + bytes(4 + 4 * len(frames)))
        self.point(at + 44, control, basic=False)
        for i, block in enumerate([fixed, *frames]):
            self.point(control + 12 + 4 * i, self.add(block), basic=False)
        if shapes is not None:
            self.point(at + 40, self.add(bytes(shapes)), basic=False)
        return at

    def finish(self, elements):
        for i, element in enumerate(elements):
            if element is not None:
                self.point(32 + 4 * i, element)
        self.words += bytes(-len(self.words) % 16)
        for places in self.types.values():
            for at in places:
                struct.pack_into('<I', self.words, at, art.NO_LINK)
        table, offset = bytearray(), 0
        for at in sorted(self.pointers):
            if at + 4 in self.pointers:
                continue        # counted by the last of its run
            first = at
            while first - 4 in self.pointers:
                first -= 4
            for count in ((first - offset) // 4, (at - first) // 4 + 1):
                table += b'\xff' * (count // 255) + bytes([count % 255])
            offset = at + 4
        table += b'\0'
        for name, places in self.types.items():
            table += b'\x80' + name.encode() + b'\0'
            offset = 0
            for at in places:
                step = at - offset
                size = 1 if step < 0x100 else 2 if step < 0x10000 else 3
                table += (step | size - 1).to_bytes(size, 'little') if step or size > 1 else b'\0'
                offset = at
            table += b'\0'
        table += b'\0'
        return struct.pack('<IIHxxI', art.NO_LINK, 0, 4, len(self.words)) + bytes(self.words) \
            + struct.pack('<IIH2x', art.NO_LINK, 0, 2) + bytes(table)


def streams(wide=b'', middle=b'', small=b'', header=b''):
    """A block of a clip: its header, where its three streams begin, and the streams, to a multiple of 16 bytes."""
    data = header + struct.pack('<4I', 0, len(wide), len(wide) + len(middle), 0) + wide + middle + small
    return data + bytes(-len(data) % 16)


def matrix(scale=1.0, move=0.0):
    return struct.pack('<16f', scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, scale, 0, move, 0, 0, 1)


BIND = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -4096, 0, 0, 1)
JOINTS = [('align', None, BIND), ('prejoint', None, BIND), ('main', 1, BIND), ('arm', 2, BIND)]
NAMES = [name for name, _parent, _bind in JOINTS]


def body(name='hero-lod0'):
    """A skeleton of four joints, a model on it and a clip of two frames: ``main`` is stored once but for its rotation, ``arm``
    has a wide translation for every frame. The first matrix is stored once, the second for every frame."""
    b = Builder(4)
    h = '<%dh'
    fixed = streams(matrix() + struct.pack('<4h', *TURN), struct.pack(h % 6, 1024, 0, 8192, 4096, 4096, 4096),
                    struct.pack(h % 3, 0, 4096, 4096), struct.pack('<16I', anim.TURNS | (anim.MOVES | anim.WIDE) << 4, *[0] * 13, 2, 2))
    frames = [streams(matrix(1.5, 4096 * i) + struct.pack('<4h', 0, 0, 0, w) + struct.pack('<2f', 4096 * i, 0), struct.pack('<f', 2048))
              for i, w in enumerate((32767, -32767))]
    elements = [b.skeleton(name, JOINTS), b.model(name, 2, 2),
                b.clip('hero-wave', 'hero', NAMES, fixed, frames, slot=2, shapes=(64, 192, 0, 128)), None]
    return b.finish(elements)


def still(b, name, joints=NAMES, group='hero', slot=0):
    n = len(joints) - 2
    fixed = streams(matrix() * 2 + struct.pack('<4h', 0, 0, 0, 32767) * n, struct.pack('<4h', 0, 0, 4096, 4096) * n,
                    struct.pack('<2h', 0, 4096) * n, struct.pack('<16I', *[0] * 14, n, 0))
    return b.clip(name, group, joints, fixed, [streams()], slot)


class ArtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = body()
        cls.group = art.read(cls.data)
        cls.skeleton, cls.model, cls.clip, cls.empty = cls.group.elements

    def test_the_elements(self):
        self.assertEqual((self.group.name, self.empty), ('test', None))
        self.assertEqual([(j.name, j.parent) for j in self.skeleton.joints], [('align', -1), ('prejoint', -1), ('main', 1), ('arm', 2)])
        self.assertEqual(self.skeleton.inverse_binds[3].tolist(), [[1, 0, 0, -1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])   # metres
        self.assertEqual((self.model.name, self.model.joints, self.model.shapes), ('hero-lod0', 2, 2))
        clip = self.clip
        self.assertEqual((clip.name, clip.group, clip.slot, list(clip.joints), clip.frames), ('hero-wave', 'hero', 2, NAMES, 2))
        self.assertEqual((clip.rate, clip.first, clip.step, clip.eyes_at), (30.0, 10.0, 2.0, None))
        self.assertAlmostEqual(clip.seconds, 1 / 30)

    def test_the_frames(self):
        found = anim.track(self.group, self.clip)
        self.assertEqual(found.matrices[:, 0].tolist(), [np.eye(4).tolist()] * 2)
        self.assertEqual(found.matrices[:, 1, 0].tolist(), [[1.5, 0, 0, 0], [1.5, 0, 0, 1]])
        self.assertEqual(found.translations.tolist(), [[[1, 0, 0], [0, 0, 0.5]], [[1, 0, 0], [1, 0, 0.5]]])
        self.assertEqual(found.scales[1].tolist(), [[2, 1, 1], [1, 1, 1]])
        np.testing.assert_allclose(found.rotations[:, 0], [[0, 0, 0, 1], [0, 0, 0, -1]], atol=1e-4)
        np.testing.assert_allclose(found.rotations[:, 1], [np.array(TURN) / 32768] * 2)

    def test_a_packed_clip_that_does_not_name_its_joints(self):
        # Jak II: one LZO stream for the part stored once and the frames behind it. This one holds literals alone.
        n = len(JOINTS) - 2
        fixed = streams(matrix() * 2 + struct.pack('<4h', 0, 0, 0, 32767) * n, struct.pack('<4h', 0, 0, 4096, 4096) * n,
                        struct.pack('<2h', 0, 4096) * n, struct.pack('<16I', *[0] * 14, n, 0))
        frame = streams()
        plain = fixed + frame * 3
        length = len(plain) - 18
        packed = b'\0' + bytes(length // 255) + bytes([length % 255]) + plain + b'\x11\0\0'
        b = Builder(2)
        skeleton = b.skeleton('foe-lod0', JOINTS)
        at = b.add(bytes(44), 'art-joint-anim')
        struct.pack_into('<i4x3f', b.words, at + 12, len(JOINTS), 0.5, 0.0, 1.0)
        b.point(at + 8, b.text('foe-idle'))
        b.point(at + 32, b.text('foe'))
        control = b.add(struct.pack('<2H2I', 3, art.PACKED, len(fixed) // 16, len(frame) // 16) + bytes(4))
        b.point(at + 44, control, basic=False)
        b.point(control + 12, b.add(packed), basic=False)
        b.point(at + 4, b.add(struct.pack('<h6x', 0) + bytes((64, 192, 128, 0, 64, 32, 64, 0)) * 2), basic=False)
        group = art.read(b.finish([skeleton, at]))
        clip = group.of(art.Clip)[0]
        self.assertEqual((clip.joints, clip.count, clip.frames, clip.packed), ((), 4, 3, True))
        self.assertEqual([s.name for s in art.fitting(group, clip)], ['foe-lod0'])
        found = anim.track(group, clip)
        self.assertEqual((found.translations.shape, found.scales.min(), found.scales.max()), ((3, 2, 3), 1, 1))
        self.assertEqual(anim.eyes(group, clip).tolist(), [[[0.5, -0.5, -1, 1, 0.5, 1]] * 2])

    def test_unpacking(self):
        packed = b'\x16abcde\xf0\0\x11\0\0'      # five literals, then eight bytes from five back
        self.assertEqual(art.lzo(b'..' + packed, 2, 16), b'abcdeabcdeabc' + bytes(3))    # filled up to the block
        for data, size, message in ((packed, 32, '13 bytes, not 32'), (packed, 8, 'damaged'), (packed[:7], 16, 'end early')):
            with self.assertRaisesRegex(ValueError, message):
                art.lzo(data, 0, size)

    def test_between_two_frames(self):
        found = anim.track(self.group, self.clip)
        matrices, translations, rotations, _scales = anim.sample(found, 0.25)
        self.assertEqual((matrices[1, 0, 3], translations[1, 0]), (0.25, 0.25))
        np.testing.assert_allclose(rotations[0], [0, 0, 0, 1])      # the far sign is the same rotation
        for frame, end in ((-3, 0), (9, 1)):
            self.assertEqual(anim.sample(found, frame)[1].tolist(), found.translations[end].tolist())

    def test_a_joint_moves_with_its_parents_scale_but_does_not_take_it_on(self):
        found = anim.track(self.group, self.clip)
        placed = anim.worlds(*anim.sample(found, 1), self.skeleton.parents)
        # prejoint: 1.5 times, 1 m along x. main: 1 m along, twice as long in x. arm: 1 m along main, a quarter turn.
        np.testing.assert_allclose(placed[2], [[3, 0, 0, 2.5], [0, 1.5, 0, 0], [0, 0, 1.5, 0], [0, 0, 0, 1]], atol=1e-4)
        np.testing.assert_allclose(placed[3], [[0, -1.5, 0, 5.5], [1.5, 0, 0, 0], [0, 0, 1.5, 0.75], [0, 0, 0, 1]], atol=1e-4)
        every = anim.worlds(found.matrices, found.translations, found.rotations, found.scales, self.skeleton.parents)
        np.testing.assert_allclose(every[1], placed, atol=1e-12)
        corner = anim.skins(self.skeleton, placed)[2] @ (1, 0, 0, 1)     # where main stands at rest
        np.testing.assert_allclose(corner, placed[2][:, 3])

    def test_a_parent_scaled_to_nothing_hides_its_children(self):
        found = anim.track(self.group, self.clip)
        found.scales[:, 0] = 0
        placed = anim.worlds(found.matrices, found.translations, found.rotations, found.scales, self.skeleton.parents)
        self.assertEqual(np.abs(placed[:, 3, :3, :3]).max(), 0)

    def test_blend_shapes(self):
        self.assertEqual(anim.shapes(self.group, self.clip, self.model.shapes).tolist(), [[0, 1], [-0.5, 0.5]])
        self.assertIsNone(anim.shapes(self.group, self.clip, 0))

    def test_damage_is_noticed(self):
        for cut in (8, 60, len(self.data) // 2, len(self.data) - 3):
            with self.assertRaises(ValueError):
                art.read(self.data[:cut])
        with self.assertRaisesRegex(ValueError, 'not a data object file'):
            art.read(b'\xff' * 4 + bytes(60))
        other = art.read(self.data)
        control = other.elements[2].at
        words = bytearray(other.object.words)
        struct.pack_into('<I', words, control + 8, 1)     # frames of one block, too short for what they hold
        other.object.words = bytes(words)
        with self.assertRaises(ValueError):
            anim.track(other, other.elements[2])


class RemapTests(unittest.TestCase):
    def data(self, rows, at=64):
        words = bytearray(64) + b''.join(struct.pack('<2I', *row) for row in rows)
        struct.pack_into('<2I', words, 52, at, len(rows))
        return struct.pack('<IIHHI', art.NO_LINK, 0, art.LINK_DATA, 0, len(words)) + words

    def test_the_levels_own_textures(self):
        rows = [(3 << 20 | 1 << 8, 9 << 20 | 7 << 8), (3 << 20 | 2 << 8, 9 << 20 | 8 << 8)]
        found = {3 << 16 | 1: 9 << 16 | 7, 3 << 16 | 2: 9 << 16 | 8}
        self.assertEqual(art.remap(self.data(rows)), found)
        self.assertEqual(art.remap(self.data([rows[0], *rows])), found)      # some levels have rows twice
        self.assertEqual(art.remap(self.data([], art.NO_LINK)), {})          # and some have no table
        with self.assertRaisesRegex(ValueError, 'out of order'):
            art.remap(self.data(rows[::-1]))


class FittingTests(unittest.TestCase):
    def names(self, group):
        return {clip.name: [s.name for s in art.fitting(group, clip)] for clip in group.of(art.Clip)}

    def test_which_skeleton_plays_a_clip(self):
        b = Builder(9)
        long = JOINTS + [('hand', 3, BIND)]
        group = art.read(b.finish([b.skeleton('wood', JOINTS), b.model('wood-lod0', 2), b.skeleton('iron', JOINTS),
                                   b.model('iron-lod0', 2), still(b, 'shared'), b.skeleton('barrel', JOINTS), still(b, 'barrel'),
                                   b.skeleton('robot', long), still(b, 'robot', [j[0] for j in long])]))
        self.assertEqual(self.names(group), {'shared': ['wood', 'iron'], 'barrel': ['barrel'], 'robot': ['robot']})
        self.assertEqual([art.carrier(group, model).name for model in group.of(art.Model)], ['wood', 'iron'])

    def test_clips_behind_all_skeletons(self):
        b = Builder(4)
        long = JOINTS + [('hand', 3, BIND)]
        group = art.read(b.finish([b.skeleton('a', JOINTS), b.skeleton('b', long), still(b, 'a'), still(b, 'b', [j[0] for j in long])]))
        self.assertEqual(self.names(group), {'a': ['a'], 'b': ['b']})


@unittest.skipUnless(zstd, 'no zstd')
class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = install(self.root / 'install')
        self.groups = self.data / 'decompiler_out/jak1/raw_obj'

    def open(self):
        source = jak_source.JakSource(self.data, self.root / 'out', cache_dir=self.root / 'cache')
        self.addCleanup(source.close)
        return source, source.resolve('models/crate')[0]

    def test_a_model_finds_its_clips_in_every_file(self):
        self.groups.mkdir(parents=True)
        name = jak_source.fr3.parse(level()).merc.models[0].name
        (self.groups / 'hero-ag.go').write_bytes(body(name))
        b = Builder(1)
        (self.groups / 'hero-ride+0-ag.go').write_bytes(b.finish([still(b, 'hero-ride', slot=1)]))
        (self.groups / 'bad-ag.go').write_bytes(b'nothing')
        source, key = self.open()
        rig = source.rig(key)
        self.assertEqual([(stem, clip.name) for stem, clip in rig.clips], [('hero-ride+0', 'hero-ride'), ('hero', 'hero-wave')])
        self.assertEqual((len(rig.skeleton.joints), rig.shapes), (4, 2))
        track, shapes = rig.track(1)
        self.assertEqual((track.translations.shape, shapes.shape), ((2, 2, 3), (2, 2)))
        self.assertEqual(rig.track(0)[1], None)
        self.assertIn('bad-ag.go is left out', source.warnings[0])

    def test_an_install_without_art_groups_is_said_once(self):
        source, key = self.open()
        self.assertIsNone(source.rig(key))
        self.assertIsNone(source.rig(key))
        self.assertEqual(len(source.warnings), 1)
        self.assertIn('no skeletons or animations', source.warnings[0])


@unittest.skipUnless(DATA and zstd, 'JAK1_OPENGOAL is not set')
class InstallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = jak_source.ArtLibrary(Path(DATA) / 'decompiler_out/jak1/raw_obj')

    def test_counts(self):
        library = self.library
        self.assertEqual((library.errors, len(library.files), len(library.models)), ([], 367, 681))
        for name, joints, clips, shapes in (('eichar-lod0', 83, 153, 14), ('sidekick-lod0', 49, None, 30), ('sage-lod0', None, 5, 30),
                                            ('yakow-lod0', None, 8, 0)):
            skeleton, model = library.models[name]
            self.assertEqual(model.shapes, shapes, name)
            if joints:
                self.assertEqual(len(skeleton.joints), joints, name)
            if clips:
                self.assertEqual(len(library.clips[name]), clips, name)

    def test_the_games_own_pairs_of_skeleton_and_clip(self):
        """Every ``defskelgroup`` names a skeleton and the clip it starts in."""
        checked = 0
        for path in (Path(DATA) / 'goal_src/jak1').rglob('*.gc'):
            for skeleton, clip in re.findall(r'\(defskelgroup\s+\S+\s+\S+\s+(\S+)-jg\s+(\S+)-ja\b', path.read_text('utf-8', 'replace')):
                rows = self.library.clips.get(skeleton)
                if rows is not None:
                    self.assertIn(clip, [row.name for _stem, row in rows], path.name)
                    checked += 1
        self.assertGreater(checked, 300)

    def test_the_sage_is_drawn_half_as_large_again(self):
        group = self.library.group('sage')
        found = anim.track(group, group.of(art.Clip)[0])
        np.testing.assert_allclose(found.matrices[0, 1], np.diag((1.5, 1.5, 1.5, 1)), atol=1e-3)


if __name__ == '__main__':
    unittest.main()
