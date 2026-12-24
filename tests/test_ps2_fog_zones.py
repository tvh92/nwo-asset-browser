"""The gateways between which a level's fog changes."""
import struct
import unittest

import numpy as np

from nwo.games.ps2 import fog_zones

OWN = dict(colour=[0, 0, 0], near=1.0, far=2.0, near_keep=1.0, far_keep=0.0)


def gateway():
    """A gameplay file with one gateway: a box from 90 to 110 along x, 10 wide and high around (100, 0, 0)."""
    inward = np.linalg.inv(np.array([(10, 0, 0, 0), (0, 5, 0, 0), (0, 0, 5, 0), (100, 0, 0, 1)], float)).astype('<f4')
    row = bytearray(0x80)
    row[:0x40] = inward.tobytes()
    struct.pack_into('<I4B4B8f', row, 0x50, 2, 0, 0, 0, 0, 255, 255, 255, 0, 10, 0, 100, 1, 30, 0.5, 200, 0.5)
    return bytes(0x80) + struct.pack('<i', 0x90) + bytes(12) + struct.pack('<4i', 1, 0, 0, 0) + bytes(16) + bytes(row)


class FogZoneTests(unittest.TestCase):
    def test_the_fog_runs_from_one_side_to_the_other(self):
        zones = fog_zones.Zones(gateway(), OWN)
        self.assertEqual(len(zones.gates), 1)
        middle = zones.at((100, 0, 0))
        self.assertAlmostEqual(middle['near'], 20, places=3)
        self.assertAlmostEqual(middle['far'], 150, places=3)
        self.assertAlmostEqual(middle['far_keep'], 0.25, places=3)

    def test_it_stays_as_it_was_behind_the_gateway(self):
        zones = fog_zones.Zones(gateway(), OWN)
        zones.at((109, 0, 0))
        left = zones.at((111, 0, 0))
        self.assertGreater(left['near'], 28)

    def test_a_jump_takes_the_side_of_the_nearest_gateway_or_the_levels_own(self):
        zones = fog_zones.Zones(gateway(), OWN)
        self.assertAlmostEqual(zones.at((130, 0, 0))['near'], 30, places=3)
        self.assertAlmostEqual(zones.at((70, 0, 0))['near'], 10, places=3)
        self.assertIs(zones.at((300, 0, 0)), OWN)


if __name__ == '__main__':
    unittest.main()
