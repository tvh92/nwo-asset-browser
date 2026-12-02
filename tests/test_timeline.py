"""The sequential clip timeline (nwo.pipeline.timeline): exact common clocks and the scaled fallback."""
import unittest
from fractions import Fraction

from nwo.pipeline.timeline import nla_sample_bounds, timeline


def _entries(*clips):
    return [dict(action=f'a{i}', name=f'clip {i}', kind='absolute skeletal', fps=fps, frames=frames)
            for i, (fps, frames) in enumerate(clips)]


class TimelineTests(unittest.TestCase):
    def test_mixed_rates_share_their_least_common_multiple(self):
        intervals, fps = timeline(_entries((30, 10), (12, 4), (330 / 29, 3)))
        self.assertEqual(fps, 660.0)
        self.assertEqual([i['sample_step'] for i in intervals], [22, 55, 58])
        self.assertEqual([i['start'] for i in intervals], [1, 221, 441])
        self.assertEqual(intervals[-1]['end_exclusive'], 441 + 3 * 58)

    def test_no_holdable_clock_fails_without_the_fallback(self):
        rates = [Fraction(330, 29), Fraction(350, 31), Fraction(390, 37), Fraction(12)]   # clock 150,150 fps
        clips = _entries(*((float(r), 5) for r in rates))
        with self.assertRaisesRegex(ValueError, 'no timing resampling'):
            timeline(clips)
        intervals, fps = timeline(clips, scaled_fps=60)
        self.assertEqual(fps, 60.0)
        for interval, rate in zip(intervals, rates):
            self.assertAlmostEqual(interval['sample_step'], 60 / rate)
            span = interval['end_exclusive'] - interval['start']
            self.assertEqual(span, -(-5 * 60 * rate.denominator // rate.numerator))   # ceil: whole frames
            self.assertLessEqual(interval['nla_end'], interval['end_exclusive'])
        self.assertTrue(all(b['start'] == a['end_exclusive'] for a, b in zip(intervals, intervals[1:])))

    def test_fallback_keeps_integral_steps_when_the_clock_fits(self):
        intervals, fps = timeline(_entries((30, 2), (12, 2)), scaled_fps=60)
        self.assertEqual(fps, 60.0)
        self.assertEqual([i['sample_step'] for i in intervals], [2, 5])

    def test_sample_bounds(self):
        self.assertEqual(nla_sample_bounds(1, 4, 3), (4.0, 10.0))
        self.assertEqual(nla_sample_bounds(1, 1, 2), (1.5, 2.0))
        self.assertAlmostEqual(nla_sample_bounds(1, 4, 2.5)[1], 8.5)
        with self.assertRaises(ValueError):
            nla_sample_bounds(1, 4, 0)


if __name__ == '__main__':
    unittest.main()
