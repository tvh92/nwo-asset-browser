"""Gallery layout maths, image cache, selection and queue rules (no Tk)."""
from dataclasses import dataclass
import unittest

from nwo.app import gallery as g


@dataclass(frozen=True)
class Rec:
    model_id: str
    archive_path: str = 'a/b/thing.model'
    used_by: str = ''


class LayoutTests(unittest.TestCase):
    def test_columns_and_rows(self):
        self.assertEqual(g.column_count(700, 216), 3)
        self.assertEqual(g.column_count(100, 216), 1)       # never zero columns
        self.assertEqual((g.row_count(0, 3), g.row_count(7, 3), g.row_count(9, 3)), (0, 3, 3))

    def test_visible_rows_with_overscan(self):
        # 100 rows of 50 px, 200 px viewport at offset 500 -> rows 10..13 visible
        self.assertEqual(g.visible_rows(500, 200, 50, 100, overscan=0), (10, 14))
        self.assertEqual(g.visible_rows(500, 200, 50, 100, overscan=1), (9, 15))
        self.assertEqual(g.visible_rows(0, 200, 50, 100, overscan=1), (0, 5))
        self.assertEqual(g.visible_rows(4900, 200, 50, 100, overscan=1), (97, 100))
        self.assertEqual(g.visible_rows(0, 200, 50, 0), (0, 0))
        self.assertEqual(g.visible_rows(520, 200, 50, 100, overscan=0), (10, 15))   # partial rows count

    def test_visible_tiles_clamp_to_total(self):
        self.assertEqual(g.visible_tiles(0, 100, 50, 3, 7, overscan=0), (0, 6))
        self.assertEqual(g.visible_tiles(100, 400, 50, 3, 7, overscan=0), (6, 7))
        self.assertEqual(g.visible_tiles(0, 100, 50, 3, 0), (0, 0))

    def test_tile_at(self):
        args = dict(cell_width=100, cell_height=50, columns=3, total=7)
        self.assertEqual(g.tile_at(10, 10, 0, **args), 0)
        self.assertEqual(g.tile_at(250, 10, 0, **args), 2)
        self.assertEqual(g.tile_at(10, 10, 100, **args), 6)       # scrolled two rows
        self.assertIsNone(g.tile_at(150, 10, 100, **args))        # beyond the last tile
        self.assertIsNone(g.tile_at(310, 10, 0, **args))          # right of the grid
        self.assertIsNone(g.tile_at(-5, 10, 0, **args))

    def test_scroll_to_show(self):
        self.assertEqual(g.scroll_to_show(0, 200, 300, 100, 3), 0)        # above: scroll up to it
        self.assertEqual(g.scroll_to_show(9, 0, 300, 100, 3), 100)        # below: align its bottom edge
        self.assertEqual(g.scroll_to_show(4, 100, 300, 100, 3), 100)      # already visible


class ChunkBangleFilterTests(unittest.TestCase):
    def test_chunk_and_bangle_folders_match(self):
        for path in ('character/enemy/enm_chomper/enm_chomper_chunks_set/enm_chomper_chunks_07.model',
                     'character/enemy/enm_warbot_v4/enm_warbot_v4_chunks_set/part.model',
                     'vehicle/veh_victor/veh_victor_ship_engine_chunk_set/part.model',
                     'character/enemy/enm_peckbot/bangle_set/enm_peckbot_bangle_02_chunk/part.model',
                     'character/enemy/enm_extermibot/chunk/enm_extermibot_chunk_head.model',
                     'environment/global/gameplay/gbl_gp_crate_bolt_chunks_set_01/gbl_gp_crate_bolt_chunk08/gbl_gp_crate_bolt_chunk08.model'):
            with self.subTest(path=path):
                self.assertTrue(g.is_chunk_or_bangle(Rec('x', path)))

    def test_chunks_in_file_name_match(self):
        self.assertTrue(g.is_chunk_or_bangle(Rec('x', 'enm/enm_sandshark_spawner_chunks_art.model')))

    def test_other_folders_do_not_match(self):
        for path in ('character/enemy/enm_warbot_v4/enm_warbot_v4.model',
                     'character/enemy/enm_chomper/enm_chomper_chunk_death.model',
                     'character/hero/hero_ratchet/bangle_set_old/part.model'):
            with self.subTest(path=path):
                self.assertFalse(g.is_chunk_or_bangle(Rec('x', path)))


class CacheTests(unittest.TestCase):
    def test_lru_is_bounded_and_evicts_least_recently_used(self):
        cache = g.ImageCache(3)
        for key in 'abcd':
            cache.put(key, key.upper())
        self.assertEqual(len(cache), 3)
        self.assertNotIn('a', cache)
        self.assertEqual(cache.get('b'), 'B')     # touch b: c is now the oldest
        cache.put('e', 'E')
        self.assertEqual(sorted(cache.items), ['b', 'd', 'e'])

    def test_thousands_of_tiles_stay_bounded(self):
        cache = g.ImageCache()
        for number in range(5000):
            cache.put(number, object())
        self.assertEqual(len(cache), g.IMAGE_CACHE_SIZE)

    def test_discard_and_clear(self):
        cache = g.ImageCache(5)
        cache.put('a', 1)
        cache.discard('a')
        cache.discard('missing')
        self.assertEqual(len(cache), 0)


class TextTests(unittest.TestCase):
    def test_elide(self):
        self.assertEqual(g.elide('short', len, 10), 'short')
        out = g.elide('a_rather_long_model_name', len, 10)
        self.assertLessEqual(len(out), 10)
        self.assertTrue(out.endswith('…'))
        self.assertEqual(g.elide('abc', lambda s: 99, 5), '…')

    def test_display_name(self):
        self.assertEqual(g.display_name(Rec('1', 'x/y/npc_qwark_robot.model', 'Qwark, Other')), 'npc_qwark_robot')
        self.assertEqual(g.display_name(Rec('1', 'rc1/mobys/moby0/moby-0_lod0.model')), 'moby-0_lod0')
        # A model referenced by several actors keeps its own name (springbot is used by the bridgebot actor too).
        self.assertEqual(g.display_name(Rec('1', 'equipment/gadget/gdgt_clank_springbot/gdgt_clank_springbot.model',
                                            'gdgt_clank_bridgebot, gdgt_clank_springbot')), 'gdgt_clank_springbot')
        self.assertEqual(g.display_name(Rec('1', 'rc1/mobys/moby12/moby-12.model', 'Qwark')), 'Qwark')


class SelectionTests(unittest.TestCase):
    def test_many_selected_models_are_shown(self):
        sel = [Rec('1'), Rec('2')]
        records, kind, total = g.choose_records(sel, [Rec('9')], set())
        self.assertEqual((records, kind, total), (sel, 'selection', 2))

    def test_single_selection_inside_the_shown_list_keeps_it(self):
        self.assertEqual(g.choose_records([Rec('2')], [Rec('9')], {'1', '2'})[1], 'keep')

    def test_single_or_no_selection_outside_the_list_shows_the_search_results(self):
        filtered = [Rec(str(n)) for n in range(5)]
        records, kind, total = g.choose_records([Rec('77')], filtered, {'1'})
        self.assertEqual((len(records), kind, total), (5, 'filter', 5))
        self.assertEqual(g.choose_records([], filtered, set())[1], 'filter')

    def test_every_search_result_is_shown_and_loose_records_ignored(self):
        filtered = [Rec(str(n)) for n in range(12000)] + [object()]
        records, kind, total = g.choose_records([], filtered, set())
        self.assertEqual((len(records), total), (12000, 12000))


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.records = [Rec(str(n)) for n in range(10)]

    def test_visible_missing_first_then_after_then_before(self):
        ready = {'4', '6'}
        queue = g.render_queue(self.records, lambda m: m in ready, 3, 6)
        self.assertEqual(queue, ['3', '5', '7', '8', '9', '0', '1', '2'])

    def test_limit(self):
        self.assertEqual(g.render_queue(self.records, lambda m: False, 5, 7, limit=3), ['5', '6', '7'])

    def test_thumbnails_far_from_the_view_wait(self):
        records = [Rec(str(n)) for n in range(12000)]
        near = {str(n) for n in range(5000 - g.RENDER_BEHIND, 5020 + g.RENDER_AHEAD)}
        self.assertEqual(set(g.render_queue(records, lambda m: False, 5000, 5020, limit=12000)), near)

    def test_nothing_missing(self):
        self.assertEqual(g.render_queue(self.records, lambda m: True, 0, 4), [])

    def test_restart_only_when_visible_tiles_are_not_near_the_front_of_the_queue(self):
        pending = [str(n) for n in range(500)]
        self.assertFalse(g.needs_restart([], pending))
        self.assertFalse(g.needs_restart(['0', '5'], pending))
        self.assertTrue(g.needs_restart(['0', '300'], pending))
        self.assertTrue(g.needs_restart(['0'], []))


class WatchdogTests(unittest.TestCase):
    def test_stalled_names_the_model_past_the_limit(self):
        self.assertIsNone(g.stalled(None, 1000.0))
        self.assertIsNone(g.stalled(('m', 100.0), 100.0 + g.STALL_SECONDS - 1))
        self.assertEqual(g.stalled(('m', 100.0), 100.0 + g.STALL_SECONDS), 'm')
        self.assertEqual(g.stalled(('m', 0.0), 5.0, limit=5), 'm')



class VariantTileTests(unittest.TestCase):
    VARIANTS = {'1': [[4, 'Maynard', []], [5, 'Monk_Gen_1', ['Monk_Alias']]]}

    def keys(self, records, variants, **kwargs):
        return [tile.key for tile in g.build_tiles(records, variants, **kwargs)]

    def test_variants_follow_their_model(self):
        records = [Rec('1'), Rec('2')]
        tiles = g.build_tiles(records, self.VARIANTS)
        self.assertEqual([t.key for t in tiles], ['1', '1@4', '1@5', '2'])
        self.assertEqual([t.variant for t in tiles], ['', 'Maynard', 'Monk_Gen_1', ''])
        self.assertEqual([t.model_id for t in tiles], ['1', '1', '1', '2'])

    def test_search_picks_the_matching_variants_by_name_or_alias(self):
        records = [Rec('1', 'npc/npc_helper_bot.model')]
        for terms in (['maynard'], ['helper', 'maynard']):
            self.assertEqual(self.keys(records, self.VARIANTS, terms=terms), ['1', '1@4'])
        self.assertEqual(self.keys(records, self.VARIANTS, terms=['monk_alias']), ['1', '1@5'])
        self.assertEqual(self.keys(records, self.VARIANTS, terms=['helper']), ['1', '1@4', '1@5'])   # the model matches
        self.assertEqual(self.keys(records, self.VARIANTS, terms=['maynard', 'monk']), ['1'])

    def test_hidden_variants_show_when_searched(self):
        records = [Rec('1')]
        self.assertEqual(self.keys(records, self.VARIANTS, show=False), ['1'])
        self.assertEqual(self.keys(records, self.VARIANTS, show=False, terms=['maynard']), ['1', '1@4'])

    def test_many_variants_fold_into_one_tile(self):
        variants = {'1': [[n, f'Civilian_{n}', []] for n in range(1, 121)]}
        tiles = g.build_tiles([Rec('1')], variants)
        self.assertEqual(len(tiles), 2 + g.VARIANT_CAP)
        self.assertEqual((tiles[-1].more, tiles[-1].key), (120 - g.VARIANT_CAP, None))
        opened = g.build_tiles([Rec('1')], variants, expanded={'1'})
        self.assertEqual((len(opened), opened[-1].more), (122, -1))
        self.assertEqual(len(g.build_tiles([Rec('1')], variants, terms=['civilian'])), 121)   # a search shows its matches
        few = {'1': variants['1'][:g.VARIANT_CAP + 1]}
        self.assertFalse(any(t.more for t in g.build_tiles([Rec('1')], few)))                 # never "+1 variants"

    def test_render_queue_uses_thumbnail_keys_and_skips_fold_tiles(self):
        tiles = [g.Tile(Rec('1')), g.Tile(Rec('1'), 4, 'Maynard'), g.Tile(Rec('1'), more=3)]
        self.assertEqual(g.render_queue(tiles, lambda key: False, 0, 3), ['1', '1@4'])

if __name__ == '__main__':
    unittest.main()
