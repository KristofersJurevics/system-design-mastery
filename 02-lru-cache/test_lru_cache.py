"""Tests for lru_cache.py."""

from __future__ import annotations

import random
import unittest

from lru_cache import LRUCache


class LRUCacheTest(unittest.TestCase):
    def test_get_returns_what_put_stored(self) -> None:
        cache: LRUCache[str, int] = LRUCache(capacity=2)
        cache.put("a", 1)
        self.assertEqual(cache.get("a"), 1)

    def test_a_miss_returns_the_default(self) -> None:
        cache: LRUCache[str, int] = LRUCache(capacity=2)
        self.assertIsNone(cache.get("missing"))
        self.assertEqual(cache.get("missing", -1), -1)

    def test_when_full_the_least_recently_used_key_is_evicted(self) -> None:
        cache: LRUCache[str, int] = LRUCache(capacity=2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.put("c", 3), ("a", 1))
        self.assertNotIn("a", cache)

    def test_reading_a_key_protects_it_from_eviction(self) -> None:
        # This is what makes it LRU and not FIFO: "a" was inserted first but used most recently.
        cache: LRUCache[str, int] = LRUCache(capacity=2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")
        self.assertEqual(cache.put("c", 3), ("b", 2))
        self.assertIn("a", cache)

    def test_updating_a_key_refreshes_it_and_evicts_nothing(self) -> None:
        cache: LRUCache[str, int] = LRUCache(capacity=2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertIsNone(cache.put("a", 10))
        self.assertEqual(len(cache), 2)
        self.assertEqual(cache.put("c", 3), ("b", 2))
        self.assertEqual(cache.get("a"), 10)

    def test_capacity_one_keeps_only_the_latest_key(self) -> None:
        cache: LRUCache[str, int] = LRUCache(capacity=1)
        cache.put("a", 1)
        self.assertEqual(cache.put("b", 2), ("a", 1))
        self.assertEqual(list(cache.keys()), ["b"])

    def test_membership_check_does_not_change_recency(self) -> None:
        cache: LRUCache[str, int] = LRUCache(capacity=2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertIn("a", cache)  # must not count as a use
        self.assertEqual(cache.put("c", 3), ("a", 1))

    def test_hits_misses_and_hit_rate_are_counted(self) -> None:
        cache: LRUCache[str, int] = LRUCache(capacity=2)
        self.assertEqual(cache.hit_rate, 0.0)  # no lookups yet: no division by zero
        cache.put("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("b")
        self.assertEqual((cache.hits, cache.misses), (2, 1))
        self.assertAlmostEqual(cache.hit_rate, 2 / 3)

    def test_invalid_capacity_raises_value_error(self) -> None:
        # 2.5 must raise too: accepted, it would never equal the entry count, so nothing evicts.
        for capacity in (0, -1, 2.5):
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    LRUCache(capacity=capacity)

    def test_matches_a_brute_force_model_on_random_operations(self) -> None:
        # The property: after any sequence of gets and puts, the cache holds exactly the
        # `capacity` most recently used keys, in recency order. We check it against a slow but
        # obviously-correct model: a plain list, most recent first.
        rng = random.Random(7)
        cache: LRUCache[int, int] = LRUCache(capacity=4)
        model: list[int] = []
        for step in range(2000):
            key = rng.randrange(10)
            if rng.random() < 0.5:
                cache.put(key, step)
                if key in model:
                    model.remove(key)
                model.insert(0, key)
                del model[4:]
            elif cache.get(key) is not None:
                model.remove(key)
                model.insert(0, key)
            self.assertEqual(list(cache.keys()), model)


if __name__ == "__main__":
    unittest.main()
