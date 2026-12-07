"""An LRU cache with O(1) get and put, built from a hash map and a doubly linked list.

A *cache* keeps a small copy of data that is slow to fetch (from a database, disk, or another
service) so the next request for it is fast. Memory is limited, so when the cache is full it must
*evict* (throw away) something. LRU, "least recently used", evicts the entry nobody has touched
for the longest time, betting that what was used recently will be used again soon.

Reading order:
    1. _Node     - one entry in the recency list.
    2. LRUCache  - the dict for O(1) lookup, the list for O(1) "who is oldest?".

Terms used below:
    hit       - the key was in the cache.
    miss      - it wasn't; the caller has to fetch it the slow way.
    O(1)      - takes the same time whether the cache holds 10 entries or 10 million.
    sentinel  - a dummy node at each end of the list, so inserts and removals never have to
                check "am I at the edge?".
"""

from __future__ import annotations

from typing import Generic, Hashable, Iterator, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class _Node(Generic[K, V]):
    # __slots__ stops Python giving every node its own dict, which saves memory per entry.
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: K, value: V) -> None:
        self.key = key
        self.value = value
        # A new node points at itself, so prev/next are never None and need no None checks.
        self.prev: _Node[K, V] = self
        self.next: _Node[K, V] = self


class LRUCache(Generic[K, V]):
    """Holds at most `capacity` entries. When full, `put` evicts the least recently used one.

    Recency order lives in a doubly linked list: most recent next to `_head`, least recent next
    to `_tail`. The dict maps each key straight to its node, so finding an entry, moving it to the
    front, and dropping the oldest one are all O(1). No step ever walks the list.
    """

    def __init__(self, capacity: int) -> None:
        # A float capacity (e.g. from memory / entry_size) would never equal len(self._map),
        # so the cache would never evict; reject anything that is not a whole number up front.
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError(f"capacity must be a whole number >= 1, got {capacity!r}")
        self.capacity = capacity
        self.hits = 0
        self.misses = 0
        self._map: dict[K, _Node[K, V]] = {}
        # Sentinels hold no data. With them, every real node always has a prev and a next.
        self._head: _Node = _Node(None, None)
        self._tail: _Node = _Node(None, None)
        self._head.next = self._tail
        self._tail.prev = self._head

    # ---- linked-list plumbing: each is a handful of pointer swaps, so O(1) ----

    def _unlink(self, node: _Node[K, V]) -> None:
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node: _Node[K, V]) -> None:
        node.prev = self._head
        node.next = self._head.next
        self._head.next.prev = node
        self._head.next = node

    # ---- public API ----

    def get(self, key: K, default: V | None = None) -> V | None:
        """Return the value for `key` and mark it most recently used, or `default` on a miss."""
        node = self._map.get(key)
        if node is None:
            self.misses += 1
            return default
        self.hits += 1
        # Reading counts as "using": move it to the front so it is evicted last.
        self._unlink(node)
        self._push_front(node)
        return node.value

    def put(self, key: K, value: V) -> tuple[K, V] | None:
        """Insert or update `key`. Returns the (key, value) evicted to make room, if any."""
        node = self._map.get(key)
        if node is not None:
            node.value = value
            self._unlink(node)
            self._push_front(node)
            return None
        evicted = None
        if len(self._map) >= self.capacity:
            # The node just before the tail sentinel is the least recently used.
            oldest = self._tail.prev
            self._unlink(oldest)
            del self._map[oldest.key]
            evicted = (oldest.key, oldest.value)
        node = _Node(key, value)
        self._map[key] = node
        self._push_front(node)
        return evicted

    def keys(self) -> Iterator[K]:
        """Keys from most to least recently used. O(n); for display and tests only."""
        node = self._head.next
        while node is not self._tail:
            yield node.key
            node = node.next

    @property
    def hit_rate(self) -> float:
        lookups = self.hits + self.misses
        return self.hits / lookups if lookups else 0.0

    def __len__(self) -> int:
        return len(self._map)

    def __contains__(self, key: object) -> bool:
        # A plain membership check. Deliberately does NOT count as a use or move the entry.
        return key in self._map
