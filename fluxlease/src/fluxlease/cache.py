"""Full-block prefix cache. Interning gives collision-free chain IDs within a trace."""

from collections import Counter, OrderedDict

B = 16


class BlockChain:
    def __init__(self):
        self.ids = {}

    def extend(self, signatures, parent=None):
        result = []
        for sig in signatures:
            parent = self.ids.setdefault((parent, sig), len(self.ids))
            result.append(parent)
        return tuple(result)


def prefix_tokens(block_ids, resident):
    for i, b in enumerate(block_ids):
        if b not in resident:
            return B * i
    return B * len(block_ids)


class KVCache:
    """Caller supplies complete root-to-tip chains. Sizes round down to whole blocks.

    Idle order is oldest first. Release suffix before prefix to break recency
    ties in favor of the more reusable ancestors. A shrink may temporarily
    exceed budget when pinned, and blocks new admissions until pins drain.
    """

    def __init__(self, capacity_tokens, mode="flat_lru", on_evict=None):
        if mode not in ("flat_lru", "radix_lru"):
            raise ValueError(mode)
        self.mode = mode
        self.refs = {}
        self.idle = OrderedDict()
        self.parents = {}
        self.children = Counter()
        self.hit_tokens = self.evictions = self.reserved = 0
        self.on_evict = on_evict
        self.resize(capacity_tokens)

    def match_prefix_tokens(self, block_ids):
        # Lookups are read-only, including speculative oracle lookups.
        return prefix_tokens(block_ids, self.refs)

    def snapshot_cached_blocks(self):
        return frozenset(self.refs)

    def resize(self, capacity_tokens):
        if capacity_tokens < 0:
            raise ValueError("negative capacity")
        self.capacity_tokens = capacity_tokens
        self._trim()

    def _trim(self):
        radix = self.mode == "radix_lru"
        while len(self.refs) + self.reserved > self.capacity_tokens // B and self.idle:
            if radix:
                # Scan in actual recency order, including newly exposed leaves.
                b = next((k for k in self.idle if not self.children[k]), None)
                if b is None:  # remaining idle nodes are ancestors of pins
                    break
                parent = self.parents.pop(b)
                if parent is not None:
                    self.children[parent] -= 1
                self.children.pop(b, None)
                del self.idle[b]
            else:
                b, _ = self.idle.popitem(last=False)
            del self.refs[b]
            self.evictions += 1
            if self.on_evict:
                self.on_evict(b)

    def admit_and_pin(self, block_ids, reserve=0):
        """Atomically admit prompt and reserve private decode space or raise BufferError."""
        hits = self.match_prefix_tokens(block_ids)
        pinned = len(self.refs) - len(self.idle)
        needed = len(block_ids) - sum(1 for b in block_ids if self.refs.get(b))
        if pinned + self.reserved + needed + reserve > self.capacity_tokens // B:
            raise BufferError("insufficient unpinned blocks")
        self.hit_tokens += hits
        self.reserved += reserve
        parent = None
        radix = self.mode == "radix_lru"
        for b in block_ids:
            n = self.refs.get(b)
            if n == 0:
                del self.idle[b]
            elif n is None:
                if radix:
                    self.parents[b] = parent
                    if parent is not None:
                        self.children[parent] += 1
                n = 0
            self.refs[b] = n + 1
            parent = b
        self._trim()
        return hits

    def unpin(self, block_ids):
        for b in reversed(block_ids):
            self.refs[b] -= 1
            if self.refs[b] == 0:
                self.idle[b] = None
        self._trim()

    def finish(self, prompt, output, reserve):
        """Materialize completed decode blocks, including during a capacity shock."""
        self.reserved -= reserve
        parent = prompt[-1] if prompt else None
        for b in output:
            n = self.refs.get(b)
            if n == 0:
                del self.idle[b]
            elif n is None:
                if self.mode == "radix_lru":
                    self.parents[b] = parent
                    if parent is not None:
                        self.children[parent] += 1
                n = 0
            self.refs[b] = n + 1
            parent = b
        self.unpin(output)
        self.unpin(prompt)
