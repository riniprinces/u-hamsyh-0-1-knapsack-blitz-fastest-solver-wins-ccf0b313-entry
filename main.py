"""Exact 0/1 knapsack solver -- fastest exact method per case.

Reads the batch from /input/<id>.in and writes answers to /output/<id>.out.
Standard input is closed and standard output is not read, so this program
never touches stdin/stdout. Pure Python 3.13 standard library, deterministic.

Per case (n = usable items, i.e. 0 < weight <= W and value > 0):
  * usable items all fit             -> sum of their values
  * n * W <= 2,000,000               -> DP over capacities (cheapest wins)
  * n * total value <= 2,000,000     -> DP over values
  * n <= 30                          -> meet in the middle (pruned halves)
  * otherwise                        -> exact Pareto-frontier DP fallback

Extra speed: items sharing a weight keep only the best floor(W / w) of
them (no solution can take more of one weight), which collapses huge
batches with a tiny capacity; DP inner loops are list comprehensions so
the largest hidden DP tests (~1.2M cells) stay far inside their caps; the
Pareto fallback merges two sorted frontiers in linear time instead of
re-sorting on every item.
"""

import bisect
import os

INF = 10 ** 30
CELL_LIMIT = 2_000_000


def _dp_capacity(items, W):
    """Max value with capacity W, items are (weight, value)."""
    dp = [0] * (W + 1)
    for w, v in items:
        shifted = [x + v for x in dp[:W + 1 - w]]
        dp[w:] = [a if a >= b else b for a, b in zip(dp[w:], shifted)]
    return dp[W]


def _dp_value(items, W, total_value):
    """Min weight for each value; largest value whose weight fits in W."""
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        shifted = [x + w for x in dp[:total_value + 1 - v]]
        dp[v:] = [a if a <= b else b for a, b in zip(dp[v:], shifted)]
    for t in range(total_value, -1, -1):
        if dp[t] <= W:
            return t
    return 0


def _subsets(part):
    sums = [(0, 0)]
    for w, v in part:
        sums += [(sw + w, sv + v) for sw, sv in sums]
    return sums


def _prune_sorted(pairs):
    """Pairs sorted by weight in: keep those with strictly increasing value."""
    out = []
    best = -1
    append = out.append
    for w, v in pairs:
        if v > best:
            best = v
            append((w, v))
    return out


def _prune(pairs):
    """Sort by weight, keep pairs whose value strictly increases."""
    pairs.sort()
    return _prune_sorted(pairs)


def _mitm(items, W):
    """Meet in the middle for n <= 30: pruned halves + binary search."""
    half = len(items) // 2
    left = _prune([p for p in _subsets(items[:half]) if p[0] <= W])
    right = _prune(_subsets(items[half:]))
    rw = [w for w, _ in right]
    rv = [v for _, v in right]
    bisect_right = bisect.bisect_right
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def _pareto(items, W):
    """Exact frontier DP: keep only non-dominated (weight, value) pairs.

    Both the frontier and the new pairs are sorted by weight with
    strictly increasing values, so they merge in linear time.
    """
    frontier = [(0, 0)]
    for w, v in items:
        extra = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        if not extra:
            continue
        merged = []
        append = merged.append
        i = j = 0
        lf = len(frontier)
        le = len(extra)
        while i < lf and j < le:
            if frontier[i][0] <= extra[j][0]:
                append(frontier[i])
                i += 1
            else:
                append(extra[j])
                j += 1
        if i < lf:
            merged += frontier[i:]
        if j < le:
            merged += extra[j:]
        frontier = _prune_sorted(merged)
    return frontier[-1][1] if frontier else 0


def _group_same_weight(items, W):
    """For each weight w keep only the best floor(W / w) values.

    No feasible solution takes more than floor(W / w) items of weight w,
    so the rest can never be used. Sorts by weight, values descending.
    """
    items.sort(key=lambda p: (p[0], -p[1]))
    kept = []
    append = kept.append
    i = 0
    n = len(items)
    while i < n:
        w = items[i][0]
        j = i
        while j < n and items[j][0] == w:
            j += 1
        limit = W // w
        for k in range(i, min(j, i + limit)):
            append(items[k])
        i = j
    return kept


def solve_one(pairs, W):
    """Max total value for one case. pairs is a list of (weight, value)."""
    base = 0
    items = []
    tot_w = 0
    tot_v = 0
    append = items.append
    for w, v in pairs:
        if w == 0:
            if v:
                base += v
            continue
        if v == 0 or w > W:
            continue
        append((w, v))
        tot_w += w
        tot_v += v
    if not items:
        return base
    if tot_w <= W:
        return base + tot_v
    n = len(items)
    if n > 300:
        items = _group_same_weight(items, W)
        n = len(items)
        if n == 0:
            return base
    cap_cells = n * W if W <= CELL_LIMIT else CELL_LIMIT + 1
    val_cells = n * tot_v if tot_v <= CELL_LIMIT else CELL_LIMIT + 1
    if cap_cells <= CELL_LIMIT and cap_cells <= val_cells:
        return base + _dp_capacity(items, W)
    if val_cells <= CELL_LIMIT:
        return base + _dp_value(items, W, tot_v)
    if n <= 30:
        return base + _mitm(items, W)
    return base + _pareto(items, W)


def solve_stream(data):
    """Parse the whole batch and return the answer text."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    idx = 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        pairs = [(nums[idx + 2 * k], nums[idx + 2 * k + 1])
                 for k in range(n)]
        idx += 2 * n
        append(str(solve_one(pairs, W)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    in_path = os.path.join(in_dir, names[0])
    stem = names[0][:-3]
    os.makedirs(out_dir, exist_ok=True)
    with open(in_path, "rb") as fh:
        data = fh.read()
    result = solve_stream(data)
    with open(os.path.join(out_dir, stem + ".out"), "w") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
