#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for make.fun's Knapsack Blitz.

Reads the batch of cases from /input/<id>.in (the only file in /input) and
writes one maximum total value per case to /output/<id>.out.

Every case meets at least one of four bounds, so per case the solver picks
the cheapest exact method for that case:
  * every usable item fits -> their total value;
  * n * W small -> DP over capacities;
  * n * total value small -> DP over values (min weight per value);
  * n small -> meet in the middle.
Both DPs run their inner loop as one list comprehension over zipped
snapshots, so the per-cell work stays in C-level iteration, not a
Python-level loop.

Stdlib only, no network, deterministic: the same answers every run.
"""

import os
from bisect import bisect_right

INF = 10 ** 19  # larger than any possible total weight (<= 2*10**16); int, not float, so int.__add__ works on it


def dp_capacity(items, W):
    """Max value with capacity W; items are (weight, value)."""
    dp = [0] * (W + 1)
    for w, v in items:
        seg = dp[w:]
        sh = dp[: W + 1 - w]
        dp[w:] = [a if a >= b else b for a, b in zip(seg, map(v.__add__, sh))]
    return dp[W]


def dp_value(items, total_value, W):
    """Max value whose min weight fits in W; items are (weight, value)."""
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        seg = dp[v:]
        sh = dp[: total_value + 1 - v]
        dp[v:] = [a if a <= b else b for a, b in zip(seg, map(w.__add__, sh))]
    good = [d <= W for d in dp]
    return len(good) - 1 - good[::-1].index(True)


def meet_in_middle(items, W):
    """Exact solver for small n: split, enumerate, prune, binary search."""
    half = len(items) // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        sums = [(0, 0)]
        for w, v in part:
            sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
        return sums

    # Pareto frontier of the left half: increasing weight, strictly
    # increasing value (a pair beaten on both is never useful).
    frontier_w = []
    frontier_v = []
    best = -1
    for w, v in sorted(subsets(left)):
        if v > best:
            best = v
            frontier_w.append(w)
            frontier_v.append(v)

    ans = 0
    for w2, v2 in subsets(right):
        i = bisect_right(frontier_w, W - w2) - 1
        if i >= 0:
            tot = v2 + frontier_v[i]
            if tot > ans:
                ans = tot
    return ans


def pareto_frontier(items, W):
    """Exact fallback: keep the Pareto frontier of (weight, value) pairs.

    Only used when a case meets none of the four bounds (the rules say
    every case meets one); it is exact and needs no bound on W or values.
    """
    pairs = [(0, 0)]
    for w, v in items:
        cand = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        merged = sorted(pairs + cand)
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                best = pv
                pruned.append((pw, pv))
        pairs = pruned
    return max(v for _, v in pairs)


def solve_case(items, W):
    """Maximum total value of a subset of items with total weight <= W."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable:
        return 0
    total_weight = sum(w for w, _ in usable)
    if total_weight <= W:
        return sum(v for _, v in usable)
    n = len(usable)
    total_value = sum(v for _, v in usable)
    cost_cap = n * (W + 1) if W <= 2_000_000 else INF
    cost_val = n * (total_value + 1) if total_value <= 2_000_000 else INF
    cost_mitm = (1 << (n // 2 + 1)) if n <= 34 else INF
    cheapest = min(cost_cap, cost_val, cost_mitm)
    if cheapest == INF:
        return pareto_frontier(usable, W)
    if cost_cap == cheapest:
        return dp_capacity(usable, W)
    if cost_val == cheapest:
        return dp_value(usable, total_value, W)
    return meet_in_middle(usable, W)


def main() -> None:
    in_files = [f for f in os.listdir("/input") if f.endswith(".in")]
    in_name = sorted(in_files)[0]
    in_path = os.path.join("/input", in_name)
    out_id = in_name[: -len(".in")]
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    it = iter(nums)
    t = next(it)
    answers = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        items = [(next(it), next(it)) for _ in range(n)]
        answers.append(solve_case(items, W))
    # Every case has exactly one non-negative integer answer.
    assert len(answers) == t and all(isinstance(a, int) and a >= 0 for a in answers), (
        "one non-negative answer per case is required"
    )
    os.makedirs("/output", exist_ok=True)
    out_path = os.path.join("/output", out_id + ".out")
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(str(a) for a in answers) + "\n")
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
