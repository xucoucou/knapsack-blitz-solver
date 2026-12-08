#!/usr/bin/env python3
"""Correctness tests: edge cases plus randomized brute-force comparison."""

import itertools
import random
import subprocess
import sys

from main import solve_one, solve_text


def brute_force(items, capacity):
    best = 0
    for r in range(len(items) + 1):
        for combo in itertools.combinations(items, r):
            if sum(w for w, _ in combo) <= capacity:
                best = max(best, sum(v for _, v in combo))
    return best


def check(items, capacity, expected=None):
    got = solve_one(items, capacity)
    want = brute_force(items, capacity) if expected is None else expected
    assert got == want, f"items={items} W={capacity}: got {got}, want {want}"


def edge_cases():
    check([], 10, 0)                                # no items
    check([(5, 10)], 0, 0)                          # zero capacity
    check([(0, 7), (3, 4)], 3, 11)                  # zero-weight item
    check([(0, 0), (0, -5), (2, 3)], 2, 3)          # useless zero-weight
    check([(100, 999), (2, 3)], 5, 3)               # overweight item
    check([(2, 3), (2, 3), (2, 3)], 4, 6)           # duplicates
    check([(1, 1)] * 50, 30, 30)                    # many duplicates
    check([(3, 0), (3, -1), (3, 5)], 3, 5)          # non-positive values
    check([(4, 4), (3, 3), (5, 5), (2, 2)], 7, 7)   # subset-sum shape
    check([(2, 9), (2, 1), (2, 5)], 4, 14)          # equal weights
    check([(5, 7), (1, 7), (3, 7)], 4, 14)          # equal values
    check([(1, 100), (10, 10), (10, 10)], 10, 100)  # density trap
    check([(6, 7), (5, 6), (4, 5), (3, 4)], 10, 12)
    # Large capacity / values must not allocate a capacity-sized table.
    check([(10**12, 5), (10**12, 6), (1, 1)], 10**12, 6)
    check([(10**9, 10**9), (10**9, 1)], 10**9, 10**9)


def randomized(trials=600):
    rng = random.Random(20261208)
    for trial in range(trials):
        n = rng.randint(0, 16)
        style = trial % 6
        items = []
        for _ in range(n):
            if style == 0:      # general small
                items.append((rng.randint(0, 20), rng.randint(0, 20)))
            elif style == 1:    # duplicates from a tiny pool
                items.append(rng.choice([(2, 3), (3, 4), (5, 9)]))
            elif style == 2:    # subset-sum shape
                w = rng.randint(1, 30)
                items.append((w, w))
            elif style == 3:    # strongly correlated
                w = rng.randint(1, 30)
                items.append((w, w + rng.randint(0, 3)))
            elif style == 4:    # huge weights/values, small n
                items.append((rng.randint(1, 10**12),
                              rng.randint(1, 10**12)))
            else:               # equal weights or equal values
                if rng.random() < 0.5:
                    items.append((7, rng.randint(1, 50)))
                else:
                    items.append((rng.randint(1, 50), 7))
        capacity = rng.choice([0, 1, 10, 50, 200, 10**12])
        check(items, capacity)


def cross_check_medium():
    """Compare against an independent plain DP on medium instances that
    exercise the DP / sparse / branch-and-bound selection paths."""
    rng = random.Random(42)
    for _ in range(30):
        n = rng.randint(20, 60)
        capacity = rng.randint(50, 2000)
        items = [(rng.randint(1, 100), rng.randint(1, 100))
                 for _ in range(n)]
        dp = [0] * (capacity + 1)
        for w, v in items:
            for c in range(capacity, w - 1, -1):
                if dp[c - w] + v > dp[c]:
                    dp[c] = dp[c - w] + v
        assert solve_one(items, capacity) == dp[capacity]


def cli():
    text = "2\n4 10\n3 4\n4 5\n5 6\n6 7\n3 5\n2 3\n3 4\n4 5\n"
    assert solve_text(text) == "12\n7"
    proc = subprocess.run(
        [sys.executable, "main.py"], input=text,
        capture_output=True, text=True, check=True,
    )
    assert proc.stdout == "12\n7\n", proc.stdout
    assert solve_text("") == ""
    assert solve_text("1\n0 100\n") == "0"


if __name__ == "__main__":
    edge_cases()
    randomized()
    cross_check_medium()
    cli()
    print("all tests passed")
