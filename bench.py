#!/usr/bin/env python3
"""Timing benchmarks across instance shapes (deterministic seeds)."""

import random
import time

from main import solve_one


def bench(name, items, capacity):
    start = time.perf_counter()
    answer = solve_one(items, capacity)
    elapsed = time.perf_counter() - start
    print(f"{name:<46} n={len(items):>6}  {elapsed * 1000:9.1f} ms"
          f"  answer={answer}")


def main():
    rng = random.Random(7)

    # Small / medium general instances.
    bench("small random",
          [(rng.randint(1, 100), rng.randint(1, 100)) for _ in range(30)],
          1000)
    bench("medium random, W=10^4",
          [(rng.randint(1, 1000), rng.randint(1, 1000))
           for _ in range(200)],
          10_000)

    # Capacity-DP shape: many items, moderate capacity.
    bench("capacity DP shape n=500 W=10^4",
          [(rng.randint(1, 100), rng.randint(1, 100)) for _ in range(500)],
          10_000)

    # Value-DP shape: huge capacity, tiny values.
    bench("value DP shape n=2000 huge W, v<=10",
          [(rng.randint(1, 10**9), rng.randint(1, 10))
           for _ in range(2000)],
          10**12)

    # Large capacity random: branch-and-bound territory.
    bench("large random n=5000 W=10^9",
          [(rng.randint(1, 10**6), rng.randint(1, 10**6))
           for _ in range(5000)],
          10**9)

    # Meet-in-the-middle / sparse territory: small n, astronomical W.
    bench("small n=36 astronomical W",
          [(rng.randint(1, 10**15), rng.randint(1, 10**15))
           for _ in range(36)],
          10**16)

    # Strongly correlated (hard for branch-and-bound), DP-feasible.
    items = []
    for _ in range(300):
        w = rng.randint(1, 1000)
        items.append((w, w + 10))
    bench("strongly correlated n=300 W=5*10^4", items, 50_000)

    # Subset-sum shape: bitset path.
    items = []
    for _ in range(1000):
        w = rng.randint(1, 1000)
        items.append((w, w))
    bench("subset-sum n=1000 W=10^5", items, 100_000)

    # Duplicate-heavy: binary splitting.
    pool = [(rng.randint(1, 50), rng.randint(1, 50)) for _ in range(20)]
    bench("duplicates n=100000 from 20 types",
          [rng.choice(pool) for _ in range(100_000)], 10_000)


if __name__ == "__main__":
    main()
