# 0/1 Knapsack Blitz solver

[![make.fun bounty](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/xucoucou/knapsack-blitz-solver/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/xucoucou/knapsack-blitz-solver/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver in pure Python (standard library only, no
network). Written for the make.fun "0/1 Knapsack Blitz" bounty format.

## Usage

On the bounty harness the program reads the batch from the only file in
`/input` (`/input/<id>.in`) and writes answers to `/output/<id>.out`;
standard input is closed there. For local runs it falls back to
stdin/stdout:

```bash
python3 main.py < input.txt
```

Input format: the first line is `T` (number of cases). Each case starts
with `N W` (item count and capacity), followed by `N` lines of
`weight value`. The program prints the maximum total value for each case,
one per line.

Example:

```text
2
4 10
3 4
4 5
5 6
6 7
3 5
2 3
3 4
4 5
```

Output:

```text
12
7
```

## Algorithm

The solver adapts to the shape of each instance; every path is exact.

1. **Preprocessing** – zero-weight positive-value items are always taken;
   non-positive-value and individually overweight items are dropped;
   identical items are binary-split into bundles (1, 2, 4, … copies) so
   duplicate-heavy instances shrink.
2. **Special cases** – everything fits; equal weights (take most
   valuable); equal values (take lightest); value == weight for all items
   (subset-sum via a Python-int bitset).
3. **Branch and bound** – items sorted by value density, fractional-
   knapsack upper bound via prefix sums + binary search, greedy incumbent.
   Usually the fastest path on random instances with large capacity.
4. **Capacity / value DP** – chosen when `N × min(W, total value)` is
   bounded; the smaller dimension wins, so a huge `W` with small values
   uses value DP and vice versa. Wide tables use `array('q')` to bound
   memory. Strongly correlated instances (near-constant density), where
   the branch-and-bound bound is weak, go straight to DP when feasible.
5. **Sparse Pareto frontier** – non-dominated (weight, value) states only;
   used when both DP dimensions are huge but the frontier stays modest.
6. **Meet-in-the-middle** – for small `N` (≤ 38) with a huge DP table if
   the sparse frontier explodes.

Branch-and-bound and the sparse frontier run with work budgets scaled to
the cost of the fallback; exceeding a budget switches to another exact
method rather than returning an approximation.

## Tests and benchmarks

```bash
python3 test_solver.py   # correctness: edge cases + random vs brute force
python3 bench.py         # timing on several instance shapes
```

## License

MIT — see `LICENSE`.
