#!/usr/bin/env python3
"""Exact 0/1 knapsack solver (Python standard library only).

Input:
    T
    For each case: N W, followed by N lines of "weight value".

Output: the maximum total value for each case, one per line.

The solver is adaptive.  Depending on the shape of an instance it uses
special-case reductions, density branch-and-bound, capacity/value dynamic
programming, a sparse Pareto frontier, meet-in-the-middle, or a bitset
subset-sum reduction.  Every path is exact; heuristic limits only decide
when to abandon one exact method in favour of another.
"""

from array import array
from bisect import bisect_right
from collections import Counter
import sys

sys.setrecursionlimit(1_000_000)


class _SearchAborted(Exception):
    """Raised when a bounded exact search should hand over to a fallback."""


def _preprocess(items, capacity):
    """Return (base_value, positive items that can individually fit).

    Zero-weight positive-value items are always taken.  Non-positive-value
    items with non-negative weight are never useful.  Negative weights are
    outside the stated problem shape; if one nevertheless appears with a
    positive value it is always taken and increases the capacity, which the
    caller accounts for through the returned capacity adjustment.
    """
    base = 0
    capacity_bonus = 0
    kept = []
    for weight, value in items:
        if value <= 0:
            continue
        if weight <= 0:
            base += value
            if weight < 0:
                capacity_bonus -= weight
            continue
        if weight <= capacity + capacity_bonus:
            kept.append((weight, value))
    # A negative-weight item seen late can make an earlier overweight item
    # fit.  This is only a defensive path for out-of-spec input.
    if capacity_bonus:
        kept = [
            (w, v) for w, v in items
            if v > 0 and 0 < w <= capacity + capacity_bonus
        ]
    return base, capacity + capacity_bonus, kept


def _group_duplicates(items, capacity):
    """Binary-split identical items into O(log count) bundles.

    A bundle of k identical items has weight k*w and value k*v.  Binary
    splitting (1, 2, 4, ...) can represent every count up to the number that
    could fit, so exactness is preserved while duplicate-heavy instances
    shrink dramatically.
    """
    if len(items) < 8:
        return items
    counts = Counter(items)
    if len(counts) == len(items):
        return items
    grouped = []
    for (weight, value), count in counts.items():
        count = min(count, capacity // weight)
        bundle = 1
        while count:
            take = bundle if bundle < count else count
            grouped.append((weight * take, value * take))
            count -= take
            bundle <<= 1
    return grouped


def _solve_bitset(items, capacity):
    """Subset-sum case (value == weight for every item), via a Python int."""
    bits = 1
    for weight, _ in items:
        bits |= bits << weight
    bits &= (1 << (capacity + 1)) - 1
    return bits.bit_length() - 1


def _solve_capacity_dp(items, capacity):
    """Classic DP over capacity; list comprehensions keep the inner loop
    as tight as pure Python allows.  Items are processed lightest-first so
    the reachable prefix of the table grows as slowly as possible."""
    items = sorted(items)
    # array('q') keeps very wide tables compact; lists are a bit faster
    # and are required if values could overflow a signed 64-bit cell.
    if capacity > 400_000 and sum(v for _, v in items) < 2 ** 63:
        dp = array("q", bytes(8 * (capacity + 1)))
    else:
        dp = [0] * (capacity + 1)
    reachable = 0
    for weight, value in items:
        hi = reachable + weight
        if hi > capacity:
            hi = capacity
        # The right-hand side is fully evaluated before the slice
        # assignment, so sources still hold pre-item values (0/1 semantics).
        dp[weight:hi + 1] = [
            old if old >= prev + value else prev + value
            for old, prev in zip(dp[weight:hi + 1], dp[:hi + 1 - weight])
        ]
        reachable = hi
    return dp[capacity]


def _solve_value_dp(items, capacity, total_value):
    """DP over value: dp[v] = minimum weight achieving value v."""
    items = sorted(items, key=lambda item: item[1])
    inf = capacity + 1  # any weight above capacity is equivalent
    if total_value > 400_000 and capacity < 2 ** 63 - 1:
        dp = array("q", [inf]) * (total_value + 1)
    else:
        dp = [inf] * (total_value + 1)
    dp[0] = 0
    reachable = 0
    for weight, value in items:
        hi = reachable + value
        dp[value:hi + 1] = [
            old if old <= prev + weight else prev + weight
            for old, prev in zip(dp[value:hi + 1], dp[:hi + 1 - value])
        ]
        reachable = hi
    for value in range(total_value, -1, -1):
        if dp[value] <= capacity:
            return value
    return 0


def _solve_sparse(items, capacity, work_limit):
    """Sparse Pareto-frontier DP.

    The frontier holds non-dominated (weight, value) states with weights
    and values both strictly increasing.  Excellent when capacity/value
    ranges are huge but the number of Pareto-optimal states stays modest.
    Raises _SearchAborted if the merge work exceeds ``work_limit``.
    """
    # Heaviest-value-density first tends to keep the frontier small.
    items = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    weights = [0]
    values = [0]
    work = 0
    for weight, value in items:
        work += len(weights)
        if work > work_limit:
            raise _SearchAborted
        # Merge the existing frontier with its shifted copy, dropping
        # dominated states (value not exceeding the best seen so far).
        new_weights = []
        new_values = []
        append_w = new_weights.append
        append_v = new_values.append
        i = 0
        j = 0
        size = len(weights)
        best_value = -1
        # Shifted states are only usable while weight stays within capacity;
        # weights are increasing, so find the usable prefix length once.
        usable = bisect_right(weights, capacity - weight)
        while i < size or j < usable:
            if j >= usable or (i < size and weights[i] < weights[j] + weight):
                w = weights[i]
                v = values[i]
                i += 1
            elif i >= size or weights[j] + weight < weights[i]:
                w = weights[j] + weight
                v = values[j] + value
                j += 1
            else:  # same weight from both sides: keep the better value
                w = weights[i]
                shifted = values[j] + value
                v = values[i] if values[i] >= shifted else shifted
                i += 1
                j += 1
            if v > best_value:
                append_w(w)
                append_v(v)
                best_value = v
        weights = new_weights
        values = new_values
    return values[-1]


def _enumerate_subsets(items, capacity):
    """All subset (weight, value) pairs that fit, via iterative doubling."""
    pairs = [(0, 0)]
    for weight, value in items:
        pairs += [
            (w + weight, v + value)
            for w, v in pairs
            if w + weight <= capacity
        ]
    return pairs


def _solve_meet_in_middle(items, capacity):
    """Split, enumerate both halves, prune one to its Pareto frontier and
    binary-search the best partner for every subset of the other half."""
    mid = len(items) // 2
    left = _enumerate_subsets(items[:mid], capacity)
    right = _enumerate_subsets(items[mid:], capacity)
    right.sort(key=lambda pair: (pair[0], -pair[1]))
    frontier_w = []
    frontier_v = []
    best_value = -1
    for w, v in right:
        if v > best_value:
            frontier_w.append(w)
            frontier_v.append(v)
            best_value = v
    answer = 0
    for w, v in left:
        idx = bisect_right(frontier_w, capacity - w) - 1
        total = v + frontier_v[idx]
        if total > answer:
            answer = total
    return answer


def _solve_branch_and_bound(items, capacity, node_limit):
    """Density-ordered DFS with a fractional-knapsack upper bound.

    The bound for a node is found with one binary search over prefix sums.
    Raises _SearchAborted after ``node_limit`` nodes (unless the limit is
    None) so the caller can switch to a polynomial-space fallback.
    """
    items = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    n = len(items)
    weights = [w for w, _ in items]
    values = [v for _, v in items]
    prefix_w = [0] * (n + 1)
    prefix_v = [0] * (n + 1)
    for i in range(n):
        prefix_w[i + 1] = prefix_w[i] + weights[i]
        prefix_v[i + 1] = prefix_v[i] + values[i]

    # Greedy incumbent: take in density order whatever fits.
    best = 0
    remaining = capacity
    for i in range(n):
        if weights[i] <= remaining:
            remaining -= weights[i]
            best += values[i]
    # The single most valuable item is a cheap alternative incumbent.
    most_valuable = max(values)
    if most_valuable > best:
        best = most_valuable

    # Iterative DFS (explicit stack) so very large n cannot overflow the
    # C call stack.  The exclude branch is pushed first so the include
    # branch is explored first.
    nodes = 0
    stack = [(0, capacity, 0)]
    while stack:
        index, cap_left, current = stack.pop()
        nodes += 1
        if node_limit is not None and nodes > node_limit:
            raise _SearchAborted
        # Skip items that cannot fit in the remaining capacity.
        while index < n and weights[index] > cap_left:
            index += 1
        if index >= n:
            if current > best:
                best = current
            continue
        # Fractional upper bound: fill greedily from `index` onwards.
        base_w = prefix_w[index]
        # Largest k with prefix_w[k] - base_w <= cap_left.
        k = bisect_right(prefix_w, base_w + cap_left, index + 1, n + 1) - 1
        bound = current + (prefix_v[k] - prefix_v[index])
        if k < n:
            spare = cap_left - (prefix_w[k] - base_w)
            # Floor of the fractional item's contribution (integer values).
            bound += spare * values[k] // weights[k]
        if bound <= best:
            continue
        stack.append((index + 1, cap_left, current))
        stack.append(
            (index + 1, cap_left - weights[index], current + values[index])
        )
    return best


def solve_one(items, capacity):
    """Return the exact maximum total value for one knapsack instance."""
    if capacity < 0:
        capacity = 0
    base, capacity, items = _preprocess(items, capacity)
    if not items:
        return base

    total_weight = sum(w for w, _ in items)
    total_value = sum(v for _, v in items)
    if total_weight <= capacity:
        return base + total_value

    # --- Cheap structural special cases (checked before grouping) ---
    first_weight, first_value = items[0]
    if all(w == first_weight for w, _ in items):
        # Equal weights: take the most valuable items that fit.
        values = sorted((v for _, v in items), reverse=True)
        return base + sum(values[:capacity // first_weight])
    if all(v == first_value for _, v in items):
        # Equal values: take the lightest items that fit.
        weights = sorted(w for w, _ in items)
        taken = 0
        used = 0
        for w in weights:
            if used + w > capacity:
                break
            used += w
            taken += 1
        return base + taken * first_value
    if all(v == w for w, v in items):
        return base + _solve_bitset(items, capacity)

    items = _group_duplicates(items, capacity)
    n = len(items)
    total_weight = sum(w for w, _ in items)
    total_value = sum(v for _, v in items)
    effective_capacity = min(capacity, total_weight)

    # Estimated DP work: items x smaller of (capacity, total value).
    dp_dimension = min(effective_capacity, total_value)
    dp_work = n * dp_dimension

    # Density spread predicts branch-and-bound behaviour: near-constant
    # density (strongly correlated instances) makes its bound weak.
    densities = [v / w for w, v in items]
    density_ratio = max(densities) / min(densities)

    def run_dp():
        if effective_capacity <= total_value:
            return _solve_capacity_dp(items, effective_capacity)
        return _solve_value_dp(items, capacity, total_value)

    def run_fallback():
        # Meet-in-the-middle is predictable for small n with a huge table.
        if n <= 38 and dp_work > 3_000_000:
            try:
                return _solve_sparse(items, capacity, work_limit=3_000_000)
            except _SearchAborted:
                return _solve_meet_in_middle(items, capacity)
        # DP is predictable when its table and work are bounded.
        if dp_work <= 40_000_000 and dp_dimension <= 4_000_000:
            return run_dp()
        # Otherwise try the sparse frontier; if it explodes, finish with
        # unbounded branch-and-bound (exact, but potentially slow).
        try:
            return _solve_sparse(items, capacity, work_limit=25_000_000)
        except _SearchAborted:
            return _solve_branch_and_bound(items, capacity, node_limit=None)

    # Strongly correlated + DP-feasible: go straight to DP.
    if density_ratio < 1.15 and dp_work <= 40_000_000 \
            and dp_dimension <= 4_000_000:
        return base + run_dp()

    # Otherwise branch-and-bound first, with a node budget scaled to how
    # expensive the fallback would be: cheap fallback -> give up sooner.
    if dp_work <= 500_000:
        node_limit = 20_000
    elif dp_work <= 5_000_000:
        node_limit = 50_000
    elif dp_work <= 40_000_000 or n <= 38:
        node_limit = 100_000
    else:
        node_limit = 1_000_000
    try:
        return base + _solve_branch_and_bound(items, capacity, node_limit)
    except _SearchAborted:
        return base + run_fallback()


def solve_text(text):
    """Parse the full input format and return the output text."""
    data = list(map(int, text.split()))
    if not data:
        return ""
    pos = 0
    cases = data[pos]
    pos += 1
    answers = []
    for _ in range(cases):
        if pos + 1 >= len(data):
            break
        n = data[pos]
        capacity = data[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            if pos + 1 >= len(data):
                break
            items.append((data[pos], data[pos + 1]))
            pos += 2
        answers.append(str(solve_one(items, capacity)))
    return "\n".join(answers)


def main():
    # The bounty harness runs the entry once per test with standard input
    # closed: the batch is the only file in /input and answers go to the
    # matching file in /output. Fall back to stdin/stdout for local runs.
    import os

    try:
        names = [name for name in os.listdir("/input") if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join("/input", name), "rb") as handle:
            output = solve_text(handle.read().decode())
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", name[:-3] + ".out")
        with open(out_path, "w") as handle:
            if output:
                handle.write(output + "\n")
        return
    output = solve_text(sys.stdin.buffer.read().decode())
    if output:
        sys.stdout.write(output + "\n")


if __name__ == "__main__":
    main()
