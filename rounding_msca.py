# rounding_msca.py
# ============================================================
# Rounding for Monotone Submodular Cost Allocation (MSCA)
#
# Engineering-safe version:
#   - Avoid LCM explosion by quantizing all chain weights onto a fixed grid 1/Q
#   - M = k(k-1)Q is controlled
#   - Never materialize U_i^1..U_i^M; use implicit U (prefix counts + binary search)
#   - pick_best_j uses caching to reduce repeated oracle calls
#   - Post-processing (recommended for heterogeneous / modular matching costs):
#       * Reassign FINAL partition bins to hospitals via Hungarian min-cost assignment
#         (fixes "right set but wrong hospital label" after tie-break partitioning)
#
# Expected companion:
#   - optimize_le_rel.py (LE-REL solver producing fractional X)
#
# Main API:
#   round_from_X(X, ground_set, f_list, Q=2000, post_assign=True, ...)
#
# ============================================================

from __future__ import annotations

import random
from dataclasses import dataclass
from bisect import bisect_left
from typing import Callable, FrozenSet, List, Optional, Sequence, Set, Tuple


# -------------------------
# Types
# -------------------------
Element = int
SetT = FrozenSet[Element]
Matrix = List[List[float]]  # k x n
SubmodularFn = Callable[[SetT], float]


# -------------------------
# Data structures
# -------------------------
@dataclass(frozen=True)
class ChainSupportQ:
    """
    Descending chain C1 ⊇ C2 ⊇ ... ⊇ Cd with integer weights counts (multiples of 1/Q).
    counts[t] are integers >=0. Interpreted as weight = counts[t]/Q.
    """
    chain_sets: Tuple[SetT, ...]
    counts: Tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.chain_sets) != len(self.counts):
            raise ValueError("ChainSupportQ: chain_sets and counts length mismatch.")
        for c in self.counts:
            if c < 0:
                raise ValueError("ChainSupportQ: negative count.")
        for t in range(len(self.chain_sets) - 1):
            if not self.chain_sets[t].issuperset(self.chain_sets[t + 1]):
                raise ValueError("ChainSupportQ: chain_sets must be descending by inclusion.")


@dataclass(frozen=True)
class ImplicitU:
    """
    Represents U_i^j implicitly via prefix counts. For j beyond total_nonempty, returns empty set.
    """
    chain_sets: Tuple[SetT, ...]
    prefix_counts: Tuple[int, ...]
    total_nonempty: int

    def get(self, j_1indexed: int) -> SetT:
        if j_1indexed <= 0:
            raise ValueError("ImplicitU.get: j must be >= 1.")
        if j_1indexed > self.total_nonempty:
            return frozenset()
        idx = bisect_left(self.prefix_counts, j_1indexed)
        return self.chain_sets[idx]


@dataclass(frozen=True)
class RoundingArtifacts:
    Q: int
    M: int
    a: Tuple[Tuple[int, ...], ...]
    j_star: int
    supersets: Tuple[SetT, ...]
    # NOTE: final partition may be reassigned (Hungarian) after tie-break.
    # If you need to inspect the permutation, add it here later.


# ============================================================
# Part 1. X -> threshold chain sets and real weights
# ============================================================
def _threshold_chain_from_x(
    x: Sequence[float],
    ground_set: SetT,
    drop_tiny: float = 1e-12,
) -> Tuple[List[SetT], List[float]]:
    """
    Build ascending prefixes P_t and weights w_t = x_t - x_{t+1}, then reverse to descending.
    Returns (descending_chain_sets, descending_weights_float).
    """
    elems = sorted(list(ground_set))
    n = len(elems)
    if len(x) != n:
        raise ValueError("_threshold_chain_from_x: x length mismatch.")

    # Sort by x desc; tie-break by element id for determinism
    order = sorted(range(n), key=lambda idx: (-x[idx], elems[idx]))
    x_sorted = [float(x[idx]) for idx in order]
    x_next = x_sorted[1:] + [0.0]

    prefixes: List[SetT] = []
    wts: List[float] = []
    cur: Set[Element] = set()

    for t in range(n):
        cur.add(elems[order[t]])
        w = x_sorted[t] - x_next[t]
        if w > drop_tiny:
            prefixes.append(frozenset(cur))
            wts.append(float(w))

    if not prefixes:
        prefixes = [frozenset()]
        wts = [1.0]

    # reverse to descending chain
    prefixes = list(reversed(prefixes))
    wts = list(reversed(wts))

    # normalize if sum > 1 (for numeric safety)
    s = sum(wts)
    if s > 1.0 + 1e-9:
        wts = [w / s for w in wts]

    return prefixes, wts


# ============================================================
# Part 2. Quantize weights onto grid 1/Q (largest remainder)
# ============================================================
def quantize_weights_to_counts(
    weights: Sequence[float],
    Q: int,
    target_sum: Optional[int] = None,
) -> List[int]:
    """
    Convert nonnegative weights to integer counts so that counts/Q approximates weights.

    If target_sum is None:
      - target_sum = min(Q, round(sum(weights)*Q))
    Else:
      - enforce sum(counts)=target_sum

    Uses largest remainder method:
      base = floor(w*Q)
      distribute remaining to largest fractional parts.
    """
    if Q <= 0:
        raise ValueError("Q must be positive.")

    w = [max(0.0, float(x)) for x in weights]
    s = sum(w)
    if s <= 0:
        return [0 for _ in w]

    if target_sum is None:
        target_sum = int(round(min(1.0, s) * Q))
        target_sum = max(0, min(Q, target_sum))

    # scale weights so sum becomes target_sum/Q (keeps proportions)
    scale = (target_sum / Q) / s if s > 0 else 0.0
    w_scaled = [wi * scale for wi in w]

    base = [int((wi * Q) // 1) for wi in w_scaled]
    frac = [(wi * Q) - bi for wi, bi in zip(w_scaled, base)]

    cur_sum = sum(base)
    need = target_sum - cur_sum

    if need < 0:
        # Trim from smallest fractional parts (rare)
        order = sorted(range(len(base)), key=lambda i: frac[i])
        for idx in order:
            if need == 0:
                break
            if base[idx] > 0:
                base[idx] -= 1
                need += 1
        return base

    order = sorted(range(len(base)), key=lambda i: frac[i], reverse=True)
    p = 0
    while need > 0 and order:
        base[order[p]] += 1
        need -= 1
        p += 1
        if p == len(order) and need > 0:
            p = 0
    return base


def make_chain_supportQ_from_x(x: Sequence[float], ground_set: SetT, Q: int) -> ChainSupportQ:
    chain_sets, wts = _threshold_chain_from_x(x, ground_set)

    # Make total mass exactly 1 (counts sum to Q). This stabilizes M construction.
    counts = quantize_weights_to_counts(wts, Q=Q, target_sum=Q)

    # Remove zero-count sets to keep chain compact
    f_sets: List[SetT] = []
    f_counts: List[int] = []
    for S, c in zip(chain_sets, counts):
        if c > 0:
            f_sets.append(S)
            f_counts.append(c)

    if not f_sets:
        # fallback: put all mass on the top set
        f_sets = [chain_sets[0]]
        f_counts = [Q]

    return ChainSupportQ(chain_sets=tuple(f_sets), counts=tuple(f_counts))


def x_matrix_to_chain_supportsQ(X: Matrix, ground_set: SetT, Q: int) -> List[ChainSupportQ]:
    k = len(X)
    if k == 0:
        raise ValueError("x_matrix_to_chain_supportsQ: empty X.")
    n = len(X[0])
    for i in range(k):
        if len(X[i]) != n:
            raise ValueError("x_matrix_to_chain_supportsQ: X must be rectangular.")
    return [make_chain_supportQ_from_x(X[i], ground_set, Q=Q) for i in range(k)]


# ============================================================
# Part 3. Construct M, implicit U_i^j from quantized chains
# ============================================================
def compute_M_from_Q(k: int, Q: int) -> int:
    # M = k(k-1)*Q
    if k < 2:
        raise ValueError("compute_M_from_Q: k must be >= 2.")
    if Q <= 0:
        raise ValueError("compute_M_from_Q: Q must be positive.")
    return k * (k - 1) * Q


def build_implicit_U_from_chainQ(cs: ChainSupportQ, M: int, Q: int, k: int) -> ImplicitU:
    """
    Each chain set Ct has weight counts[t]/Q.
    Since M = k(k-1)*Q, we have:
       M * (counts[t]/Q) = k(k-1)*counts[t]  (integer)
    """
    mult = k * (k - 1)
    counts_M = [mult * c for c in cs.counts]
    total = sum(counts_M)
    # With counts summing to Q, total should be mult*Q = M
    if total != M:
        # If you changed target_sum, total may differ; still allow <=M and pad with empties.
        if total > M:
            raise ValueError(f"build_implicit_U_from_chainQ: total {total} > M {M}")

    pref: List[int] = []
    run = 0
    sets: List[SetT] = []
    for S, cM in zip(cs.chain_sets, counts_M):
        if cM <= 0:
            continue
        run += cM
        pref.append(run)
        sets.append(S)

    return ImplicitU(chain_sets=tuple(sets), prefix_counts=tuple(pref), total_nonempty=run)


def build_all_implicit_U_Q(
    chain_supportsQ: Sequence[ChainSupportQ],
    M: int,
    Q: int,
    k: int,
) -> Tuple[ImplicitU, ...]:
    return tuple(build_implicit_U_from_chainQ(cs, M, Q, k) for cs in chain_supportsQ)


# ============================================================
# Part 4. Theorem 1.1 construction of a_i^j (depends on M)
# ============================================================
def mod_1_to_base(a: int, base: int) -> int:
    r = a % base
    return base if r == 0 else r


def build_a_indices(k: int, M: int) -> Tuple[Tuple[int, ...], ...]:
    """
    Let M = k(k-1)*m, J = 2m(k-1), base = J.

    For j=1..J:
      for i=1..k-1:  a_i^j = mod( 2m(i-1) + j )
      for i=k:       a_k^j = mod( (2m-j+1)(k-1) ) - floor((j-1)/(2m))
    """
    base_div = k * (k - 1)
    if M % base_div != 0:
        raise ValueError("build_a_indices: M must be divisible by k(k-1).")
    m = M // base_div
    J = 2 * m * (k - 1)
    base = J

    a: List[List[int]] = [[0] * J for _ in range(k)]
    for j in range(1, J + 1):
        for i in range(1, k):
            a[i - 1][j - 1] = mod_1_to_base(2 * m * (i - 1) + j, base)

        floor_term = (j - 1) // (2 * m)
        val = mod_1_to_base((2 * m - j + 1) * (k - 1), base) - floor_term
        if val < 1:
            raise ValueError(f"build_a_indices: computed a_k^{j}={val} < 1.")
        a[k - 1][j - 1] = val

    return tuple(tuple(row) for row in a)


# ============================================================
# Part 5. Choose j*, build partition
# ============================================================
def union_covers_ground(supersets: Sequence[SetT], ground_set: SetT) -> bool:
    u: Set[Element] = set()
    for S in supersets:
        u |= set(S)
    return frozenset(u) == ground_set


def tuple_cover_union_implicit(U_impl: Sequence[ImplicitU], a_col: Sequence[int], ground_set: SetT) -> bool:
    u: Set[Element] = set()
    for i in range(len(U_impl)):
        u |= set(U_impl[i].get(a_col[i]))
    return frozenset(u) == ground_set


# -------------------------
# Step 1 diagnostic: superset overlap statistics
# -------------------------
def superset_overlap_stats(
    supersets: Sequence[SetT],
    ground_set: SetT,
) -> dict:
    """
    For each element e, count how many supersets contain e.
    Returns dict with: overlap_counts (list of counts per element), histogram (dict count -> num elements),
    mean_overlap, max_overlap, n_ambiguous (elements in 2+ supersets).
    """
    k = len(supersets)
    overlap_counts: List[int] = []
    for e in sorted(ground_set):
        c = sum(1 for i in range(k) if e in supersets[i])
        overlap_counts.append(c)
    hist: dict = {}
    for c in overlap_counts:
        hist[c] = hist.get(c, 0) + 1
    n = len(overlap_counts)
    mean_overlap = sum(overlap_counts) / n if n else 0.0
    max_overlap = max(overlap_counts) if overlap_counts else 0
    n_ambiguous = sum(1 for c in overlap_counts if c >= 2)
    return {
        "overlap_counts": overlap_counts,
        "histogram": hist,
        "mean_overlap": mean_overlap,
        "max_overlap": max_overlap,
        "n_ambiguous": n_ambiguous,
        "n_elements": n,
    }


def print_overlap_stats(stats: dict) -> None:
    """Print a concise summary of superset overlap (Step 1 diagnostic)."""
    print("[diagnostic] Superset overlap (after j*):")
    print(f"  histogram (overlap_count -> # elements): {stats['histogram']}")
    print(f"  mean_overlap = {stats['mean_overlap']:.4f}, max_overlap = {stats['max_overlap']}")
    print(f"  n_ambiguous (in 2+ supersets) = {stats['n_ambiguous']} / {stats['n_elements']}")


def pick_best_j_implicit(
    f_list: Sequence[SubmodularFn],
    U_impl: Sequence[ImplicitU],
    a: Sequence[Sequence[int]],
    ground_set: SetT,
    require_cover: bool = True,
    max_J_scan: Optional[int] = None,
) -> Tuple[int, float]:
    """
    Choose j* minimizing sum_i f_i(U_i^{a_i^j}) with implicit U.

    Optimization: cache f_i(S) because the same S repeats many times across j.
    """
    k = len(f_list)
    J = len(a[0])
    J_eff = min(J, max_J_scan) if max_J_scan is not None else J

    cache: List[dict] = [dict() for _ in range(k)]

    best_j = 1
    best_val = float("inf")

    for j in range(1, J_eff + 1):
        a_col = [a[i][j - 1] for i in range(k)]

        if require_cover and not tuple_cover_union_implicit(U_impl, a_col, ground_set):
            continue

        val = 0.0
        for i in range(k):
            S = U_impl[i].get(a_col[i])
            ci = cache[i]
            if S in ci:
                val += ci[S]
            else:
                v = float(f_list[i](S))
                ci[S] = v
                val += v

        if val < best_val:
            best_val = val
            best_j = j

    return best_j, best_val


def build_partition_from_supersets(
    supersets: Sequence[SetT],
    ground_set: SetT,
    tie_break: str = "first",
    caps: Optional[Sequence[Optional[int]]] = None,
    f_list: Optional[Sequence[SubmodularFn]] = None,
    diagnose_tiebreak: Optional[dict] = None,
) -> Tuple[SetT, ...]:
    """
    Convert covering supersets into a disjoint partition by assigning each element
    to one of the supersets containing it (tie-break rule).

    When f_list and diagnose_tiebreak are provided, records tie-break vs marginal-cost:
    - n_ambiguous: elements with 2+ candidates
    - n_suboptimal: among those, count where chosen != argmin marginal
    - total_extra_cost: sum over suboptimal (marginal_chosen - marginal_best)
    - pct_suboptimal: 100 * n_suboptimal / n_ambiguous
    """
    k = len(supersets)
    bins: List[Set[Element]] = [set() for _ in range(k)]
    # caps disabled: no capacity constraints in algorithm

    do_tiebreak_diag = (
        f_list is not None
        and diagnose_tiebreak is not None
        and len(f_list) == k
    )
    if do_tiebreak_diag:
        diagnose_tiebreak["n_ambiguous"] = 0
        diagnose_tiebreak["n_suboptimal"] = 0
        diagnose_tiebreak["total_extra_cost"] = 0.0

    elems_iter = sorted(ground_set) if do_tiebreak_diag else ground_set
    for e in elems_iter:
        candidates = [i for i in range(k) if e in supersets[i]]
        if not candidates:
            raise ValueError("build_partition_from_supersets: no candidate buckets for element.")

        if do_tiebreak_diag and len(candidates) >= 2:
            diagnose_tiebreak["n_ambiguous"] += 1
            marginals = []
            for i in candidates:
                S = bins[i] | {e}
                marginals.append((i, float(f_list[i](frozenset(S))) - float(f_list[i](frozenset(bins[i])))))
            best_i = min(marginals, key=lambda x: x[1])[0]
            best_marginal = min(m[1] for m in marginals)

        if tie_break == "first":
            chosen = candidates[0]
        elif tie_break == "min_size":
            chosen = min(candidates, key=lambda i: len(bins[i]))
        else:
            raise ValueError("tie_break must be 'first' or 'min_size'.")

        if do_tiebreak_diag and len(candidates) >= 2:
            chosen_marginal = next(m[1] for m in marginals if m[0] == chosen)
            if chosen != best_i:
                diagnose_tiebreak["n_suboptimal"] += 1
                diagnose_tiebreak["total_extra_cost"] += chosen_marginal - best_marginal

        bins[chosen].add(e)

    if do_tiebreak_diag and diagnose_tiebreak["n_ambiguous"] > 0:
        diagnose_tiebreak["pct_suboptimal"] = (
            100.0 * diagnose_tiebreak["n_suboptimal"] / diagnose_tiebreak["n_ambiguous"]
        )
    elif do_tiebreak_diag:
        diagnose_tiebreak["pct_suboptimal"] = 0.0

    return tuple(frozenset(b) for b in bins)


def print_tiebreak_diagnostic(d: dict) -> None:
    """Print Step 2 diagnostic summary (tie-break vs marginal-cost)."""
    print("[diagnostic] Tie-break vs marginal-cost:")
    print(f"  n_ambiguous (elements in 2+ supersets) = {d.get('n_ambiguous', 0)}")
    print(f"  n_suboptimal (chosen != argmin marginal) = {d.get('n_suboptimal', 0)}")
    print(f"  pct_suboptimal = {d.get('pct_suboptimal', 0):.1f}%")
    print(f"  total_extra_cost (vs best marginal) = {d.get('total_extra_cost', 0):.6f}")


def build_partition_constrained_greedy_from_supersets(
    supersets: Sequence[SetT],
    n: int,
    f_list: Sequence[SubmodularFn],
    rng_seed: Optional[int] = None,
    caps: Optional[Sequence[Optional[int]]] = None,
    debug: bool = False,
) -> Tuple[SetT, ...]:
    """
    Cost-aware partitioning: same j* supersets, assign each element to the candidate
    bucket minimizing true marginal cost. Elements are 0..n-1.

    - Order: deterministic 0..n-1 if rng_seed is None, else shuffled with rng_seed.
    - Candidates for e: {i : e in supersets[i]}. If empty (cover violation), assign e
      to outside option (last bucket k-1) to keep a valid partition; log when debug.
    - Caps disabled: no capacity constraints in algorithm.
    - Tie-break: smallest bucket index i when marginals tie.
    - Returns partition as tuple of frozensets (length k).
    """
    k = len(supersets)
    bins: List[Set[Element]] = [set() for _ in range(k)]
    outside_idx = k - 1
    # caps disabled: no capacity constraints in algorithm

    order: List[int] = list(range(n))
    if rng_seed is not None:
        rng = random.Random(rng_seed)
        rng.shuffle(order)

    n_multi_candidate = 0
    n_no_candidates = 0

    for e in order:
        candidates = [i for i in range(k) if e in supersets[i]]
        if len(candidates) >= 2:
            n_multi_candidate += 1
        if not candidates:
            n_no_candidates += 1
            bins[outside_idx].add(e)
            continue

        best_i = None
        best_delta = float("inf")
        for i in candidates:
            delta = float(f_list[i](frozenset(bins[i] | {e}))) - float(f_list[i](frozenset(bins[i])))
            if delta < best_delta:
                best_delta = delta
                best_i = i
            elif delta == best_delta and (best_i is None or i < best_i):
                best_i = i
        bins[best_i].add(e)

    if debug:
        print("[diagnostic] constrained_greedy partition:")
        print(f"  n_multi_candidate (elements in 2+ supersets) = {n_multi_candidate}")
        if n_no_candidates > 0:
            print(f"  n_no_candidates (cover violation, assigned to outside) = {n_no_candidates}")

    return tuple(frozenset(b) for b in bins)


def build_partition_from_supersets_constrained_greedy(
    supersets: Sequence[SetT],
    ground_set: SetT,
    f_list: Sequence[SubmodularFn],
    caps: Optional[Sequence[Optional[int]]] = None,
) -> Tuple[SetT, ...]:
    """
    Same supersets (same j*), but assign each element to the candidate bucket that
    minimizes marginal cost f_i(S_i ∪ {e}) - f_i(S_i). Elements processed in sorted order.
    Kept for backward compatibility; uses build_partition_constrained_greedy_from_supersets
    with n=len(ground_set), rng_seed=None.
    """
    n = len(ground_set)
    return build_partition_constrained_greedy_from_supersets(
        supersets, n, f_list, rng_seed=None, caps=caps, debug=False
    )


def check_partition(partition: Sequence[SetT], ground_set: SetT) -> Tuple[bool, str]:
    seen: Set[Element] = set()
    for i, S in enumerate(partition):
        if seen & set(S):
            return False, f"partition not disjoint (conflict at bucket {i})"
        seen |= set(S)
    if frozenset(seen) != ground_set:
        return False, "partition does not cover ground_set"
    return True, "OK"


def eval_partition_cost(partition: Sequence[SetT], f_list: Sequence[SubmodularFn]) -> float:
    if len(partition) != len(f_list):
        raise ValueError("eval_partition_cost: partition length must match f_list.")
    return float(sum(f_list[i](partition[i]) for i in range(len(f_list))))


# ============================================================
# Part 6. Hungarian assignment for post-processing
# ============================================================
def _hungarian_min_cost(cost: List[List[float]]) -> List[int]:
    """
    Hungarian algorithm (min-cost assignment) for square matrix.
    Returns assignment row_to_col (hospital->bin):
        row_to_col[i] = j means row i assigned to column j.
    O(n^3). Good for n <= ~100 in Python.
    """
    n = len(cost)
    if n == 0:
        return []
    for i in range(n):
        if len(cost[i]) != n:
            raise ValueError("_hungarian_min_cost: cost must be square.")

    # 1-indexed implementation
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)     # p[j] = row matched to column j
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break

        # augmenting
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * n
    for j in range(1, n + 1):
        i = p[j]
        row_to_col[i - 1] = j - 1
    return row_to_col


def reassign_partition_by_min_cost(
    partition: Sequence[SetT],
    f_list: Sequence[SubmodularFn],
    *,
    debug: bool = False,
) -> Tuple[SetT, ...]:
    """
    Post-processing on the FINAL partition bins:
      Given partition P_0..P_{k-1}, find permutation pi minimizing sum_i f_i(P_{pi(i)}).

    This is the correct fix when overlap-resolution/tie-break creates bins that should
    be assigned to different hospitals under heterogeneous modular matching terms.
    """
    k = len(f_list)
    if len(partition) != k:
        raise ValueError("reassign_partition_by_min_cost: length mismatch.")

    cost = [[0.0] * k for _ in range(k)]
    for i in range(k):
        fi = f_list[i]
        for j in range(k):
            cost[i][j] = float(fi(partition[j]))

    row_to_col = _hungarian_min_cost(cost)

    before = sum(cost[i][i] for i in range(k))
    after = sum(cost[i][row_to_col[i]] for i in range(k))

    if debug:
        print("\n[DEBUG][part-assign] cost matrix (rows=hosp i, cols=part j):")
        for i in range(k):
            row = " ".join(f"{cost[i][j]: .6f}" for j in range(k))
            print(f"  hosp{i}: {row}")
        print("[DEBUG][part-assign] row_to_col (hospital->part):", row_to_col)
        print(f"[DEBUG][part-assign] before(identity)={before:.6f}  after(matched)={after:.6f}")

    new_partition = tuple(partition[row_to_col[i]] for i in range(k))
    return new_partition


# ============================================================
# Part 7. End-to-end rounding API
# ============================================================
def round_from_X(
    X: Matrix,
    ground_set: SetT,
    f_list: Sequence[SubmodularFn],
    *,
    Q: int = 2000,
    require_cover_check: bool = True,
    partition_tie_break: str = "first",
    partition_mode: str = "tie_break",
    max_J_scan: Optional[int] = 200000,
    post_assign: bool = True,
    debug_post_assign: bool = False,
    caps: Optional[Sequence[Optional[int]]] = None,
    diagnose_overlap: bool = False,
    diagnose_tiebreak: bool = False,
    constrained_greedy_rng_seed: Optional[int] = None,
    constrained_greedy_debug: bool = False,
) -> Tuple[Tuple[SetT, ...], RoundingArtifacts]:
    """
    Quantized rounding pipeline:

      X -> quantized chain supports on grid 1/Q
        -> M = k(k-1)*Q
        -> implicit U
        -> a indices
        -> choose j*
        -> supersets -> partition (tie_break or constrained_greedy)
        -> OPTIONAL: Hungarian reassignment of FINAL partition bins to hospitals

    partition_mode:
      "tie_break": assign by tie_break rule (first / min_size).
      "constrained_greedy": assign to bucket minimizing marginal cost within supersets.

    Diagnostics (no algorithm change):
      diagnose_overlap: print superset overlap histogram/mean/max after j*.
      diagnose_tiebreak: print tie-break vs marginal-cost stats (only when partition_mode=="tie_break").
    """
    k = len(f_list)
    if k == 0:
        raise ValueError("round_from_X: empty f_list.")
    if len(X) != k:
        raise ValueError("round_from_X: X must have k rows matching f_list.")

    n = len(sorted(list(ground_set)))
    for i in range(k):
        if len(X[i]) != n:
            raise ValueError("round_from_X: X row length mismatch with |ground_set|.")

    chain_supportsQ = x_matrix_to_chain_supportsQ(X, ground_set, Q=Q)
    M = compute_M_from_Q(k, Q)
    U_impl = build_all_implicit_U_Q(chain_supportsQ, M, Q, k)
    a = build_a_indices(k, M)

    j_star, _ = pick_best_j_implicit(
        f_list=f_list,
        U_impl=U_impl,
        a=a,
        ground_set=ground_set,
        require_cover=require_cover_check,
        max_J_scan=max_J_scan,
    )

    supersets = tuple(U_impl[i].get(a[i][j_star - 1]) for i in range(k))

    if require_cover_check and not union_covers_ground(supersets, ground_set):
        raise ValueError("round_from_X: chosen j* does not cover ground_set (unexpected).")

    if diagnose_overlap:
        overlap_stats = superset_overlap_stats(supersets, ground_set)
        print_overlap_stats(overlap_stats)

    if partition_mode == "constrained_greedy":
        n_ground = len(ground_set)
        partition = build_partition_constrained_greedy_from_supersets(
            supersets,
            n=n_ground,
            f_list=f_list,
            rng_seed=constrained_greedy_rng_seed,
            caps=caps,
            debug=constrained_greedy_debug,
        )
    else:
        tiebreak_diag: dict = {}
        partition = build_partition_from_supersets(
            supersets,
            ground_set=ground_set,
            tie_break=partition_tie_break,
            caps=caps,
            f_list=f_list if diagnose_tiebreak else None,
            diagnose_tiebreak=tiebreak_diag if diagnose_tiebreak else None,
        )
        if diagnose_tiebreak:
            print_tiebreak_diagnostic(tiebreak_diag)

    # Recommended: reassign FINAL partition bins to hospitals (fix hetero label mismatch)
    if post_assign:
        partition = reassign_partition_by_min_cost(partition, f_list, debug=debug_post_assign)

    artifacts = RoundingArtifacts(
        Q=Q,
        M=M,
        a=tuple(tuple(row) for row in a),
        j_star=j_star,
        supersets=supersets,
    )
    return partition, artifacts
