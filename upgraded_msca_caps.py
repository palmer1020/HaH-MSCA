# upgraded_msca_caps.py
# ============================================================
# Upgraded MSCA with HARD capacity constraints
#
# Wraps existing MSCA rounding without changing f_j or LP solver.
# Generates multiple candidate chains, refines each with cap-aware greedy,
# returns first (or best) feasible partition.
# ============================================================

from __future__ import annotations

import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from rounding_msca import (
    build_a_indices,
    build_all_implicit_U_Q,
    build_partition_from_supersets_constrained_greedy,
    check_partition,
    compute_M_from_Q,
    eval_partition_cost,
    tuple_cover_union_implicit,
    union_covers_ground,
    x_matrix_to_chain_supportsQ,
    reassign_partition_by_min_cost,
)
from rounding_msca import ImplicitU, ChainSupportQ

Element = int
SetT = FrozenSet[Element]
Matrix = List[List[float]]
SubmodularFn = Callable[[SetT], float]


# -------------------------
# Candidate chain artifact
# -------------------------
@dataclass
class CandidateChain:
    supersets: Tuple[SetT, ...]
    base_cost_est: float
    j_star: int
    chain_idx: int


# -------------------------
# 1. Generate candidate chains from X
# -------------------------
def _collect_covering_j_with_costs(
    f_list: Sequence[SubmodularFn],
    U_impl: Sequence[ImplicitU],
    a: Sequence[Sequence[int]],
    ground_set: SetT,
    max_J_scan: Optional[int],
) -> List[Tuple[int, float, Tuple[SetT, ...]]]:
    """Collect all covering j with (j, cost, supersets)."""
    k = len(f_list)
    J = len(a[0])
    J_eff = min(J, max_J_scan) if max_J_scan is not None else J

    cache: List[dict] = [dict() for _ in range(k)]
    results: List[Tuple[int, float, Tuple[SetT, ...]]] = []

    for j in range(1, J_eff + 1):
        a_col = [a[i][j - 1] for i in range(k)]
        if not tuple_cover_union_implicit(U_impl, a_col, ground_set):
            continue

        supersets = tuple(U_impl[i].get(a_col[i]) for i in range(k))
        val = 0.0
        for i in range(k):
            S = supersets[i]
            ci = cache[i]
            if S in ci:
                val += ci[S]
            else:
                v = float(f_list[i](S))
                ci[S] = v
                val += v
        results.append((j, val, supersets))
    return results


def generate_candidate_chains_from_X(
    X: Matrix,
    ground_set: SetT,
    f_list: Sequence[SubmodularFn],
    Q: int = 2000,
    max_J_scan: Optional[int] = 200000,
    max_candidates: int = 200,
    seed: Optional[int] = None,
) -> List[CandidateChain]:
    """
    Generate multiple candidate chains from X.
    Returns list of CandidateChain, each with supersets, base_cost_est, metadata.
    Sorted by base_cost_est ascending. Ensures uniqueness by superset hash.
    """
    k = len(f_list)
    if len(X) != k:
        raise ValueError("generate_candidate_chains_from_X: X must have k rows.")

    chain_supportsQ = x_matrix_to_chain_supportsQ(X, ground_set, Q=Q)
    M = compute_M_from_Q(k, Q)
    U_impl = build_all_implicit_U_Q(chain_supportsQ, M, Q, k)
    a = build_a_indices(k, M)

    collected = _collect_covering_j_with_costs(
        f_list, U_impl, a, ground_set, max_J_scan
    )
    if not collected:
        return []

    # Sort by cost ascending
    collected.sort(key=lambda x: (x[1], x[0]))

    # Deduplicate by superset hash (same supersets from different j are rare but possible)
    seen: Set[int] = set()
    candidates: List[CandidateChain] = []
    for idx, (j_star, cost, supersets) in enumerate(collected):
        h = hash(tuple(sorted(tuple(s) for s in supersets)))
        if h in seen:
            continue
        seen.add(h)
        candidates.append(
            CandidateChain(
                supersets=supersets,
                base_cost_est=cost,
                j_star=j_star,
                chain_idx=len(candidates),
            )
        )
        if len(candidates) >= max_candidates:
            break

    return candidates


# -------------------------
# 2. Refine chain with hard caps
# -------------------------
def refine_chain_with_caps(
    supersets: Sequence[SetT],
    caps: Sequence[Optional[int]],
    f_list: Sequence[SubmodularFn],
    ground_set: SetT,
    *,
    mode: str = "cap_constrained_greedy",
) -> Tuple[Optional[Tuple[SetT, ...]], bool, Dict]:
    """
    Build feasible partition within chain constraints, enforcing hard caps.
    Returns (partition, feasible_flag, diagnostics).
    """
    diagnostics: Dict = {
        "n_forced": 0,
        "n_ambiguous": 0,
        "n_no_feasible": 0,
        "loads": [],
        "infeasible_element": None,
    }

    k = len(supersets)
    if len(caps) != k:
        raise ValueError("refine_chain_with_caps: caps length must match supersets.")
    if len(f_list) != k:
        raise ValueError("refine_chain_with_caps: f_list length must match supersets.")

    # A(i) = {j : i in supersets[j]}
    def allowed(i: Element) -> List[int]:
        return [j for j in range(k) if i in supersets[j]]

    bins: List[Set[Element]] = [set() for _ in range(k)]
    loads = [0] * k

    elems = sorted(ground_set)
    forced = []
    ambiguous = []
    for e in elems:
        a_e = allowed(e)
        if not a_e:
            diagnostics["n_no_feasible"] += 1
            diagnostics["infeasible_element"] = e
            return (None, False, diagnostics)
        if len(a_e) == 1:
            forced.append((e, a_e[0]))
        else:
            ambiguous.append((e, a_e))

    # Phase 1: assign forced elements
    for e, j in forced:
        cap_j = caps[j]
        if cap_j is not None and loads[j] >= cap_j:
            diagnostics["n_no_feasible"] += 1
            diagnostics["infeasible_element"] = e
            return (None, False, diagnostics)
        bins[j].add(e)
        loads[j] += 1
    diagnostics["n_forced"] = len(forced)

    # Phase 2: assign ambiguous elements (cap-constrained greedy)
    # Process more-constrained elements first (smaller |A(i)|) to preserve flexibility
    ambiguous_sorted = sorted(ambiguous, key=lambda x: (len(x[1]), x[0]))
    for e, a_e in ambiguous_sorted:
        feasible = [
            j for j in a_e
            if caps[j] is None or loads[j] < caps[j]
        ]
        if not feasible:
            diagnostics["n_no_feasible"] += 1
            diagnostics["infeasible_element"] = e
            return (None, False, diagnostics)

        best_j = None
        best_delta = float("inf")
        for j in feasible:
            S_j = frozenset(bins[j])
            S_j_new = S_j | {e}
            delta = float(f_list[j](S_j_new)) - float(f_list[j](S_j))
            if delta < best_delta or (delta == best_delta and (best_j is None or j < best_j)):
                best_delta = delta
                best_j = j
        assert best_j is not None
        bins[best_j].add(e)
        loads[best_j] += 1
    diagnostics["n_ambiguous"] = len(ambiguous)
    diagnostics["loads"] = loads[:]

    partition = tuple(frozenset(b) for b in bins)
    ok, msg = check_partition(partition, ground_set)
    if not ok:
        return (None, False, diagnostics)
    return (partition, True, diagnostics)


# -------------------------
# 3. Upgraded MSCA round with caps
# -------------------------
def upgraded_msca_round_with_caps(
    X: Matrix,
    caps: Sequence[Optional[int]],
    f_list: Sequence[SubmodularFn],
    ground_set: SetT,
    *,
    Q: int = 2000,
    max_J_scan: Optional[int] = 200000,
    max_candidates: int = 200,
    chain_try_limit: Optional[int] = None,
    selection: str = "first_feasible",
    eps_grid: Optional[List[float]] = None,
    post_assign: bool = True,
    seed: Optional[int] = None,
) -> Tuple[Optional[Tuple[SetT, ...]], bool, Dict]:
    """
    Upgraded MSCA with hard capacity constraints.
    Returns (partition, feasible, diagnostics).
    """
    t0 = time.perf_counter()
    diagnostics: Dict = {
        "baseline_cost": None,
        "baseline_feasible": None,
        "best_chain_idx": None,
        "best_cost": None,
        "loads": [],
        "load_std": None,
        "max_load": None,
        "runtime_sec": 0.0,
        "n_candidates_tried": 0,
        "eps_star": None,
    }

    # Step a: Generate candidate chains
    candidates = generate_candidate_chains_from_X(
        X, ground_set, f_list,
        Q=Q, max_J_scan=max_J_scan,
        max_candidates=max_candidates, seed=seed,
    )
    diagnostics["n_candidates_total"] = len(candidates)
    if not candidates:
        diagnostics["runtime_sec"] = time.perf_counter() - t0
        return (None, False, diagnostics)

    # Step b: Baseline cost (cheapest candidate, no caps)
    C0 = candidates[0].base_cost_est
    diagnostics["baseline_cost"] = C0

    # Check if baseline (first candidate) satisfies caps
    part0, feas0, _ = refine_chain_with_caps(
        candidates[0].supersets, caps, f_list, ground_set, mode="cap_constrained_greedy"
    )
    diagnostics["baseline_feasible"] = feas0
    if feas0 and part0 is not None:
        loads0 = [len(s) for s in part0]
        diagnostics["baseline_loads"] = loads0

    # eps_grid for slack search (include slack to try more chains when cheapest is infeasible)
    if eps_grid is None:
        eps_grid = [0.0, 0.05, 0.1, 0.2, 0.5]

    try_limit = chain_try_limit if chain_try_limit is not None else len(candidates)
    best_partition: Optional[Tuple[SetT, ...]] = None
    best_cost = float("inf")
    best_chain_idx = -1
    best_loads: List[int] = []
    eps_star: Optional[float] = None
    tried_chain_indices: Set[int] = set()

    for eps in eps_grid:
        threshold = (1.0 + eps) * C0 if C0 > 0 else float("inf")
        filtered = [c for c in candidates if c.base_cost_est <= threshold]
        filtered.sort(key=lambda c: (c.base_cost_est, c.chain_idx))

        for cand in filtered:
            if len(tried_chain_indices) >= try_limit:
                break
            if cand.chain_idx in tried_chain_indices:
                continue
            tried_chain_indices.add(cand.chain_idx)
            diagnostics["n_candidates_tried"] = len(tried_chain_indices)

            partition, feasible, diag = refine_chain_with_caps(
                cand.supersets, caps, f_list, ground_set,
                mode="cap_constrained_greedy",
            )
            if not feasible or partition is None:
                continue

            # Apply Hungarian post-assignment if requested
            if post_assign:
                partition = reassign_partition_by_min_cost(partition, f_list)

            cost = eval_partition_cost(partition, f_list)
            loads = [len(s) for s in partition]

            if selection == "first_feasible":
                best_partition = partition
                best_cost = cost
                best_chain_idx = cand.chain_idx
                best_loads = loads
                eps_star = eps
                break
            elif selection == "best_feasible":
                if cost < best_cost:
                    best_partition = partition
                    best_cost = cost
                    best_chain_idx = cand.chain_idx
                    best_loads = loads
                    eps_star = eps

        if best_partition is not None and selection == "first_feasible":
            break

    diagnostics["runtime_sec"] = time.perf_counter() - t0
    diagnostics["best_chain_idx"] = best_chain_idx
    diagnostics["best_cost"] = best_cost if best_partition is not None else None
    diagnostics["loads"] = best_loads
    if best_loads:
        n_loads = len(best_loads)
        diagnostics["load_std"] = float(statistics.stdev(best_loads)) if n_loads >= 2 else 0.0
        diagnostics["max_load"] = max(best_loads)
    diagnostics["eps_star"] = eps_star

    feasible = best_partition is not None
    return (best_partition, feasible, diagnostics)
