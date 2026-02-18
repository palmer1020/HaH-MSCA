# config_experiment.py
# ============================================================
# Experiment configuration for MSCA / HaH problem
#
# Single config: scenario/data parameters + problem construction.
# Defines: dimensions (N, k), ground set, cost oracles f_i(S), and
# optional coordinates for plotting.
# ============================================================

from __future__ import annotations

from typing import FrozenSet, List, Callable, Tuple, Optional
import os
import random
import math

import numpy as np

MSCA_ROOT = os.path.abspath(os.path.dirname(__file__))

# -------------------------
# Basic types
# -------------------------
Element = int
SetT = FrozenSet[Element]
SubmodularFn = Callable[[SetT], float]


# ============================================================
# Part 0. Scenario / data config
# ============================================================

SCENARIO_FILENAME_BASE = "boston_exp"

NUM_PATIENTS_TO_GENERATE = 100
NUM_DEPOTS_TO_USE = 20
NURSES_PER_DEPOT = 7
NURSE_CAPACITY_PATIENTS_PER_SHIFT = 4

# Legacy (kept for any external imports; not used in paper formulation)
THRESHOLD_MINUTES = 3000.0
K_NEAREST_DEPOTS = 6

# Transport cost scales (paper Section 1.1)
c_D = 50.0
# B: unit cost of bed capacity for in-hospital (paper f_0)
B = 100.0

# Problem dimensions (alias for Part 1)
N: int = NUM_PATIENTS_TO_GENERATE
K_HOSP: int = NUM_DEPOTS_TO_USE

DISTANCE_MATRIX_FILE = f"{SCENARIO_FILENAME_BASE}_N{N}_D{K_HOSP}_dist.npy"
TIME_MATRIX_FILE = f"{SCENARIO_FILENAME_BASE}_N{N}_D{K_HOSP}_time.npy"

# Procurement cost (for avg bundle cost in f_i)
NUM_SUPPLY_BUNDLES = 5
c_P: dict = {s: 50.0 + s * 10.0 for s in range(NUM_SUPPLY_BUNDLES)}

# Coordinates (for plotting)
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

ALL_BOSTON_DEPOTS = [
    {"id": "MGH", "name": "Massachusetts General Hospital", "coords": [42.3629, -71.0689]},
    {"id": "TMC", "name": "Tufts Medical Center", "coords": [42.3495, -71.0633]},
    {"id": "BWH", "name": "Brigham and Women's Hospital", "coords": [42.3364, -71.1068]},
    {"id": "BIDMC", "name": "Beth Israel Deaconess Medical Center", "coords": [42.3366, -71.1094]},
    {"id": "BMC", "name": "Boston Medical Center", "coords": [42.3349, -71.0735]},
    {"id": "BCH", "name": "Boston Children's Hospital", "coords": [42.3372, -71.1064]},
    {"id": "DFCI", "name": "Dana-Farber Cancer Institute", "coords": [42.3376, -71.1082]},
    {"id": "MAH", "name": "Mount Auburn Hospital", "coords": [42.3744, -71.1338]},
    {"id": "CHA", "name": "Cambridge Health Alliance", "coords": [42.3736, -71.1055]},
    {"id": "SRH", "name": "Spaulding Rehabilitation Hospital", "coords": [42.3789, -71.0492]},
    {"id": "MEE", "name": "Massachusetts Eye and Ear", "coords": [42.3606, -71.0700]},
    {"id": "SEM", "name": "St. Elizabeth's Medical Center", "coords": [42.3491, -71.1486]},
    {"id": "BWFH", "name": "Brigham and Women's Faulkner Hospital", "coords": [42.3168, -71.1416]},
    {"id": "NWH", "name": "Newton-Wellesley Hospital", "coords": [42.3328, -71.2462]},
    {"id": "WH", "name": "Winchester Hospital", "coords": [42.4658, -71.1221]},
    {"id": "MWH", "name": "MelroseWakefield Hospital", "coords": [42.4603, -71.0614]},
    {"id": "CH", "name": "Carney Hospital", "coords": [42.2773, -71.0652]},
    {"id": "SSH", "name": "South Shore Hospital", "coords": [42.1758, -70.9542]},
    {"id": "GSMC", "name": "Good Samaritan Medical Center", "coords": [42.0977, -71.0626]},
    {"id": "LHM", "name": "Lahey Hospital & Medical Center", "coords": [42.4848, -71.2015]},
]

selected_depots = ALL_BOSTON_DEPOTS[:NUM_DEPOTS_TO_USE]
depot_coords: List[List[float]] = [d["coords"] for d in selected_depots]

patient_coords: List[List[float]] = []
for _ in range(NUM_PATIENTS_TO_GENERATE):
    center = random.choice(depot_coords)
    lat = center[0] + np.random.randn() * 0.03
    lng = center[1] + np.random.randn() * 0.03
    patient_coords.append([lat, lng])


# ============================================================
# Part 1. Problem dimensions (derived)
# ============================================================

# +1 bucket for "not selected" / outside option
K_TOTAL: int = K_HOSP + 1

# Ground set of patients
GROUND_SET: SetT = frozenset(range(N))


# ============================================================
# Part 1b. Capacity caps (nurse resources)
# ============================================================

def get_hospital_caps() -> List[Optional[int]]:
    """
    Returns per-hospital max patient capacities.
    The outside option (last bucket) has no cap (None).
    """
    cap = max(1, NURSES_PER_DEPOT * NURSE_CAPACITY_PATIENTS_PER_SHIFT)
    return [cap for _ in range(K_HOSP)] + [None]


# ============================================================
# Part 2. Patient-level features (shared by all f_i)
# ============================================================

_rng = random.Random(42)
PATIENT_WEIGHT = [0.5 + _rng.random() for _ in range(N)]


def _repo_root() -> str:
    return MSCA_ROOT


def _load_time_matrix() -> np.ndarray:
    time_path = os.path.join(_repo_root(), TIME_MATRIX_FILE)
    if not os.path.exists(time_path):
        raise FileNotFoundError(f"Time matrix not found: {time_path}")
    return np.load(time_path)


def _load_distance_matrix() -> np.ndarray:
    dist_path = os.path.join(_repo_root(), DISTANCE_MATRIX_FILE)
    if os.path.exists(dist_path):
        return np.load(dist_path)
    # Fallback: generate random distances for standalone demo (e.g. GitHub project)
    size = K_HOSP + N
    rng = np.random.default_rng(42)
    mat = rng.uniform(1.0, 50.0, (size, size)).astype(np.float64)
    mat = (mat + mat.T) / 2
    np.fill_diagonal(mat, 0.0)
    return mat


def _avg_bundle_cost() -> float:
    if c_P:
        return float(sum(c_P.values()) / len(c_P))
    return 1.0


def _aggregate_patient_demand_stats() -> Tuple[List[float], List[float]]:
    """
    Returns per-patient mean and variance aggregates.
    Uses PATIENT_WEIGHT when no demand stats are defined.
    """
    return PATIENT_WEIGHT, [w * w for w in PATIENT_WEIGHT]


# ============================================================
# Part 3. Submodular cost function templates
# ============================================================

def sqrt_concave_cost(weights: List[float], scale: float) -> SubmodularFn:
    """
    Monotone submodular cost:
        f(S) = scale * sqrt( sum_{e in S} weights[e] )
    """
    def f(S: SetT) -> float:
        total = 0.0
        for e in S:
            total += weights[e]
        return scale * math.sqrt(total)
    return f


def linear_cost(weights: List[float], scale: float) -> SubmodularFn:
    """
    Modular (also submodular):
        f(S) = scale * sum_{e in S} weights[e]
    """
    def f(S: SetT) -> float:
        return scale * sum(weights[e] for e in S)
    return f


# ============================================================
# Part 4. Build f_list (THIS is what optimization uses)
# ============================================================

def build_f_list(c_D_override: Optional[float] = None) -> List[SubmodularFn]:
    """
    Returns f_list matching paper (Algo.pdf Section 1.1):

    HaH depot i: f_i(X_i) = sum_e sum_t μ_et c^P_t + sum_t c^P_t sqrt(sum_e σ²_et) + c_D sum_e d_ie
    Outside f_0:  f_0(X_0) = sum_e sum_k μ_ek c^P_k + B * |X_0|
    """
    f_list: List[SubmodularFn] = []

    dist_matrix = _load_distance_matrix()
    num_J = K_HOSP
    num_P = N
    if dist_matrix.shape[0] < num_J + num_P:
        raise ValueError("Distance matrix shape does not match num_J + num_P.")

    mean_raw, var_raw = _aggregate_patient_demand_stats()
    avg_bundle_cost_val = _avg_bundle_cost()
    # μ_e * c^P (procurement): mean_weights[e] = sum_t μ_et c^P_t per patient e
    mean_weights = [m * avg_bundle_cost_val for m in mean_raw]
    # σ²_e (variance) for safety stock
    var_weights = [v for v in var_raw]

    dist_scale = float(c_D_override if c_D_override is not None else c_D)
    total_c_P = float(sum(c_P.values()))  # sum_t c^P_t for safety stock coefficient

    for j in range(K_HOSP):
        dist_weights = [float(dist_matrix[j, num_J + i]) for i in range(N)]

        def _make_cost(
            dist_w: List[float],
            mean_w: List[float],
            var_w: List[float],
            c_D_val: float,
            c_P_sum: float,
        ) -> SubmodularFn:
            def f(S: SetT) -> float:
                mean_sum = 0.0
                var_sum = 0.0
                dist_sum = 0.0
                for e in S:
                    mean_sum += mean_w[e]
                    var_sum += var_w[e]
                    dist_sum += dist_w[e]
                # Paper: procurement + safety stock + transportation
                return (
                    mean_sum                                    # sum_e sum_t μ_et c^P_t
                    + c_P_sum * math.sqrt(var_sum)              # sum_t c^P_t sqrt(sum_e σ²_et)
                    + c_D_val * dist_sum                        # c_D sum_e d_ie
                )
            return f

        f_list.append(
            _make_cost(
                dist_w=dist_weights,
                mean_w=mean_weights,
                var_w=var_weights,
                c_D_val=dist_scale,
                c_P_sum=total_c_P,
            )
        )

    # Outside (in-hospital): f_0(X_0) = sum μ c^P + B * |X_0|
    def outside_cost(S: SetT) -> float:
        proc = sum(mean_weights[e] for e in S)
        return proc + B * len(S)

    f_list.append(outside_cost)

    assert len(f_list) == K_TOTAL
    return f_list


# ============================================================
# Part 5. Sanity check (optional)
# ============================================================

def sanity_check() -> None:
    """
    Basic checks to ensure f_i are callable and monotone on trivial sets.
    """
    f_list = build_f_list()
    empty = frozenset()
    singleton = frozenset({0})

    for i, f in enumerate(f_list):
        v0 = f(empty)
        v1 = f(singleton)
        if v1 < v0:
            raise ValueError(f"Function f_{i} not monotone: f({singleton}) < f(empty)")

    print("[config] Sanity check passed.")


if __name__ == "__main__":
    sanity_check()
