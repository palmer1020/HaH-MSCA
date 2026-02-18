# MSCA Core

Minimal Monotone Submodular Cost Allocation (MSCA) implementation for Hospital-at-Home assignment.

## Core Files (4)

| File | Description |
|------|-------------|
| `config_experiment.py` | Problem config, cost oracles `f_list` |
| `optimize_le_rel.py` | LE-REL solver (Lovász extension + projected subgradient) |
| `rounding_msca.py` | Mizutani k/2-approx rounding + Hungarian post-assign |
| `upgraded_msca_caps.py` | Capacity-constrained rounding (CapCG) |

## Quick Start

```bash
pip install -r requirements.txt
python config_experiment.py   # sanity check
```

## Usage

```python
from config_experiment import GROUND_SET, build_f_list, get_hospital_caps
from optimize_le_rel import solve_le_rel_projected_subgradient
from rounding_msca import round_from_X, eval_partition_cost
from upgraded_msca_caps import upgraded_msca_round_with_caps

f_list = build_f_list()
res = solve_le_rel_projected_subgradient(f_list, GROUND_SET, max_iters=500)
partition, _ = round_from_X(res.best_X, GROUND_SET, f_list)
print("Cost:", eval_partition_cost(partition, f_list))

# With capacity constraints:
caps = get_hospital_caps()
partition, feasible, diag = upgraded_msca_round_with_caps(
    res.best_X, caps, f_list, GROUND_SET
)
```

## Data

Included: `boston_exp_N100_D20_dist.npy`, `boston_exp_N100_D20_time.npy`.  
If these are missing, the config falls back to random distances for demo.
