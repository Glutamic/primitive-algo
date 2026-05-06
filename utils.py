import os
import json
import yaml
import numpy as np
import pandas as pd
from collections import OrderedDict


def load_yaml(yaml_path):
    with open(yaml_path, 'r') as f:
        return yaml.full_load(f)


def get_all_spec_keys(target_specs):
    """Return the list of all target spec keys from the YAML."""
    return list(target_specs.keys())


def spec_direction(target_key):
    """Return 'min' for maximize (_min) specs, 'max' for minimize (_max) specs."""
    if target_key.endswith('_min'):
        return 'min'
    elif target_key.endswith('_max'):
        return 'max'
    raise ValueError(f"Target spec key must end with _min or _max: {target_key}")


def raw_key(target_key):
    """Strip the _min/_max suffix to get the raw key used in CircuitClass output."""
    for suffix in ('_min', '_max'):
        if target_key.endswith(suffix):
            return target_key[:-len(suffix)]
    raise ValueError(f"Target spec key must end with _min or _max: {target_key}")


def validate_spec_selection(selected, all_specs, param_name):
    """Validate that all selected spec names exist in the YAML target_specs."""
    selected_set = set(selected)
    valid = set(all_specs)
    invalid = selected_set - valid
    if invalid:
        raise ValueError(
            f"Unknown spec(s) in --{param_name}: {sorted(invalid)}. "
            f"Available: {sorted(valid)}"
        )


def resolve_constraints_and_objectives(all_specs, constraints, objectives):
    """Resolve constraints and objectives from CLI inputs.

    Returns (constraint_specs, objective_specs) as lists.
    Raises ValueError if the combination is invalid.
    """
    if constraints is not None and objectives is not None:
        validate_spec_selection(constraints, all_specs, 'constraints')
        validate_spec_selection(objectives, all_specs, 'objectives')
        constraint_set = set(constraints)
        objective_set = set(objectives)
        overlap = constraint_set & objective_set
        if overlap:
            raise ValueError(f"Specs cannot be both constraints and objectives: {overlap}")
        union = constraint_set | objective_set
        missing = set(all_specs) - union
        if missing:
            raise ValueError(
                f"Not all specs assigned. Missing: {missing}. "
                f"Use --constraints or --objectives to assign them."
            )
        return list(constraint_set), list(objective_set)
    elif constraints is not None:
        validate_spec_selection(constraints, all_specs, 'constraints')
        constraint_set = set(constraints)
        objective_set = set(all_specs) - constraint_set
        if not objective_set:
            raise ValueError("All specs are constraints and none are objectives. "
                           "NSGA-II requires at least 1 objective.")
        return list(constraint_set), list(objective_set)
    elif objectives is not None:
        validate_spec_selection(objectives, all_specs, 'objectives')
        objective_set = set(objectives)
        constraint_set = set(all_specs) - objective_set
        return list(constraint_set), list(objective_set)
    else:
        # Default: all specs are objectives, none are constraints
        return [], list(all_specs)


def build_objectives(raw_specs, objective_specs):
    """Build objective values from raw simulation output.

    Returns array in pymoo F space (to be minimized).
    For _max specs: F = +raw  (pymoo minimizes raw → smaller raw = better)
    For _min specs: F = -raw  (pymoo minimizes -raw → larger raw = better)
    """
    F = np.empty(len(objective_specs))
    for j, spec_key in enumerate(objective_specs):
        rk = raw_key(spec_key)
        direction = spec_direction(spec_key)
        val = float(raw_specs[rk])
        if direction == 'max':
            F[j] = val
        else:  # 'min'
            F[j] = -val
    return F


def build_constraints(raw_specs, constraint_specs, target_specs):
    """Build constraint values from raw simulation output.

    Returns array in pymoo G space (g(x) <= 0 means feasible).
    For _max specs: raw - target_hi <= 0
    For _min specs: target_lo - raw <= 0
    """
    G = np.empty(len(constraint_specs))
    for k, spec_key in enumerate(constraint_specs):
        rk = raw_key(spec_key)
        direction = spec_direction(spec_key)
        val = float(raw_specs[rk])
        lo, hi = float(target_specs[spec_key][0]), float(target_specs[spec_key][1])
        if direction == 'max':
            G[k] = val - hi
        else:  # 'min'
            G[k] = lo - val
    return G


def raw_to_obj(raw_val, spec_key):
    """Convert a raw spec value to 'bigger is better' objective space."""
    if spec_direction(spec_key) == 'max':
        return -raw_val
    else:
        return raw_val


def save_results(output_dir, run_name, res, problem, config, callback):
    """Save optimization results to disk."""
    run_dir = os.path.join(output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    # 1. Pareto front CSV
    if res.X is None or len(res.X) == 0:
        # No solutions found (all infeasible or all failed)
        pd.DataFrame(columns=['feasible']).to_csv(
            os.path.join(run_dir, 'pareto_front.csv'), index=False)
        pareto_X = np.array([])
        pareto_F = np.array([])
        pareto_G = np.array([])
    else:
        pareto_X = res.X if res.X.ndim == 2 else res.X.reshape(1, -1)
        pareto_F = res.F if res.F.ndim == 2 else res.F.reshape(1, -1)
        if res.G is not None and res.G.size > 0:
            pareto_G = res.G if res.G.ndim == 2 else res.G.reshape(-1, 1)
        else:
            pareto_G = np.zeros((len(pareto_X), 0))

    if len(pareto_X) > 0:
        pareto_records = []
        for i in range(len(pareto_X)):
            if pareto_G.ndim == 2 and pareto_G.shape[1] > 0:
                feas = int(np.all(pareto_G[i] <= 0))
            elif pareto_G.ndim == 1 and len(pareto_G) > 0:
                feas = int(pareto_G[i] <= 0)
            else:
                feas = 1
            rec = {'feasible': feas}
            for j, pid in enumerate(problem.params_id):
                rec[f'param_{pid}'] = pareto_X[i][j]
            for j, spec_key in enumerate(problem.objective_specs):
                rec[f'obj_{spec_key}'] = -pareto_F[i][j]  # bigger is better
            pareto_records.append(rec)
        pd.DataFrame(pareto_records).to_csv(os.path.join(run_dir, 'pareto_front.csv'), index=False)

    # 2. History CSV
    if callback and callback.history:
        pd.concat(callback.history, ignore_index=True).to_csv(
            os.path.join(run_dir, 'history.csv'), index=False)

    # 3. Config YAML
    config_out = dict(config)
    config_out['n_params'] = problem.n_var
    config_out['n_objectives'] = problem.n_obj
    config_out['n_constraints'] = problem.n_constr
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config_out, f, default_flow_style=False)

    # 4. Summary JSON
    if len(pareto_X) > 0 and pareto_G.ndim == 2 and pareto_G.shape[1] > 0:
        feasible_mask = np.all(pareto_G <= 0, axis=1)
        n_feasible = int(np.sum(feasible_mask))
    elif len(pareto_X) > 0 and pareto_G.ndim == 1:
        feasible_mask = pareto_G <= 0
        n_feasible = int(np.sum(feasible_mask))
    elif len(pareto_X) > 0:
        n_feasible = len(pareto_X)  # no constraints → all feasible
    else:
        n_feasible = 0

    summary = {
        'run_name': run_name,
        'n_params': problem.n_var,
        'n_objectives': problem.n_obj,
        'n_constraints': problem.n_constr,
        'constraint_specs': config.get('constraint_specs', []),
        'objective_specs': config.get('objective_specs', []),
        'n_evaluations': problem.num_evaluated,
        'n_failed_simulations': problem.num_failed,
        'n_pareto_optimal': len(pareto_X),
        'n_feasible_pareto': n_feasible,
    }
    with open(os.path.join(run_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
