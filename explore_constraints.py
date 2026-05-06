"""Bulk exploration of constraint/objective splits for a circuit.

Enumerates all subsets of specs as constraints, runs NSGA-II for each
combination, and aggregates results for comparison.

Usage:
    python explore_constraints.py \
        --yaml ngspice_inputs/yaml_files/comparator_gf180.yaml \
        --pop_size 50 --n_gen 80 --output_dir ./results/explore
"""

import os
import subprocess
import sys
import time
from itertools import combinations

import click
import pandas as pd
import yaml

from utils import load_yaml


def enumerate_splits(all_specs, min_objectives=1, min_constraints=0,
                     max_combinations=None):
    """Generate (constraint_specs, objective_specs) pairs."""
    splits = []
    all_specs = list(all_specs)
    n = len(all_specs)

    for n_constr in range(n + 1):
        if n_constr < min_constraints:
            continue
        n_obj = n - n_constr
        if n_obj < min_objectives:
            continue

        for constr_combo in combinations(all_specs, n_constr):
            constraint_set = set(constr_combo)
            objective_set = set(all_specs) - constraint_set
            if len(objective_set) == 0:
                continue
            splits.append((sorted(constraint_set), sorted(objective_set)))

    if max_combinations is not None and len(splits) > max_combinations:
        splits = splits[:max_combinations]

    return splits


def build_run_name(circuit, constraint_specs):
    if constraint_specs:
        constr_str = '+'.join(sorted(constraint_specs))
    else:
        constr_str = 'noconstr'
    return f"{circuit}_constr-{constr_str}"


def run_one_split(yaml_path, constraint_specs, objective_specs,
                  pop_size, n_gen, seed, output_dir, corner_sim,
                  morl_root, verbose):
    """Run optimize.py for a single constraint/objective split."""
    cmd = [
        sys.executable, 'optimize.py',
        '--yaml', yaml_path,
        '--pop_size', str(pop_size),
        '--n_gen', str(n_gen),
        '--seed', str(seed),
        '--output_dir', output_dir,
        '--morl_root', morl_root,
    ]

    if constraint_specs:
        cmd += ['--constraints', ','.join(constraint_specs)]
    if objective_specs:
        cmd += ['--objectives', ','.join(objective_specs)]
    if corner_sim:
        cmd.append('--corner_sim')
    else:
        cmd.append('--no-corner_sim')
    if not verbose:
        cmd.append('--quiet')

    result = subprocess.run(
        cmd,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"ERROR running split constraints={constraint_specs}:")
        print(result.stderr[-500:])
        return None

    return result.stdout


@click.command()
@click.option('--yaml', 'yaml_path', required=True,
              help='Path to circuit YAML config.')
@click.option('--min_objectives', default=1, type=int,
              help='Minimum number of objectives in each split.')
@click.option('--min_constraints', default=0, type=int,
              help='Minimum number of constraints in each split.')
@click.option('--max_combinations', default=None, type=int,
              help='Limit number of combinations (for large N).')
@click.option('--pop_size', default=50, type=int,
              help='NSGA-II population size per split.')
@click.option('--n_gen', default=80, type=int,
              help='Number of generations per split.')
@click.option('--seed', default=42, type=int)
@click.option('--output_dir', default='./results/explore')
@click.option('--corner_sim/--no-corner_sim', default=False)
@click.option('--num_workers', default=1, type=int,
              help='Number of parallel workers for splits.')
@click.option('--morl_root', default='../morl-ckt-sizing')
@click.option('--verbose', is_flag=True)
def main(yaml_path, min_objectives, min_constraints, max_combinations,
         pop_size, n_gen, seed, output_dir, corner_sim, num_workers,
         morl_root, verbose):
    """Enumerate all constraint/objective splits and run NSGA-II on each."""

    yaml_data = load_yaml(yaml_path)
    all_specs = list(yaml_data['target_specs'].keys())
    circuit = os.path.splitext(os.path.basename(yaml_path))[0]

    splits = enumerate_splits(
        all_specs,
        min_objectives=min_objectives,
        min_constraints=min_constraints,
        max_combinations=max_combinations,
    )

    print(f"Circuit: {circuit}")
    print(f"Specs ({len(all_specs)}): {all_specs}")
    print(f"Combinations to run: {len(splits)}")
    print(f"Budget per combo: pop_size={pop_size}, n_gen={n_gen}")
    print(f"Output: {output_dir}")
    print()

    results = []

    for i, (constr, obj) in enumerate(splits):
        run_name = build_run_name(circuit, constr)
        print(f"[{i+1}/{len(splits)}] {run_name}")
        print(f"    constraints: {constr}")
        print(f"    objectives: {obj}")

        out = run_one_split(
            yaml_path=yaml_path,
            constraint_specs=constr,
            objective_specs=obj,
            pop_size=pop_size,
            n_gen=n_gen,
            seed=seed,
            output_dir=output_dir,
            corner_sim=corner_sim,
            morl_root=morl_root,
            verbose=verbose,
        )

        if out is not None:
            results.append({
                'run_name': run_name,
                'n_constraints': len(constr),
                'n_objectives': len(obj),
                'constraint_specs': constr,
                'objective_specs': obj,
                'status': 'completed',
            })
        else:
            results.append({
                'run_name': run_name,
                'n_constraints': len(constr),
                'n_objectives': len(obj),
                'constraint_specs': constr,
                'objective_specs': obj,
                'status': 'failed',
            })

    # Aggregate summary
    df = pd.DataFrame(results)
    summary_path = os.path.join(output_dir, 'all_combinations.csv')
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(summary_path, index=False)

    print(f"\nDone. {df['status'].value_counts().to_dict()}")
    print(f"Summary: {summary_path}")


if __name__ == '__main__':
    main()
