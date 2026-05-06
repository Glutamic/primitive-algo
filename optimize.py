"""NSGA-II optimization of analog circuits via ngspice.

Uses pymoo's NSGA-II with constraint handling to produce a Pareto front
of circuit designs. Reuses the morl-ckt-sizing simulation backend
(NgSpiceWrapper + CircuitClass) for identical simulation behavior.

Usage:
    python optimize.py --yaml ngspice_inputs/yaml_files/comparator_gf180.yaml \
        --constraints delay_max --pop_size 100 --n_gen 200 --seed 42
"""

import os
import sys
import time
import threading
from collections import OrderedDict
from datetime import datetime
from multiprocessing.dummy import Pool as ThreadPool

import click
import numpy as np
import pandas as pd

from pymoo.core.problem import ElementwiseProblem
from pymoo.core.callback import Callback
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.parallelization.starmap import StarmapParallelization

from utils import (
    build_constraints,
    build_objectives,
    load_yaml,
    raw_key,
    resolve_constraints_and_objectives,
    save_results,
)


class AnalogOptProblem(ElementwiseProblem):
    """pymoo ElementwiseProblem for analog circuit sizing with ngspice."""

    def __init__(self, yaml_data, netlist_paths, project_root,
                 constraint_specs, objective_specs, target_specs,
                 sim_env_class, corner_sim, num_process, yaml_path,
                 n_workers=1):
        self.params_id = list(yaml_data['params'].keys())
        params_bounds = list(yaml_data['params'].values())
        n_var = len(self.params_id)
        xl = np.array([float(lo) for lo, _hi in params_bounds])
        xu = np.array([float(hi) for _lo, hi in params_bounds])

        self.constraint_specs = constraint_specs
        self.objective_specs = objective_specs
        self.target_specs = target_specs
        self.corner_sim = corner_sim

        n_obj = len(objective_specs)
        n_constr = len(constraint_specs)

        if n_obj == 0:
            raise ValueError("NSGA-II requires at least 1 objective. "
                           "Check your --constraints/--objectives split.")

        # Set up parallel evaluation runner
        if n_workers > 1:
            self._pool = ThreadPool(processes=n_workers)
            elementwise_runner = StarmapParallelization(self._pool.starmap)
        else:
            self._pool = None
            elementwise_runner = None

        kwargs = dict(
            n_var=n_var,
            n_obj=n_obj,
            n_constr=n_constr,
            xl=xl,
            xu=xu,
        )
        if elementwise_runner is not None:
            kwargs['elementwise_runner'] = elementwise_runner

        super().__init__(**kwargs)

        # Set up simulation environment
        if corner_sim:
            sim_netlists = netlist_paths
        else:
            sim_netlists = [netlist_paths[0]]

        # Pass yaml_path so CircuitClass can detect circuit type (comparator/ldo).
        # When design_netlists is provided, yaml_path is only used for name detection.
        self.sim_env = sim_env_class(
            yaml_path=os.path.basename(yaml_path),
            path=project_root,
            design_netlists=sim_netlists,
            num_process=num_process,
        )

        # Store raw spec keys for worst-case aggregation
        self._raw_spec_keys = None
        self._lock = threading.Lock()

        self.num_failed = 0
        self.num_evaluated = 0

    def _raw_spec_keys_list(self):
        """Return ordered list of raw spec keys for the circuit type."""
        if self._raw_spec_keys is not None:
            return self._raw_spec_keys
        all_target_keys = list(self.target_specs.keys())
        self._raw_spec_keys = [raw_key(tk) for tk in all_target_keys]
        return self._raw_spec_keys

    def _evaluate(self, x, out, *args, **kwargs):
        param_dict = OrderedDict(zip(self.params_id, x))

        try:
            _states, specs_list, _infos = self.sim_env.run(param_dict)

            if self.corner_sim and len(specs_list) > 1:
                raw_specs = self._worst_case_specs(specs_list)
            else:
                raw_specs = specs_list[0]

            out['F'] = build_objectives(raw_specs, self.objective_specs)

            if self.n_constr > 0:
                out['G'] = build_constraints(
                    raw_specs, self.constraint_specs, self.target_specs)

            # Note: to populate history with raw specs, we attach them
            # to a side channel. pymoo doesn't store per-individual metadata,
            # so the callback accesses this via the problem.
            self._last_raw_specs = raw_specs
            self._last_feasible = True
            if self.n_constr > 0:
                self._last_feasible = bool(np.all(out['G'] <= 0))

        except Exception:
            out['F'] = np.full(self.n_obj, 1e10)
            if self.n_constr > 0:
                out['G'] = np.full(self.n_constr, 1e10)
            self._last_raw_specs = {}
            self._last_feasible = False
            with self._lock:
                self.num_failed += 1
        finally:
            with self._lock:
                self.num_evaluated += 1

    def _worst_case_specs(self, specs_list):
        """Per-spec worst-case across PVT corners (mirrors env.py logic)."""
        raw_keys = self._raw_spec_keys_list()
        all_specs = np.array([
            [float(spec[rk]) for rk in raw_keys]
            for spec in specs_list
        ])

        if all_specs.shape[0] <= 1:
            return specs_list[0]

        # _max specs: higher = worse, so negate before argmin
        reverse_indices = [
            i for i, rk in enumerate(raw_keys)
            if rk + '_max' in self.target_specs
        ]
        worst = all_specs.copy()
        worst[:, reverse_indices] *= -1.0
        worst_idx = np.argmin(worst, axis=0)
        worst_vals = all_specs[worst_idx, np.arange(all_specs.shape[1])]

        return dict(zip(raw_keys, worst_vals))

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __del__(self):
        self.close()

class OptimizationCallback(Callback):
    """Records population at each generation for later analysis."""

    def __init__(self, problem):
        super().__init__()
        self.problem = problem
        self.history = []

    def notify(self, algorithm, **kwargs):
        pop = algorithm.pop
        gen = algorithm.n_gen

        records = []
        for i in range(len(pop)):
            x = pop[i].X
            f = pop[i].F
            g = pop[i].G if pop[i].G is not None else np.array([])
            feasible = bool(np.all(g <= 0)) if len(g) > 0 else True

            rec = {
                'gen': gen,
                'feasible': int(feasible),
            }
            for j, pid in enumerate(self.problem.params_id):
                rec[f'param_{pid}'] = x[j]
            for j, spec_key in enumerate(self.problem.objective_specs):
                rec[f'obj_{spec_key}'] = float(-f[j])  # bigger is better
            for k, spec_key in enumerate(self.problem.constraint_specs):
                rec[f'constr_{spec_key}'] = float(g[k]) if len(g) > 0 else 0.0

            records.append(rec)
        self.history.append(pd.DataFrame(records))


def _parse_spec_list(ctx, param, value):
    """Parse comma-separated spec names into a list."""
    if value is None:
        return None
    parts = [s.strip() for s in value.split(',') if s.strip()]
    return parts if parts else None


@click.command()
@click.option('--yaml', 'yaml_path', required=True,
              help='Path to circuit YAML config.')
@click.option('--constraints', default=None, callback=_parse_spec_list,
              help='Comma-separated spec names to use as constraints '
                   '(e.g., "delay_max,power_max"). Remaining become objectives.')
@click.option('--objectives', default=None, callback=_parse_spec_list,
              help='Comma-separated spec names to use as objectives. '
                   'Remaining become constraints.')
@click.option('--pop_size', default=100, type=int,
              help='NSGA-II population size.')
@click.option('--n_gen', default=200, type=int,
              help='Number of generations.')
@click.option('--seed', default=42, type=int,
              help='Random seed.')
@click.option('--output_dir', default='./results',
              help='Output directory for results.')
@click.option('--run_name', default=None,
              help='Run name (default: auto-generated from YAML + timestamp).')
@click.option('--corner_sim/--no-corner_sim', default=False,
              help='Simulate over all PVT corners (worst-case per spec).')
@click.option('--num_process', default=None, type=int,
              help='Parallel ngspice processes per evaluation.')
@click.option('--n_workers', default=1, type=int,
              help='Number of parallel workers for evaluating individuals. '
                   'Uses ThreadPool (os.system releases GIL). Default: 1 (sequential).')
@click.option('--morl_root', default='../morl-ckt-sizing',
              help='Path to morl-ckt-sizing project root for eval_engines import.')
@click.option('--verbose/--quiet', default=False,
              help='Show pymoo progress output.')
def main(yaml_path, constraints, objectives, pop_size, n_gen, seed,
         output_dir, run_name, corner_sim, num_process, n_workers,
         morl_root, verbose):
    """Run NSGA-II on an analog circuit sizing problem.

    Uses pymoo's NSGA-II with constrained dominance to find Pareto-optimal
    circuit designs. Constraints and objectives are specified from the YAML
    target_specs via --constraints/--objectives.

    \b
    Examples:
      # All specs as objectives, no constraints
      python optimize.py --yaml comparator_gf180.yaml --pop_size 50 --n_gen 80

      # delay_max as constraint, power_max as objective
      python optimize.py --yaml comparator_gf180.yaml --constraints delay_max --pop_size 50 --n_gen 80

      # Explicit split
      python optimize.py --yaml opamp.yaml --constraints gain_min,phm_min --objectives ugbw_min,ibias_max,vswing_min,t_settle_max
    """
    # --- Path resolution ---
    morl_root = os.path.abspath(morl_root)
    project_root = os.path.dirname(os.path.abspath(yaml_path))
    # Walk up to find primitive-algo root (where ngspice_inputs lives)
    primitive_root = os.getcwd()

    # Add morl-ckt-sizing to Python path for eval_engines import
    if morl_root not in sys.path:
        sys.path.insert(0, morl_root)

    from eval_engines.ngspice.CircuitClass import CircuitClass

    # --- Load YAML ---
    yaml_data = load_yaml(yaml_path)
    all_specs = list(yaml_data['target_specs'].keys())

    if num_process is None:
        num_process = yaml_data.get('num_process', 1)

    # Netlist paths: resolve relative to morl_root
    netlist_paths = list(yaml_data['dsn_netlist'])

    # --- Resolve constraints/objectives ---
    constraint_specs, objective_specs = resolve_constraints_and_objectives(
        all_specs, constraints, objectives)

    # --- Generate run name ---
    if run_name is None:
        circuit = os.path.splitext(os.path.basename(yaml_path))[0]
        constr_str = '+'.join(sorted(constraint_specs)) if constraint_specs else 'noconstr'
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        run_name = f"{circuit}_{ts}_constr-{constr_str}"

    # --- Create problem ---
    problem = AnalogOptProblem(
        yaml_data=yaml_data,
        netlist_paths=netlist_paths,
        project_root=morl_root,
        constraint_specs=constraint_specs,
        objective_specs=objective_specs,
        target_specs=yaml_data['target_specs'],
        sim_env_class=CircuitClass,
        corner_sim=corner_sim,
        num_process=num_process,
        yaml_path=yaml_path,
        n_workers=n_workers,
    )

    # --- Algorithm ---
    mutation_prob = 1.0 / problem.n_var if problem.n_var > 0 else 0.1
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(prob=mutation_prob, eta=20),
        eliminate_duplicates=True,
    )

    # --- Callback ---
    callback = OptimizationCallback(problem)

    # --- Optimize ---
    t_start = time.time()
    res = minimize(
        problem,
        algorithm,
        termination=('n_gen', n_gen),
        seed=seed,
        verbose=verbose,
        callback=callback,
    )
    wall_time = time.time() - t_start

    # --- Save results ---
    config = {
        'yaml_path': yaml_path,
        'constraint_specs': constraint_specs,
        'objective_specs': objective_specs,
        'pop_size': pop_size,
        'n_gen': n_gen,
        'seed': seed,
        'corner_sim': corner_sim,
        'num_process': num_process,
    }
    save_results(output_dir, run_name, res, problem, config, callback)
    problem.close()

    # --- Report ---
    n_feasible = 0
    if callback.history:
        for rec in callback.history[-1].to_dict('records'):
            if rec['feasible']:
                n_feasible += 1

    n_pareto = len(res.F) if res.F is not None else 0

    print(f"\nRun: {run_name}")
    print(f"  Evaluations: {problem.num_evaluated}")
    print(f"  Failed: {problem.num_failed}")
    print(f"  Pareto front size: {n_pareto}")
    print(f"  Feasible in final pop: {n_feasible}/{pop_size}")
    print(f"  Wall time: {wall_time:.1f}s")
    print(f"  Results saved to: {os.path.join(output_dir, run_name)}")


if __name__ == '__main__':
    main()
