# primitive-algo — 传统优化算法 Baseline

使用 NSGA-II（多目标遗传算法）对模拟电路进行参数优化，作为 `morl-ckt-sizing`（基于强化学习的电路优化）的对比基准。

两者共享相同的仿真后端（ngspice + CircuitClass），确保性能差异仅来自算法本身。

## 项目结构

```
primitive-algo/
├── optimize.py                 # 核心 CLI：基于 pymoo 的 NSGA-II 优化
├── explore_constraints.py      # 批量遍历约束/目标的所有组合
├── utils.py                    # YAML 加载、指标映射、结果保存
├── requirements.txt
├── ngspice_inputs/             # 电路配置文件（从 morl-ckt-sizing 复制）
│   ├── yaml_files/             # 4 个电路的 YAML 配置
│   └── netlist/                # 60 个 .cir 网表文件
└── results/                    # 输出目录（gitignore）
```

## 快速开始

```bash
conda activate morl
cd primitive-algo

# 冒烟测试：比较器，小规模，快速验证
python optimize.py \
    --yaml ngspice_inputs/yaml_files/comparator_gf180.yaml \
    --pop_size 10 --n_gen 5 --seed 42 --no-corner_sim

# 完整运行：比较器，100×200 代
python optimize.py \
    --yaml ngspice_inputs/yaml_files/comparator_gf180.yaml \
    --pop_size 100 --n_gen 200 --seed 42 --no-corner_sim \
    --output_dir ./results/comp_full
```

## 约束与目标的指定

通过 `--constraints` 或 `--objectives` 命令行参数灵活划分：

```bash
# delay_max 作为硬约束，power_max 作为优化目标
python optimize.py --yaml ... --constraints delay_max

# 显式指定目标（其余自动变为约束）
python optimize.py --yaml ... --objectives gain_min,ugbw_min,phm_min

# 两者都指定（必须覆盖所有指标）
python optimize.py --yaml ... \
    --constraints gain_min,phm_min \
    --objectives ugbw_min,ibias_max,vswing_min,t_settle_max

# 都不指定 → 全部指标作为目标，无约束
python optimize.py --yaml ...
```

**约束行为**：
- `_max` 指标（越小越好，如 delay、power）：`raw_value <= target_specs.hi`
- `_min` 指标（越大越好，如 gain、ugbw）：`raw_value >= target_specs.lo`
- 不满足约束的解被标记为 `feasible=0`，NSGA-II 的约束支配机制确保可行解永远优于不可行解

## 完整参数列表

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--yaml` | 必填 | 电路 YAML 配置文件路径 |
| `--constraints` | None | 逗号分隔的约束指标名 |
| `--objectives` | None | 逗号分隔的目标指标名 |
| `--pop_size` | 100 | 种群大小 |
| `--n_gen` | 200 | 最大代数 |
| `--seed` | 42 | 随机种子 |
| `--output_dir` | `./results` | 结果输出目录 |
| `--run_name` | 自动生成 | 运行名称 |
| `--corner_sim` / `--no-corner_sim` | False | 是否在所有 PVT 工艺角下仿真 |
| `--num_process` | YAML 中的值 | 每次评估的并行 ngspice 进程数 |
| `--morl_root` | `../morl-ckt-sizing` | morl-ckt-sizing 项目路径（用于导入仿真后端） |
| `--verbose` / `--quiet` | False | 显示 pymoo 进度输出 |

## 批量遍历约束组合

```bash
python explore_constraints.py \
    --yaml ngspice_inputs/yaml_files/comparator_gf180.yaml \
    --pop_size 50 --n_gen 80 \
    --output_dir ./results/explore

# 限制组合范围
python explore_constraints.py \
    --yaml ngspice_inputs/yaml_files/two_stage_opamp_gf180.yaml \
    --min_objectives 2 --min_constraints 1 \
    --max_combinations 20 \
    --pop_size 30 --n_gen 50
```

组合数：比较器 3 种，运放 63 种，LDO 511 种。可使用 `--max_combinations` 限制数量。

## 输出格式

每次运行在 `results/{run_name}/` 下生成四个文件：

| 文件 | 内容 |
|---|---|
| `pareto_front.csv` | 最终非支配解集：参数值、目标值（越大越好）、可行性 |
| `history.csv` | 所有代的所有评估个体 |
| `summary.json` | 摘要统计：评估数、失败数、Pareto 解数、可行解数 |
| `config.yaml` | CLI 参数快照，方便复现 |

`explore_constraints.py` 额外生成 `all_combinations.csv`：所有组合的运行状态汇总。

## 电路类型

| 电路 | 参数数 | 指标数 | 工艺 |
|---|---|---|---|
| `comparator_gf180` | 6（晶体管宽度） | 2（delay, power） | GF180 |
| `two_stage_opamp_gf180` | 7（宽度+补偿电容） | 6（gain, ugbw, phm, ibias, vswing, t_settle） | GF180 |
| `cascode_miller_opamp_gf180` | 10 | 6 | GF180 |
| `ldo_sky130` | 13 | 9（Vdrop, PSRR×6, phm×2） | Sky130 |

## 与 MORL 的对比

NSGA-II 和 `morl-ckt-sizing`（GPI-PD 强化学习）使用完全相同的：
- **电路配置**（同一套 YAML 文件）
- **仿真后端**（`NgSpiceWrapper` + `CircuitClass`，通过 `--morl_root` 导入）
- **工艺库**（GF180 / Sky130 SPICE 模型）

因此性能差异（Pareto 前沿质量、超体积、运行时间）完全来自算法差异，可直接对比。

对比方式：分别在相同电路上运行相同评估预算的 NSGA-II 和 MORL，比较 `pareto_front.csv` 中的超体积和解集分布。
