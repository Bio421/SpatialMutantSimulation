# SpatialTumorGrowth

SpatialTumorGrowth 是一个用于二维和三维空间肿瘤生长模拟的 Julia
软件包及命令行工作流。模拟参数由 TOML 文件统一管理，并可对生成的肿瘤执行随机、
网格和边缘采样，用于分析突变信息的空间相似性。

English documentation: [README.md](README.md)

## 主要功能

- 模拟包含 WT 与 MT 细胞的二维和三维晶格肿瘤生长。
- 使用明确的随机种子生成可重复的独立模拟。
- 在同一套流程中支持 random、grid 和 margin 三种采样方法。
- 计算样本间的原始欧氏距离和突变负荷加权 Jaccard index。
- 输出结构化的 CSV、JLD2、TOML、PDF、PNG 和 SVG 文件。
- 并行批量运行多个独立肿瘤。

每次调用 `bin/run_simulation.jl` 只生成一个独立肿瘤。

## 模拟结果示例

二维肿瘤：`N=100000`、`p=1`、目标 `f_mut=0.70`、实际
`f_mut=0.70182`、随机种子 `20260836`。WT 为蓝色，MT 为红色。

<p align="center">
  <img src="docs/images/standard_result_2d_N100000_fmut0p7.png" width="58%" alt="包含 100000 个细胞的二维模拟肿瘤">
</p>

三维肿瘤：`N=300000`、`p=1`、目标 `f_mut=0.70`、实际
`f_mut=0.67808`、随机种子 `149868097`。WT 为蓝色，MT 为红色；A-C
为同一个 solid-voxel 肿瘤的三个观察角度。

<p align="center">
  <img src="docs/images/standard_result_3d_N300000_fmut0p7.png" width="100%" alt="包含 300000 个细胞的三维模拟肿瘤">
</p>

## 环境要求

- Julia 1.12（推荐 Julia 1.12.6）
- Git

### 在 macOS 安装 Julia

安装 Juliaup 和 Julia 1.12.6：

```bash
curl -fsSL https://install.julialang.org | sh
juliaup add 1.12.6
juliaup default 1.12.6
julia +1.12.6 --version
```

如果安装后暂时无法使用 `juliaup`，请重新启动终端。

### 在 Windows 安装 Julia

通过 Microsoft Store 安装 Juliaup，然后安装 Julia 1.12.6：

```powershell
winget install --name Julia --id 9NJNWW8PVKMN -e -s msstore
juliaup add 1.12.6
juliaup default 1.12.6
julia +1.12.6 --version
```

## 快速开始

克隆仓库并安装项目依赖：

```bash
git clone https://github.com/Bio421/SpatialMutantSimulation.git
cd SpatialMutantSimulation
julia +1.12.6 --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

在无图形界面的环境中运行时，先设置 GR 绘图后端：

```bash
export GKSwstype=100
```

仓库提供两个标准预设：

| 预设 | 维度 | 最终细胞数 | 随机采样数 | 采样方法 |
|---|---:|---:|---:|---|
| `config/presets/2d.toml` | 二维 | 100,000 | 100 | random、grid、margin |
| `config/presets/3d.toml` | 三维 | 300,000 | 300 | random、grid、margin |

正式模拟前可以先验证预设：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1 --validate-only
```

`--validate-only` 会读取 TOML 文件、检查参数并显示本次运行设置，但不会生长肿瘤或
写入模拟结果。

运行一个三维肿瘤：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1
```

将同一命令中的配置路径替换为 `config/presets/2d.toml`，即可运行二维预设。
每个独立肿瘤应使用不同的正整数 `--tumour-id`。

也可以在命令中指定输出根目录：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1 \
  --output-root results/my_run
```

只有需要替换同一肿瘤已有的输出目录时，才添加 `--overwrite`。

## 配置参数

从最接近的预设创建配置文件，再编辑副本：

```bash
cp config/presets/3d.toml config/my_3d.toml
vim config/my_3d.toml
```

在 Vim 中按 `i` 进入编辑模式。修改完成后按 `Esc`，输入 `:wq` 并按 Enter
保存退出；输入 `:q!` 可以不保存退出。

常用参数如下：

| 区段 | 参数 | 说明 |
|---|---|---|
| `simulation` | `dimension` | 空间维度，设为 `2` 或 `3` |
| `simulation` | `end_population` | 最终存活细胞数 `N` |
| `simulation` | `push_radius` | 欧氏推动或搜索距离 `p` |
| `simulation` | `mutant_start_population` | 引入 MT 时的细胞数 `n1` |
| `simulation` | `mt_fitness` | MT 出生率的加性优势 |
| `simulation` | `target_fmut` | 目标终点 MT 比例 |
| `simulation` | `fmut_tolerance` | `target_fmut` 两侧允许的半宽度 |
| `simulation` | `master_seed` | 用于重复独立模拟的主随机种子 |
| `sampling` | `methods` | `random`、`grid`、`margin` 的不重复子集 |
| `sampling` | `sample_shape` | 样本尺寸；二维写两个数，三维写三个数 |
| `sampling` | `random_sample_count` | 随机采样数量 `Q` |
| `sampling` | `minimum_occupancy` | 接受样本所需的最低细胞占据率 |
| `sampling` | `mutation_filter` | `"none"` 保留全部突变；数值表示突变频率阈值 |
| `sampling` | `distance_bin_width` | 原始欧氏距离的 bin 宽度 |
| `output` | `root` | 默认输出根目录 |
| `output` | `make_plots` | 是否生成肿瘤图 |
| `plotting` | `formats` | 从 PDF、PNG 和 SVG 中选择输出格式 |

例如，以下参数表示三维模拟使用 `N=300000`、`p=5`、`n1=100`、目标
`f_mut=0.35`，并进行 300 次随机采样：

```toml
[simulation]
dimension = 3
end_population = 300000
push_radius = 5
mutant_start_population = 100
target_fmut = 0.35

[sampling]
sample_shape = [5, 5, 4]
random_sample_count = 300
mutation_filter = "none"

[output]
root = "results/3d_p5_fmut035"
```

复制预设后，其中其他必填参数应继续保留。`target_fmut` 是结果接受条件，并不是
强制指定的最终值；如果终点 MT 比例超出
`target_fmut ± fmut_tolerance`，运行状态会记录为 `rejected_fraction`。

验证并运行新配置：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/my_3d.toml --tumour-id 1 --validate-only
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/my_3d.toml --tumour-id 1
```

全部参数、合法范围和预设值见 [docs/PARAMETERS.md](docs/PARAMETERS.md)。

## 固定样本数量

正常返回的每个取样层次均包含预设数量的合格、互不重叠区域，而不只核对各层合计数量。
网格和边缘取样在初次定位足额时保留原有位置；某层不足时，尝试不同起始偏移的合格
平铺候选，并按原定目标位置就近重新安排该层区域。随机取样的初始搜索不足时，也会
尝试这些平铺偏移。补足过程中不缩小组织块、不降低最低占据率，也不重复使用区域。

若搜索仍未找到足额布局，`sample_tumour` 在构建样本及样本对前抛出
`IncompleteSamplingError`，不会把少取的结果作为正常分析输出。Julia接口中的
`require_complete=false` 仅供查看不完整布局；`save_results` 不允许发布这类诊断结果。
这些检查不重算或改写已有论文结果。

## 输出文件

结果保存在 `[output].root` 下；如果使用 `--output-root`，则保存在该参数指定的
目录下。单个肿瘤的目录结构如下：

```text
<输出根目录>/
└── dimension_3d/
    └── p_5/
        └── fmut_0.35/
            └── tumour_0001/
```

| 文件 | 说明 |
|---|---|
| `run_metadata.toml` | 运行状态、参数、随机种子、指标定义和图片名称 |
| `tumour_summary.csv` | 细胞数、MT 比例、迭代次数和状态的单行汇总 |
| `tumour_state.jld2` | `save_state=true` 时保存的晶格和谱系状态 |
| `<method>_samples.csv.gz` | 样本编号、中心坐标、占据率、MT 比例、突变编号和采样种子 |
| `<method>_pairs.csv.gz` | 样本对坐标、原始欧氏距离、Jaccard index、MT 比例和采样种子 |
| `sampling_summary.csv` | 按距离 bin 汇总的样本对数量和 Jaccard index 统计量 |
| `tumour.pdf`、`tumour.png`、`tumour.svg` | 按配置格式生成的肿瘤图 |

`<method>` 表示 `random`、`grid` 或 `margin`。只有启用的采样方法才会生成
对应的 sample 和 pair 文件。真实的零 Jaccard index 保存为 `0.0`；只有突变并集
为空时才保存为缺失值。

每次运行最终会记录以下一种状态：

| 状态 | 含义 |
|---|---|
| `complete` | 达到最终细胞数，且终点 MT 比例位于接受区间内 |
| `rejected_fraction` | 生长完成，但实际 MT 比例超出接受区间 |
| `extinct` | 存活细胞数降为零 |
| `simulation_failed` | 达到设定的模拟限制仍未完成 |

所有状态都会保留 `run_metadata.toml` 和 `tumour_summary.csv`；只有
`complete` 状态会生成采样文件和图片。完整字段和指标定义见
[docs/OUTPUT_FORMAT.md](docs/OUTPUT_FORMAT.md)。

## 批量运行

批处理配置用于运行多个独立肿瘤。每个 `[[jobs]]` 条目指定一个配置文件和唯一的
肿瘤编号：

```toml
max_parallel = 4

[[jobs]]
config_path = "../my_3d.toml"
tumour_id = 1

[[jobs]]
config_path = "../my_3d.toml"
tumour_id = 2
```

将文件保存为 `config/batches/my_batch.toml`，然后验证并运行：

```bash
julia +1.12.6 --project=. bin/run_batch.jl \
  --batch-config config/batches/my_batch.toml --validate-only
julia +1.12.6 --project=. bin/run_batch.jl \
  --batch-config config/batches/my_batch.toml \
  --output-root results/batch --max-parallel 4
```

批处理程序会写入 `batch_status.csv`，并在 `logs/` 中保存每个子进程的日志。
程序会记录各肿瘤的最终状态，但不会自动重试。

## 测试

运行全部测试：

```bash
julia +1.12.6 --project=. -e 'using Pkg; Pkg.test()'
```

也可以分别运行小规模二维和三维端到端测试：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config test/fixtures/config/2d_small.toml --tumour-id 1 \
  --output-root tmp/smoke_2d --overwrite
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config test/fixtures/config/3d_small.toml --tumour-id 1 \
  --output-root tmp/smoke_3d --overwrite
```

## 引用与许可证

引用信息见 [CITATION.cff](CITATION.cff)。本项目使用
[MIT License](LICENSE)。
