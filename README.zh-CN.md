# SpatialTumorGrowth

本项目使用 TOML 配置文件运行一个独立的二维或三维空间肿瘤模拟。

以下完整操作流程以使用 zsh 或 bash 的 macOS 为主。Windows 仅提供
Julia 的安装方法。

English documentation: [README.md](README.md)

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

## 1. 安装

### macOS

安装 Juliaup：

```bash
curl -fsSL https://install.julialang.org | sh
```

关闭并重新打开“终端”，然后安装 Julia 1.12.6：

```bash
juliaup add 1.12.6
juliaup default 1.12.6
julia +1.12.6 --version
```

克隆仓库并进入项目根目录：

```bash
git clone https://github.com/Bio421/SpatialMutantSimulation.git
cd SpatialMutantSimulation
```

安装并预编译依赖，然后为当前终端会话启用无界面绘图：

```bash
julia +1.12.6 --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
export GKSwstype=100
```

### 仅安装 Windows 版本

使用 `winget` 从 Microsoft Store 安装 Juliaup，然后安装 Julia 1.12.6：

```powershell
winget install --name Julia --id 9NJNWW8PVKMN -e -s msstore
juliaup add 1.12.6
juliaup default 1.12.6
```

README 后续命令均使用 macOS shell 语法。

## 2. 运行一个肿瘤

项目提供两个预设配置：

- `config/presets/2d.toml`：二维，`N=100000`，随机采样 100 个。
- `config/presets/3d.toml`：三维，`N=300000`，随机采样 300 个。

只检查配置而不启动模拟：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/2d.toml --tumour-id 1 --validate-only
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1 --validate-only
```

删除 `--validate-only` 即运行一个肿瘤：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1
```

也可以临时指定输出根目录：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/presets/3d.toml --tumour-id 1 \
  --output-root results/my_run
```

每个独立肿瘤应使用不同的正整数 `--tumour-id`。只有确定要替换该肿瘤的已有输出时才
添加 `--overwrite`。

## 3. 查找输出文件

结果保存在配置中的 `[output].root` 下；如果命令中使用了 `--output-root`，则保存在
该参数指定的目录下。单个肿瘤采用以下目录结构：

```text
<输出根目录>/
└── dimension_3d/
    └── p_5/
        └── fmut_0.35/
            └── tumour_0001/
```

肿瘤目录可能包含：

| 文件 | 内容 |
|---|---|
| `run_metadata.toml` | 运行状态、参数、随机种子和生成的图片名称 |
| `tumour_summary.csv` | 单行肿瘤汇总 |
| `tumour_state.jld2` | `save_state=true` 时保存的晶格和谱系状态 |
| `random_samples.csv.gz` | 随机采样位置和样本统计 |
| `grid_samples.csv.gz` | 网格采样位置和样本统计 |
| `margin_samples.csv.gz` | 边缘采样位置和样本统计 |
| `random_pairs.csv.gz` | 随机样本对的距离和 JI |
| `grid_pairs.csv.gz` | 网格样本对的距离和 JI |
| `margin_pairs.csv.gz` | 边缘样本对的距离和 JI |
| `sampling_summary.csv` | `save_summary=true` 时生成的距离 bin 汇总 |
| `tumour.pdf`、`tumour.png` | `make_plots=true` 时生成的肿瘤图 |

只有启用的采样方法才会生成对应的 samples 和 pairs 文件。灭绝、频率不合格或运行失败
的肿瘤只保留元数据与肿瘤汇总，不生成采样文件或图片。批处理输出根目录还包含
`batch_status.csv`，每个子任务的日志保存在 `logs/` 中。

## 4. 设置参数

不要直接修改项目提供的预设。先复制最接近的配置，再修改副本：

```bash
cp config/presets/3d.toml config/my_3d.toml
vim config/my_3d.toml
```

在 Vim 中按 `i` 进入编辑模式；修改完成后按 `Esc`，输入 `:wq` 并按
Enter 保存退出。输入 `:q!` 可不保存退出。

常用 TOML 参数如下：

| 区段 | 参数 | 含义 |
|---|---|---|
| `simulation` | `dimension` | 维度，设为 `2` 或 `3` |
| `simulation` | `end_population` | 最终存活细胞数 `N` |
| `simulation` | `push_radius` | 欧氏推动或搜索距离 `p` |
| `simulation` | `mutant_start_population` | 引入 MT 时的细胞数 `n1` |
| `simulation` | `mt_fitness` | MT 出生率的加性优势 |
| `simulation` | `target_fmut` | 目标终点 MT 比例，范围 `0.0` 至 `1.0` |
| `simulation` | `fmut_tolerance` | `target_fmut` 两侧允许的半宽度 |
| `simulation` | `master_seed` | 用于可重复独立模拟的主随机种子 |
| `sampling` | `methods` | `random`、`grid`、`margin` 的任意不重复子集 |
| `sampling` | `sample_shape` | 样本尺寸；二维写两个数，三维写三个数 |
| `sampling` | `random_sample_count` | 随机采样数量 `Q` |
| `sampling` | `grid_line_counts` | grid 和 margin 使用的空间层级 |
| `sampling` | `minimum_occupancy` | 接受样本所需的最低细胞占据率 |
| `sampling` | `max_attempts` | 寻找采样位置的最大尝试次数 |
| `sampling` | `mutation_filter` | `"none"` 保留全部突变；`[0,1]` 内数值表示样本内频率阈值 |
| `sampling` | `distance_bin_width` | 原始欧氏距离的 bin 宽度 |
| `output` | `root` | 输出根目录 |
| `output` | `make_plots` | 是否绘图，设为 `true` 或 `false` |
| `output` | `overwrite` | 是否允许替换同一肿瘤目录 |
| `plotting` | `formats` | `"pdf"`、`"png"`、`"svg"` 的任意不重复子集 |
| `plotting` | `dpi` | 位图输出分辨率 |

例如，复制 `3d.toml` 后，把 `p=5`、目标 `f_mut=0.35`、`N=300000`、
`n1=100`、随机采样数设为 300，只需修改副本中已有的对应行：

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

复制所得配置中的其他必填参数应继续保留。修改后先检查，再运行：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/my_3d.toml --tumour-id 1 --validate-only
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config config/my_3d.toml --tumour-id 1
```

所有参数、合法范围和默认值见 [docs/PARAMETERS.md](docs/PARAMETERS.md)。

## 5. 并行运行多个独立肿瘤

新建批处理 TOML。每个 `[[jobs]]` 条目表示一个独立肿瘤：

```toml
max_parallel = 4

[[jobs]]
config_path = "../my_3d.toml"
tumour_id = 1

[[jobs]]
config_path = "../my_3d.toml"
tumour_id = 2
```

先检查批处理，再正式运行：

```bash
julia +1.12.6 --project=. bin/run_batch.jl \
  --batch-config config/batches/my_batch.toml --validate-only
julia +1.12.6 --project=. bin/run_batch.jl \
  --batch-config config/batches/my_batch.toml \
  --output-root results/batch --max-parallel 4
```

## 6. 测试代码

运行全部测试：

```bash
julia +1.12.6 --project=. -e 'using Pkg; Pkg.test()'
```

运行小规模二维和三维端到端测试：

```bash
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config test/fixtures/config/2d_small.toml --tumour-id 1 \
  --output-root tmp/smoke_2d --overwrite
julia +1.12.6 --project=. bin/run_simulation.jl \
  --config test/fixtures/config/3d_small.toml --tumour-id 1 \
  --output-root tmp/smoke_3d --overwrite
```
