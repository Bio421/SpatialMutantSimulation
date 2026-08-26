# SpatialTumorGrowth：二维与三维空间肿瘤模拟代码整合设计

**状态：** 已完成分节确认，待最终文档审阅

**作者：** Zixuan Yang

**日期：** 2026-08-26

## 1. 设计摘要

本设计将二维和三维空间肿瘤生长模拟整理为一个标准 Julia 包
`SpatialTumorGrowth`。项目位于 `E:\spatial_simulation\sim3d_github`，不会修改或
删除工作区中已经验证过的原始模拟代码、历史结果和论文分析文件。

整合后的包共用细胞谱系、突变继承、出生死亡过程、Jaccard index（JI）、配置、
随机种子、输出和批处理逻辑；二维与三维的邻域、欧式推动、坐标和采样几何分别由
独立模块实现。二维和三维均默认执行 random、grid、margin 三种采样方法，每个独立
肿瘤中每种方法只执行一次。独立重复由独立肿瘤数量控制。

默认不进行突变频率过滤，但过滤阈值是可选配置。所有距离均使用原始格点坐标下的
欧式距离，不进行肿瘤直径、半径或覆盖率归一化。原始 `JI = 0` 保留为零，不设置
人工下限。

## 2. 目标

项目需要满足以下目标：

1. 在一个代码库中提供二维和三维空间肿瘤模拟。
2. 让二维与三维共享相同的非几何科学定义，降低比较时的方法偏差。
3. 保留现有二维和三维算法的可复现入口，不静默改变旧参数含义。
4. 使用显式、带类型且可验证的配置替代硬编码路径、导入时副作用和全局科学参数。
5. 同时支持 random、grid、margin 三种采样方法。
6. 默认比较全部突变信息，同时允许显式设置突变频率过滤阈值。
7. 记录完整配置、随机种子、软件版本、失败状态和输出模式。
8. 为每个公开函数、公开类型和关键内部函数补充参数完整的英文 docstring。
9. 提供小规模、快速、确定性的单元测试、回归测试和端到端测试。
10. 提供中英文 README、MIT License 和 Zixuan Yang 的引用信息。

## 3. 非目标

本轮整理不包括：

- 修改出生、死亡、突变继承或欧式推动的科学定义；
- 对距离进行归一化；
- 修改现有距离 bin 宽度；
- 将已有大规模模拟结果、日志或临时文件加入代码库；
- 将 Python 统计分析和论文制图脚本并入模拟核心；
- 自动初始化 Git、创建 commit、设置 remote 或推送 GitHub；
- 在自动测试中运行 `N = 100_000` 或 `N = 300_000` 的生产模拟。

## 4. 源代码基线

### 4.1 二维基线

二维基线为新加入项目目录的：

- `sampling.jl`。

其已实现二维格点增长、欧式推动、谱系突变、规则网格、边缘采样、随机约束采样、
样本距离及 JI 计算。当前脚本包含全局配置、脚本式入口、硬编码输出和若干旧拼写，
这些工程问题将在新包接口中整理，但原文件保留为基线，不直接覆盖。

### 4.2 三维基线

三维基线来自现有工作区中的：

- `sampling3d.jl`；
- `sampling3d_core.jl`；
- `sampling3d_io.jl`；
- `run3d_batch.jl`；
- `run3d_autopilot.ps1`；
- `sim3d_conditions.toml`；
- 已有三维测试和 WT 蓝色、MT 红色的三维绘图实现。

上述原始文件及现有结果目录不由本次整理修改。

## 5. 总体架构

采用“统一核心 + 维度专属几何模块”的结构。

### 5.1 共用部分

二维和三维共用：

- 细胞状态与父子谱系；
- 突变编号继承和 Poisson 突变负担；
- WT/MT 出生率、死亡率和事件选择；
- MT 引入与目标 `f_mut` 接受条件；
- 配置读取和校验；
- 随机种子派生和元数据；
- 全突变或可选过滤后的突变集合；
- JI 与空并集状态计算；
- 输出、批处理、状态记录和命令行接口。

### 5.2 维度专属部分

`Geometry2D` 和 `Geometry3D` 分别负责：

- 坐标和边界；
- 邻域定义；
- 欧式距离壳层；
- 最近空位搜索；
- 推动路径构造和细胞移动；
- 格点扩张；
- 二维或三维采样块定位；
- 二维或三维形态绘制所需的空间提取。

维度差异不得通过散落在公共代码中的大量 `if dimension == ...` 实现。公共算法通过
几何接口调用维度专属方法。

## 6. 目标目录结构

```text
sim3d_github/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── CITATION.cff
├── LICENSE
├── Manifest.toml
├── Project.toml
├── README.md
├── README.zh-CN.md
├── bin/
│   ├── run_batch.jl
│   └── run_simulation.jl
├── config/
│   ├── batches/
│   │   └── example.toml
│   └── presets/
│       ├── 2d.toml
│       ├── 3d.toml
│       ├── legacy_2d.toml
│       └── legacy_3d.toml
├── docs/
│   ├── OUTPUT_FORMAT.md
│   ├── PARAMETERS.md
│   └── design/
│       └── spatial-tumour-growth-design.md
├── examples/
│   ├── run_2d.jl
│   ├── run_3d.jl
│   ├── plot_tumour_2d.jl
│   └── plot_tumour_3d.jl
├── scripts/
│   └── run_autopilot.ps1
├── src/
│   ├── SpatialTumorGrowth.jl
│   ├── Types.jl
│   ├── Config.jl
│   ├── Simulation.jl
│   ├── Run.jl
│   ├── Output.jl
│   ├── Presets.jl
│   ├── Core/
│   │   ├── Events.jl
│   │   ├── Lineage.jl
│   │   ├── Mutations.jl
│   │   ├── Similarity.jl
│   │   └── Seeds.jl
│   ├── Geometry/
│   │   ├── Geometry2D.jl
│   │   └── Geometry3D.jl
│   ├── Sampling/
│   │   ├── Sampling.jl
│   │   ├── RandomSampling.jl
│   │   ├── GridSampling.jl
│   │   └── MarginSampling.jl
│   └── Plotting/
│       ├── Plotting2D.jl
│       └── Plotting3D.jl
└── test/
    ├── fixtures/
    │   ├── legacy_2d/
    │   └── legacy_3d/
    ├── runtests.jl
    ├── test_config.jl
    ├── test_core.jl
    ├── test_geometry_2d.jl
    ├── test_geometry_3d.jl
    ├── test_sampling.jl
    ├── test_output.jl
    ├── test_run.jl
    ├── test_cli.jl
    ├── test_plotting.jl
    └── test_legacy_equivalence.jl
```

## 7. 数据结构与公共接口

### 7.1 主要数据结构

- `CellLineage`：父谱系、分裂标识和代数，不重复保存空间坐标。
- `TumourState{D}`：`D` 维格点中的 cell ID、谱系表、MT 集合和运行统计；活细胞
  坐标以格点位置为唯一来源，与原始实现一致。
- `SimulationConfig{D}`：生长、突变、推动、目标频率和停止条件。
- `SamplingConfig{D}`：采样方法、采样块、数量、占据率、距离层级和过滤选项。
- `OutputConfig`：输出目录、文件类型、覆盖和状态保存策略。
- `RunConfig{D}`：一个肿瘤的模拟、采样、输出、绘图和随机种子配置。
- `BatchConfig`：外层批处理所需的任务列表与最大并发数，不包含肿瘤生长算法。
- `SimulationResult{D}`：一个独立肿瘤的状态和接受结果。
- `SamplingResult{D}`：一种采样方法的一次结构化结果。
- `RunResult{D}`：一个肿瘤及其全部采样方法的结果。

### 7.2 公共接口

```julia
load_config(path::AbstractString)
validate(config)

run_simulation(config::SimulationConfig{D}; rng) where {D}
sample_tumour(state::TumourState{D}, method, config::SamplingConfig{D}; rng) where {D}
run_tumour(config::RunConfig{D}; tumour_id::Integer) where {D}

save_results(result::RunResult, output::OutputConfig)
plot_tumour(state::TumourState{D}, config) where {D}
```

`run_simulation` 和 `sample_tumour` 不写文件。`save_results` 是明确的持久化边界。
`run_tumour` 组合一个肿瘤的生长及三种采样；每次调用只产生一个 `RunResult`。多肿瘤
任务由独立批处理入口反复调用该函数，不进入单个肿瘤的科学计算流程。

## 8. 配置设计

TOML 配置分为四个区段：

```toml
[simulation]
[sampling]
[output]
[plotting]
```

### 8.1 模拟配置

至少包含：

- `dimension = 2` 或 `3`；
- `end_population`；
- `birth_rate`；
- `death_rate`；
- `push_radius`，即 `p`；
- `mutant_start_population`，即 `n1`；
- `mutation_rate`；
- `mt_fitness`；
- `target_fmut`；
- `fmut_tolerance`；
- `master_seed`；
- 停止条件与最大尝试次数。

`p` 和 `f_mut` 不在核心代码中固定，由配置文件指定。原二维和原三维参数分别保存在
预设文件中，以支持复现和对照。

### 8.2 采样配置

默认配置为：

```toml
methods = ["random", "grid", "margin"]
mutation_filter = "none"
minimum_occupancy = 0.90
grid_line_counts = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
```

二维预设：

- `end_population = 100_000`；
- `sample_shape = [10, 10]`；
- `random_sample_count = 100`。

三维预设：

- `end_population = 300_000`；
- `sample_shape = [5, 5, 4]`；
- `random_sample_count = 300`。

每个独立肿瘤中，random、grid、margin 各执行一次。不存在“同一肿瘤重复采样10次”
这一默认行为。每次单肿瘤运行只有这一组三种采样结果；需要更多独立肿瘤时，由外层
批处理以不同 `tumour_id` 和种子分别启动多个单肿瘤进程。

`mutation_filter = "none"` 表示保留所有突变。数值（例如 `0.02`）表示在计算 JI
之前按指定频率阈值过滤。过滤状态和阈值必须写入每条结果的元数据。

## 9. 随机种子与可复现性

随机性采用分层种子：

```text
master seed
└── tumour seed
    ├── growth seed
    ├── random-sampling seed
    ├── grid-sampling seed
    └── margin-sampling seed
```

三种采样方法使用独立 RNG，避免一种方法消耗随机数后改变另一种方法的结果。grid 在
确定性条件下也记录种子，以保持统一元数据格式。所有种子在并行工作开始前按稳定算法
派生，因此线程调度不得改变结果顺序或数值。

精确复现要求记录 Julia 版本、依赖版本、完整配置和种子。重构时先从二维和三维基线
生成小规模固定 fixture。对旧脚本中依赖单一 RNG 消耗顺序的路径，legacy 预设或兼容
适配层必须保留旧调用顺序；新默认配置使用相互隔离的 RNG 流。不能把因 RNG 重构导致
的结果差异误判为生物学差异。

## 10. 模拟数据流

1. 读取 TOML 并在创建输出目录前完成校验。
2. 根据 `dimension` 构造对应几何实现和带类型配置。
3. 从一个 WT 细胞初始化格点。
4. 根据种群级事件率选择出生或死亡事件。
5. 选择对应基因型的细胞。
6. 出生时在半径 `p` 内按原算法寻找最近空位并执行欧式推动。
7. 在配置的 `n1` 条件下引入 MT，并保持原谱系继承规则。
8. 必要时按维度专属逻辑扩张格点。
9. 达到终止条件后计算实际 `f_mut` 并接受或拒绝肿瘤。
10. 为所有谱系分裂标识分配 Poisson 突变负担。
11. 对接受的肿瘤依次调度 random、grid、margin，每种方法一次。
12. 计算样本组成、原始欧式距离和 JI。
13. 写入结构化数据、配置快照、状态和可选肿瘤状态文件。

## 11. 统一采样接口

三种方法统一接收：

- `TumourState{D}`；
- 二维或三维几何对象；
- 采样块形状；
- 样本数量或距离层级；
- 最低占据率；
- 突变过滤配置；
- 显式 RNG。

统一返回 `SamplingResult{D}`，至少包含：

- 维度和采样方法；
- 肿瘤、样本和样本对标识；
- 样本坐标；
- 原始欧式距离；
- 两样本的突变集合、交集/并集大小及对应 Poisson 突变负担；
- 原始 JI；
- 空并集标记；
- 样本有效细胞数和占据率；
- 实际肿瘤 `f_mut` 与样本 MT 比例；
- 过滤状态和阈值；
- 采样状态和失败原因；
- 采样种子。

### 11.1 Random sampling

二维默认随机采样100个 `10×10` 块，三维默认随机采样300个 `5×5×4` 块。每个
独立肿瘤执行一次。是否允许重叠、最大放置尝试数和边界策略由配置明确表达，不使用
隐藏默认值。

### 11.2 Grid sampling

二维和三维都使用 `lines_num = 2:16` 表示不同空间距离下的规则采样。bin 宽度沿用
现有分析定义，不在代码整理中修改。固定肿瘤和配置下，确定性 grid 结果只生成一次。

### 11.3 Margin sampling

二维和三维都按与 grid 对应的距离层级进行边缘采样，并在每一层使用与 grid 对应的
目标样本数量，以便同一维度内直接比较。每个独立肿瘤执行一次。

### 11.4 无效样本

占据率不足、无法放置或缺少有效样本对时，不静默删除整个条件。结果保留状态、实际
样本数量、尝试次数和失败原因。下游分析可显式决定是否纳入统计。

## 12. 距离与 Jaccard index

所有距离只使用格点坐标的原始欧式距离：

```math
d(x,y)=\sqrt{\sum_i(x_i-y_i)^2}.
```

不得生成或使用按肿瘤直径、半径、体积、面积或采样覆盖率归一化的距离。二维与三维
图直接比较实际格点距离。现有 bin 区间大小保持不变。

默认 JI 使用全部检测到的谱系突变，并保持现有代码按每个谱系突变编号的 Poisson
突变负担 `w_m` 加权的定义：

```math
JI_w(A,B)=\frac{\sum_{m\in A\cap B}w_m}{\sum_{m\in A\cup B}w_m}.
```

若所有 `w_m = 1`，该定义退化为普通集合 JI。若配置了突变过滤，则先按阈值构造
过滤后的集合，再使用同一加权定义计算 JI。原始 `JI = 0` 必须保存为零，绘图代码
不得为了对数坐标或视觉效果覆盖原始数据。空并集与普通零交集分别记录。

## 13. 输出契约

建议输出结构：

```text
results/
└── dimension_<2d-or-3d>/
    └── p_<p>/
        └── fmut_<target>/
            └── tumour_<four-digit-id>/
                ├── run_metadata.toml
                ├── tumour_summary.csv
                ├── random_samples.csv.gz
                ├── random_pairs.csv.gz
                ├── grid_samples.csv.gz
                ├── grid_pairs.csv.gz
                ├── margin_samples.csv.gz
                ├── margin_pairs.csv.gz
                ├── tumour_state.jld2       # optional
                └── figures/                # optional
```

每次运行保存完整配置快照、软件版本、种子、实际 `f_mut`、突变过滤策略、采样状态、
有效样本数、失败原因和完成状态。CSV 用于后续分析；JLD2 仅在配置启用时保存可复用
肿瘤状态。默认不保存全部中间生长步骤。

数据先写入目标目录中的临时文件，完成校验后再原子发布。默认不覆盖已经完整的结果。
批处理失败不得破坏已完成肿瘤的输出。

## 14. 状态与错误处理

运行状态至少包括：

- `complete`；
- `extinct`；
- `rejected_fraction`；
- `sampling_incomplete`；
- `invalid_config`；
- `simulation_failed`；
- `publish_failed`。

无效配置在模拟开始前抛出带字段名的 `ArgumentError`。维度与采样块不匹配时抛出
`DimensionMismatch`。可恢复的生物学结果使用显式状态返回，不当作程序异常。单个独立
肿瘤失败时记录配置、种子和原因，批处理可继续处理其他肿瘤。

## 15. 绘图边界

模拟包只提供肿瘤形态和采样位置的基础绘图，不包含论文统计分析管线。

二维绘图显示 WT/MT 空间结构和采样块位置。常规三维绘图默认使用实体外露体素面：
两个已占据细胞之间的共享面属于内部面，不参与绘制；与真实空格点相邻的面继续保留。
这一规则只去除散点标记之间的人工白色间隙，不得填充真实空位。三维绘图使用固定的
蓝色 WT 和红色 MT，可在不改变色相类别的前提下使用亮度表现表面朝向，采样中心使用
黑色菱形。三维图提供一致尺度的多个视角与可选正交切片，使用论文适用字体、面板字母、
共享图例、矢量 PDF 和高分辨率 PNG。旧表面散点模式只能通过显式 API 参数调用；历史
严格复现函数保持独立，不随常规默认模式改变。绘图函数不得消耗模拟或采样 RNG。

## 16. 函数和类型文档规范

代码和 docstring 使用英文。每个公开函数、公开类型和关键内部函数必须说明：

- 完整调用签名；
- 每个位置参数和关键字参数的类型、含义、单位、合法范围和默认值；
- 返回类型及字段；
- 是否修改输入；
- 随机数来源；
- 可能抛出的异常；
- 二维与三维行为差异；
- 最小示例或相关函数引用。

示例：

```julia
"""
    sample_tumour(state, method, config; rng)

Sample one completed tumour using a configured spatial sampling method.

# Arguments
- `state::TumourState{D}`: Completed two- or three-dimensional tumour state.
- `method`: Random, grid, or margin sampling strategy.
- `config::SamplingConfig{D}`: Sample geometry and quality requirements.

# Keywords
- `rng::AbstractRNG`: Explicit random-number generator for this method.

# Returns
- `SamplingResult{D}`: Samples, pairwise distances, Jaccard values, and status.

# Throws
- `ArgumentError`: If the method or configuration is invalid.
- `DimensionMismatch`: If `sample_shape` does not match `D`.
"""
```

旧拼写如 `divition_ids` 和 `marigin` 在新 API 中更正。若已有外部调用依赖旧名称，则
提供带弃用提示的兼容别名，而不是静默删除。

## 17. 命令行与批处理

单个实验入口：

```powershell
julia +1.12.6 --project=. bin/run_simulation.jl `
    --config config/presets/2d.toml
```

也可用三维预设：

```powershell
julia +1.12.6 --project=. bin/run_simulation.jl `
    --config config/presets/3d.toml
```

命令行使用具名参数，不依赖未说明的位置参数。PowerShell 批处理脚本从
`$PSScriptRoot` 解析相对路径，通过 Juliaup 调用固定 Julia 版本，并允许配置最大并发
任务数。单肿瘤入口本身不循环生成更多肿瘤。批处理仅按任务列表并行启动独立的
`run_simulation.jl` 进程；每个进程只写一个 `tumour_id` 的结果。

## 18. 测试策略

### 18.1 配置测试

- 二维与三维合法配置；
- 维度和 `sample_shape` 不匹配；
- `p`、`N`、占据率、过滤阈值和 `f_mut` 边界；
- 三种默认采样方法；
- 默认不过滤和数值过滤；
- TOML 往返和配置快照。

### 18.2 共用核心测试

- 出生死亡事件率；
- WT/MT 选择；
- MT 引入时点；
- 谱系遍历和全部突变保留；
- Poisson 突变负担；
- JI、零交集和空并集；
- 稳定种子派生。

### 18.3 几何测试

- 二维与三维欧式壳层；
- 最近空位与相同距离候选选择；
- 推动路径和移动不变量；
- 格点扩张；
- 二维、三维采样块边界和占据率。

### 18.4 采样测试

- random、grid、margin 在两种维度下均可运行；
- 二维默认 `10×10`，三维默认 `5×5×4`；
- random 默认数量分别为100和300；
- `lines_num = 2:16`；
- 每种方法每个肿瘤只执行一次；
- 原始欧式距离且无归一化字段；
- 默认全部突变、可选过滤和原始 `JI = 0`；
- 无效样本状态完整。

### 18.5 回归与端到端测试

- 二维和三维小规模固定种子 fixture；
- 重构前后的种群、MT 标识、谱系、坐标和关键采样结果；
- extinction、rejected fraction 和 sampling incomplete；
- 小规模完整运行及输出 schema；
- 并行与串行运行的种子和结果顺序一致；
- 命令行 dry run 和失败恢复。

自动测试使用小规模肿瘤，不启动生产规模模拟。CI 目标为 Windows 和 Ubuntu，Julia
版本与 `Manifest.toml` 锁定版本一致。

## 19. README、许可证和引用

`README.md` 为英文入口，链接到 `README.zh-CN.md`。两者说明：

- 模型和二维/三维关系；
- Juliaup 与依赖安装；
- 配置字段；
- 单个模拟与批处理；
- 三种采样方法；
- 输出格式；
- 复现旧二维和三维结果；
- 测试、绘图、限制和引用。

项目使用 MIT License，作者为 Zixuan Yang。`CITATION.cff` 不虚构未提供的邮箱、
ORCID、DOI、GitHub URL 或版本号。

## 20. 实施顺序

1. 在不改动原始基线的前提下生成二维、三维小规模回归 fixture。
2. 建立标准 Julia 项目骨架和维度中立入口。
3. 先以测试定义配置、数据类型和稳定种子行为。
4. 移植共用核心并验证二维、三维基线。
5. 移植 `Geometry2D` 和 `Geometry3D`。
6. 移植统一模拟流程并检查 RNG 消耗顺序。
7. 以统一接口实现 random、grid、margin。
8. 实现结构化输出、原子发布和失败恢复。
9. 移植二维、三维基础绘图。
10. 增加 CLI、Juliaup 批处理和并发控制。
11. 完成英文 docstring、中英文 README、参数/输出文档、许可证和引用文件。
12. 运行格式化、单元测试、回归测试、端到端测试和命令行验证。

## 21. 验收标准

只有满足以下条件才认为代码整理完成：

1. 项目在 `sim3d_github` 内自包含，不依赖该目录外的源文件。
2. 二维和三维均可从 TOML 配置启动。
3. 两种维度默认均运行 random、grid、margin，各一次。
4. 二维默认 `N=100k`、随机100块，三维默认 `N=300k`、随机300块。
5. 默认不进行突变过滤，数值阈值配置通过测试。
6. 所有距离均为未归一化欧式距离，bin 宽度不变。
7. 原始 `JI = 0` 和空并集状态均被正确保存。
8. 固定种子回归 fixture 通过，旧结果复现路径明确。
9. `Pkg.instantiate()` 和 `Pkg.test()` 在指定 Julia 版本下通过。
10. 小规模二维、三维端到端运行产生完整且 schema 有效的输出。
11. 每个命名函数和公开类型具备参数完整的英文 docstring。
12. README 中英文说明能从干净目录完成安装和快速测试。
13. WT/MT 绘图保持蓝色/红色约定，输出无裁切。
14. 项目中不存在用户专用绝对路径、生产结果、日志或临时产物。
15. 未初始化 Git，未提交、未设置 remote、未推送 GitHub。
