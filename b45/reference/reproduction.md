# B45.17 · 复算流程与云端记录

[结论](README.md) · [预案](plan.md) · [开发评分](results.md) · [单文件运行](inference.md) · [重采样版本差异](bootstrap.md) · [逐帧推断](online.md)

## 时间顺序

| 公开版本 | 锁定内容 |
|---|---|
| [ae7c66c](https://github.com/zhegu-sky/OccLoop/commit/ae7c66cc7109b7ef7c604cfabad722c5a5950def) | 开发条件与门槛 |
| [2ffcc94](https://github.com/zhegu-sky/OccLoop/commit/2ffcc94ef85d17ee8b677d77355ecf47c90f8495) | 旧开发组的证据、模型和未通过的反向适应路线 |
| [5c8e458](https://github.com/zhegu-sky/OccLoop/commit/5c8e458ada9882bc154e3f67b95253a535fe6177) | 新工件、光学变化、控制器、检验顺序和阈值 |
| [07d366e](https://github.com/zhegu-sky/OccLoop/commit/07d366e747ff9d430f411f903c859e436da18e04) | 96 个图像分片、64 份条件预测及 [164 份文件的 SHA-256](bound.json)。此版本尚无本轮身份标签 |
| [724667a](https://github.com/zhegu-sky/OccLoop/commit/724667a9a231c9ace10be68bc77a3d4cf93d823a) | 64 份标签、首评分表、暂停清单与 Linux 和 Windows 指纹 |
| [bc2922a](https://github.com/zhegu-sky/OccLoop/commit/bc2922aaaa6d7002a8af1264fbbec2743cadff7d) | 分组重算、逐包程序、图像复核、事后压力分析 |
| [6a2b82f](https://github.com/zhegu-sky/OccLoop/commit/6a2b82f80b757e8f55b998b80463f5e807390e40) | 固定时刻交换、抽样指纹和精确整数分布 |
| [05f290b](https://github.com/zhegu-sky/OccLoop/commit/05f290bfc17a046c2b9ab43afbb6c02e9ced4d09) · [d6ef520](https://github.com/zhegu-sky/OccLoop/commit/d6ef5201c6d43a77da6a48a1a0c637bdba61bc06) | 逐帧工程测试计划与实现，在云端计时前发布 |
| [a591981](https://github.com/zhegu-sky/OccLoop/commit/a59198121ade5bc452277aca9c505c2b18fae977) · [6a93863](https://github.com/zhegu-sky/OccLoop/commit/6a93863d6eedb340cd6852e72038ffd655edfefc) | 原始计时、误报压力和成对错误界 |
| [c46b01b](https://github.com/zhegu-sky/OccLoop/commit/c46b01b68c3f71941cd1154aa64cb5eed1549728) | 补充覆盖计划、逐帧复核与读入测试 |
| [da8cb34](https://github.com/zhegu-sky/OccLoop/commit/da8cb34b7620cb8c9ab1d7fa77c6ca7e3fab2874) | 主要结果、逐像素及批量程序核对、下载和复算方式 |

## 无需重新采集即可核对结果

从仓库根目录运行，保留断言。为保留用于核验的原始字节，首次克隆可用 `git -c core.autocrlf=false clone https://github.com/zhegu-sky/OccLoop.git`。已有工作区无需更改全局 Git 配置。统计表的 Windows 原始环境为 Python 3.12.14、NumPy 2.5.5、OpenCV 4.11.0、MuJoCo 4.2.0 和 Pillow 13.0.0。云端为标准 Ubuntu 24.04 x86_64 CPU、Python 3.12.3。所有已报告测量都限制 OpenMP、OpenBLAS 和 MKL 各一条线程。完整图像复算可以按运动分开运行，每个进程只读公开数据。没有调用实物相机或 GPU。

<details>
<summary>只取本轮程序和复核所需数据，约 195 MiB 的工作文件</summary>

以下命令在一个新的空目录中运行，检出已完成计时及误报分析、已登记逐帧补充验证的版本。该版本含所有复算输入和程序，后续云端完成记录另见本页。路径集合与云端完整核查所需范围相同。版本库元数据、传输压缩和 Python 环境不计入上述大小。

```sh
git init -q
git remote add origin https://github.com/zhegu-sky/OccLoop.git
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git config core.autocrlf false
git -c protocol.version=2 fetch --no-tags --depth=1 --filter=blob:none origin c46b01b68c3f71941cd1154aa64cb5eed1549728
git sparse-checkout set --no-cone --stdin <<'PATHS'
/*.py
/b45/reference/
/b45/design.npz
/b45/*/design.npz
/b45/*/trial/design.npz
/b45/turns/guard/design.npz
/b45/arrow/model.json
/b45/arrow/ties.json
/b45/centering/calibration.json
/b45/centering/dev/edge_0[0-7].npz
/b45/gain/fit/J_labels.npz
/b45/gain/fit/R_labels.npz
/b45/gain/fit/T_labels.npz
/b45/gain/fit/bound.json
/b45/gain/model.json
/b45/onset/calibration.json
/b45/onset/dev/prefix_0[0-7].npz
/b45/onset/development.npz
/b45/registration/calibration.json
/b45/registration/development.npz
/b45/value/model.json
PATHS
git checkout --detach c46b01b68c3f71941cd1154aa64cb5eed1549728
```

</details>

按以上范围从 GitHub 重新取回公开版本，在本机逐项核对 1,014 个工作文件、204,758,273 字节。精简副本通过 59 项 B45.17 测试，以及输入与结果摘要、两套推断导出、计时表、误报压力、离线页面和单条示例检查。本机完整项目另通过 421 项 B45 系列测试。两组测试有重叠。

在隔离的 Linux Python 3.12 环境中，仿照云端使用以下依赖。Linux 首评的 NumPy 版本为 2.2.6，**核对发布的 Windows 统计表请固定为 2.5.5**。无需以更宽容差替代版本记录。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install --only-binary=:all: numpy==2.5.5 opencv-python-headless==4.11.0.86 Pillow==11.3.0 mujoco==3.3.7
python -I b4517_cloud.py inputs
python -I b4517_cloud.py summary
python -m unittest test_b4517 test_b4517_trial test_b4517_portability test_b4517_release test_b4517_diagnostic test_b4517_stream test_b4517_status test_b4517_livecheck
python b4517_check.py
python b4517_calcheck.py
python b4517_tables.py
python b4517_operating.py
python b4517_attribution.py
python b4517_stress.py
python b4517_status.py
python b4517_versions.py
python b4517_exact.py
python b4517_floats.py windows
python b4517_export.py
python b4517_stream.py
python b4517_bench.py verify
python b4517_view.py
```

- [输入和结果指纹](../../b4517_cloud.py)分别校验文件字节、去除压缩包结构后的数组、去掉标签文件校验值的完整表、离散表和判定。首次运行与回放使用不同入口。不要在有正式标签的目录再执行首评或带 `--write` 的写入操作。
- [推导检查](../../b4517_check.py)对照原始最小二乘残差，[开发核对](../../b4517_calcheck.py)复算五折加全量的 462 次拟合、232,320 次折外判定和 363 行开发结果。可另用 `python b4517_audit.py` 复核开发图像。
- [表格复核](../../b4517_tables.py)调用[第二份统计实现](../../b4517_review.py)。从存档读数重建 111 种规则对两种上报的 81,838,080 个条件答案，分别核对所有组与放行组、192 个物理单元、272 项配对比较及汇总结论。条件答案包含重复的控制器和时刻表，独立放行组仍为 864 个。复核程序初稿将 U 比较指到了相邻的解码器组，结论一致性断言触发。对照登记顺序修正了复核代码，添加专门测试。原评分不变。
- [选中时刻核对](../../b4517_operating.py)汇总实际使用时间表时保留的候选身份和错误组数。[固定时刻核对](../../b4517_attribution.py)保持补拍不变，逐条比较状态查询、可行路径、候选集与回答。见 [matched.csv](matched.csv) 和 [swaps.csv](swaps.csv)。
- [历史反向压力](sensitivity.md)、[成组误报压力](status.md)、[整数分位数](bootstrap.md)和[逐帧工程测试](online.md)都在首次身份评分之后进行，没有用于重选模型或调参。原抽样序列通过 [resampling.csv](resampling.csv) 校验。旧版 NumPy 可单独运行 `python b4517_versions.py` 和 `python b4517_exact.py` 核对旧指纹及版本无关的量。

## 云端作业

只使用公开仓库已有的 GitHub Actions 标准托管 CPU。九次作业中五次成功，四次整体失败。下表保留每次原因、通过的分步检查和补充核验。工作流各自限定一次性测试分支的首次创建，读取指定公开提交，不配置定时触发、写权限、密钥或付费实例。以下链接对应原始作业，关键数值另按文件留档，避免依赖临时运行日志。

| 记录 | 结果 |
|---|---|
| [冻结输入](https://github.com/zhegu-sky/OccLoop/actions/runs/52920281115) | 通过。文件、选择与开发判据相符 |
| [严格再生](https://github.com/zhegu-sky/OccLoop/actions/runs/52920599605) | 失败。生成光学偏移时有 111 个浮点量末位不同，未进行评分 |
| [Linux 身份首评](https://github.com/zhegu-sky/OccLoop/actions/runs/52920785462) | 通过。使用存档设计，26 项测试和全部 64 个条件评分完成 |
| [统计与图像回放](https://github.com/zhegu-sky/OccLoop/actions/runs/52923801639) | 整体失败。2.2.6 汇总校验在第 56 项的重抽样区间下端中止。图像与路径、独立程序两步分别成功 |
| [同机切换数值库](https://github.com/zhegu-sky/OccLoop/actions/runs/52924312312) | 整体失败。2.2.6 重现 Linux 表时相对 Windows 有 10 个区间端点偏差，严格检查拦截。2.5.5 核对通过 |
| [精确分布和版本锁定](https://github.com/zhegu-sky/OccLoop/actions/runs/52924864252) | 通过。两版重抽样输出均吻合各自首评指纹，精确分位数一致，固定版本的全表核验和 42 项测试通过 |
| [逐帧推断](https://github.com/zhegu-sky/OccLoop/actions/runs/52926264374) | 通过。8 项测试、1,024 个相同输入、2,048 个条件回答相符，记录所有逐次耗时 |
| [补充逐帧覆盖](https://github.com/zhegu-sky/OccLoop/actions/runs/52930149379) | 整体失败。逐帧检验完成并通过，随后 `git sparse-checkout add` 不接受 `--no-cone`，未进入误报核对 |
| [单独复核误报压力](https://github.com/zhegu-sky/OccLoop/actions/runs/52932608637) | 通过。一次性检出所需输入，6 项测试、24 行汇总与 24 行配对差核对一致。未重复图像实验 |

[首评证据](cross-platform.json) · [两版数值及测试证据](numerics.json) · [后续回放](replay.json) · [逐帧计时](runtime.json) · [补充验证](stream-check.json)

### 为什么 Linux 首评可以和本机比较

原程序要求从随机种子再生设计时每个浮点数逐位相等。Linux 重新计算正弦和余弦后，两列坐标分别有 51 和 60 项不同，最大绝对差为 1.39 × 10⁻¹⁷，最大间隔为 2 ULP。[平台入口](../../b4517_portability.py)先核对全部 164 个文件的 SHA-256。除上述两列外，所有随机值、种子、放行名单、形状和数据类型必须完全相同。两列要求同号、相差不超过 4 ULP 且绝对差不超过 4 倍 0.12 所在的浮点间距。**实际评分始终读取原始存档值**。模型、输入、时间表、物理限制和身份评分函数均未改动。

Windows 评分此前在本机暂停。[断点清单](checkpoint.json)记录了 34 份已经完成的文件。[续算入口](../../b4517_resume.py)核对其字节并复用，补齐余下 30 份。云端首评从没有本轮标签的独立副本生成全部 64 份。按字段名称、形状、类型和小端数值串联后，两台机器的全部标签数组产生同一 SHA-256，包含连续测量。10 个区间端点的差异仅出现在统计阶段，见[版本实验](bootstrap.md)。

## 完整回放

```sh
python b4517_verify.py F
python b4517_verify.py D
python b4517_verify.py FT
python b4517_verify.py DT
python b4517_portable.py
```

[图像与路径核对](../../b4517_verify.py)接受 `--first` 和 `--stop` 指定左闭右开的分片编号，默认从 0 到 24。可限制 `--stage optical` 或 `--stage paths`。前者根据运动方程和投影逐像素积分，用另一种残差消元方法计算选时分数。后者从通道平衡图像重测中心与运动读数。比较中心和运动读数后，路径和基础策略的分段核对使用已验证的存档坐标、存档读数。另用批量入口和逐帧程序把图像直接推到回答，检查偏差是否会改变最终输出。复核由本项目实施，尚无外部团队复现。

[分运动记录与误差上限](replay.json)覆盖 96 个分片。独立投影核对 337,920 张灰度图、92,160 张历史图和 92,160 张入口图。共 522,240 张单相机图像，逐像素相同，合计 10,027,008,000 个像素读数，包括共享图像和背景。它们来自同一批 960 个工件组。

| 项目 | 核对量 | 核对结果 |
|---|---:|---|
| 选时分数 | 737,280 | 符号一致。归一化偏差最大 2.70 × 10⁻⁸ |
| 色差方向 | 1,474,560 | 全部一致 |
| 九对图输入 | 368,640 | 查询地址逐项一致。中心最大绝对差 1.94 × 10⁻¹⁶，运动读数 2.14 × 10⁻¹³ |
| 物理路径 | 8,847,360 | 路径筛选与真实路径复核一致 |
| 基础策略的条件输出 | 11,059,200 | 逐项一致 |

选时偏差以绝对差除以一加存档分数的绝对值。L 的最大偏差来自 `entry_fit_logit48`，主方案为 4.01 × 10⁻¹³。W、U 分别为 8.13 × 10⁻¹³、8.57 × 10⁻¹⁴。均严格低于原判据 10⁻⁷。中心和运动读数分别要求小于 10⁻¹¹ 和 10⁻¹⁰。

同一作业的[单文件程序](recover.py)在主方案所选的 L 时刻上从像素复核 30,720 个前缀、61,440 个九对图输入和 122,880 个回答。另有 480 个单条接口调用，含五个控制器。这个逐包检查覆盖主方案实际选择的时刻。上表的分段核对还覆盖 W、固定 1 秒补拍的 N 和其他时刻表的反事实记录。

该作业整体为失败。35 项测试通过后，汇总复核在第 56 项比较的区间下端触发了原有的绝对容差 2 × 10⁻¹¹。存档为 −2.618634，复算为 −2.633102 个百分点。后续图像、路径和单文件检验均完成并通过。统计部分另在 [2.5.5 环境](https://github.com/zhegu-sky/OccLoop/actions/runs/52924864252)中通过，保留 [2.2.6 的诊断](bootstrap.md)。

### 逐帧程序补充验证

```sh
python b4517_livecheck.py F
python b4517_livecheck.py D
python b4517_livecheck.py FT
python b4517_livecheck.py DT
```

[逐帧补充计划](online-check-plan.md)按已发布的计时表排除 1,024 份记录。回放程序接收运动名，也支持 `--first`、`--stop` 划定分片。每个程序实例只看当前一对图，返回后外部立即覆盖输入缓冲区。只有在收到其选时结果后，测试端才选择后四对图。对两种可能回复分别验证同一查询。结果见[逐帧记录](online.md)。

## 文件约定

- 条件名从末尾解析。最后一位为 W 或 L，倒数第二位为对准 C 或突偏 J，倒数第三位为 G、T、X、H，剩余前缀为 F、D、FT 或 DT。F 应早拍，D 应晚拍，末尾附加 T 表示成像退化。表格的 `cohort` 中 FD 为常规，T 为退化，与 `field` 中稳定切向色差 T 所在的列不同。
- [设计](design.npz)保存种子、放行位、时间和光学参数。[原图分片](bank)按运动每 40 组一个文件。灰度读数使用稀疏索引，`white` 为历史 Bayer，`color` 与 `shift_color` 为入口图。三种光照顺序为 L、W、U。
- 每份 `*_potential.npz` 保存身份揭示前的选择、分数、诊断、时刻表与全部状态条件回答。每份 `*_labels.npz` 存放对应的真实身份、轨迹、像素差等评分信息。两类文件只在评估时合并。单包程序只能读取一条实际时刻表的图像与可见元数据。
- [分组差值](paired.npz)、[逐项比较](contrasts.csv)、[误排除](retention.csv)、[调度](timing.csv)、[所选时刻](selected.csv)、[决策改变](changes.csv)、[方向估计](directions.csv)、[错因分解](effects.csv)都直接来自上述档案。
