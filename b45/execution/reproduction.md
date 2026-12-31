# B45.17a · 独立复算指南

[研究结论](README.md) · [预先方案](plan.md) · [模拟相机分片](bank/) · [冻结文件摘要](bound.json) · [云端核对记录](cloud.json)

本目录包括未放行的 80 组，便于检查样本选择和程序覆盖。统计推断只使用其余 720 组。云端与本机读取同一批已公开的模拟相机数据，计算不共用临时文件。跨系统复算无法检验真实相机上的泛化。

## 公开顺序

| 版本 | 可以看到的内容 |
|---|---|
| [B45.17 固定程序](https://github.com/zhegu-sky/OccLoop/commit/eeda7637811541fde4eee29b766ac7979063de05) | 主时刻选择、逐帧和整包程序、旧的解码器及校准 |
| [补充方案](https://github.com/zhegu-sky/OccLoop/commit/033272642aaa9e8cb61d13dd1b5f482b976b7aeb) | 样本编号规则、效应方向、保留要求、重采样方法和 24 项检验 |
| [输入设计](https://github.com/zhegu-sky/OccLoop/commit/26ff87e081ea7690a24c3b87ae30d95c13e73c13) | 800 组名单、相机配置、执行干预和前五对图选时程序 |
| [锁定回答](https://github.com/zhegu-sky/OccLoop/commit/c38b158e4c521d3d9eccfce2ef6a10c63af3713e) | 80 个图像分片、80 个条件回答分片、冻结摘要和核对代码，尚无身份标签文件及评分表 |
| [当前目录](./) | 逐包标签、组内损失、全部主对照与云端汇总 |

锁定指固定预测文件、记录时间顺序和可审查的程序边界。仿真原始运动公开，知道生成规律的人能从中推算身份。这项安排无法提供第三方保密盲测。采集程序和验证程序共用了早期仓库中的模型参数、运动约束及坐标系。验证程序单独实现传感和决策核对，尚未经过外部团队复现。

## 按当前目录原样核对

如需减少下载量，可从空目录按下列范围只取证据提交。这里固定在数据和核对程序发布时的版本，后续补充的文档和跨版本作业记录请从本页查看。

```bash
git init -q
git remote add origin https://github.com/zhegu-sky/OccLoop.git
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git config core.autocrlf false
git -c protocol.version=2 fetch --no-tags --depth=1 --filter=blob:none origin 684c55026c4de8c10b6e9565ce9311a676b763f4
git sparse-checkout set --no-cone --stdin <<'PATHS'
/*.py
/b45/execution/
/b45/**/design.npz
/b45/arrow/model.json
/b45/arrow/ties.json
/b45/reference/recover.py
/b45/reference/online.py
/b45/reference/calibration.json
/b45/value/model.json
/b45/gain/model.json
/b45/gain/fit/bound.json
/b45/gain/fit/J_labels.npz
/b45/gain/fit/R_labels.npz
/b45/gain/fit/T_labels.npz
PATHS
git checkout --detach FETCH_HEAD
```

在包含本目录的 OccLoop 检出目录根部，用 Linux 和独立 Python 环境执行下面的命令。云端用 Git 的 LF 字节计算源码摘要，Windows 检出时请保持 LF。只读核验不写入仓库。复算必须保留 Python 断言。

```bash
python3 -m venv /tmp/occloop-17a
source /tmp/occloop-17a/bin/activate
python -m pip install --only-binary=:all: numpy==2.5.5 opencv-python-headless==4.11.0.86 Pillow==11.3.0 mujoco==3.3.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
lock=f0918ef89f8e52d4b3f277eee24db71fabd1e041d6c45ff1a05ccbbae1093a10
python -B -m unittest -v test_b4517a_capture test_b4517a_score test_b4517a_public
python -B b4517a_capture.py check
python -B b4517a_score.py --lock "$lock"
python -B b4517a_review.py --lock "$lock"
python -B b4517a_receipt.py
python -B b4517a_account.py
python -B b4517a_view.py
```

如需重新计算图像、物理可行性和在线输出，可逐项执行。每条只读作业允许单独取某个运动成像组合。加上 `--first 7 --stop 8` 只复核第 7 个分片，编号从 0 开始。示例会遍历全部分片。

```bash
for law in F D FT DT; do
  python -B b4517a_verify.py --lock "$lock" "$law"
  python -B b4517a_stream.py --lock "$lock" "$law"
done
```

若要从锁定回答的历史提交重做首次揭示，另取一个干净的检出目录。使用相同的环境和 `lock`，只给评分命令增加 `--write`，再运行分组检查、逐像素与逐帧核对。该历史版本尚无云端汇总、公开文件测试、分解表和交互图，跳过 `test_b4517a_public` 以及 `b4517a_receipt.py`、`b4517a_account.py` 和 `b4517a_view.py`。若从更早的输入设计提交重新渲染，顺序为 `b4517a_capture.py prepare`、`freeze`、`seal`。浮点函数、归档压缩等差异均可能改变文件摘要。每份新渲染单独封存，不能改写本次锁定记录。

## 数据如何对应

- [设计](design.npz) 的 `seed` 和 `keep` 给出唯一身份组顺序与共同放行位。各个运动、成像、双世界和拍摄条件使用相同顺序。[配置](setup.json) 列出 27 份设计的种子字段、来源摘要以及 111 种预设回复规则的次序。历史种子字段的行数含复用，不能当作独立组的数量。
- 每个组合有 20 个分片，每片 40 组。以 [F 第 0 片](bank/F_00.npz) 和[对应回答](bank/F_00_output.npz) 为例。白光历史 `white` 为组、四时刻、相机、行、列。入口 `entry` 为组、相机状态、相机、行、列。两个世界共用这五对图。后续灰度 `counts` 的轴为组、相机状态、正反执行、世界、源时刻、相机。按 C 序逐幅取 `index` 和 `pixels` 中连续的非零像素，余下补零。六个可用源时刻的下标为 5 到 10，时间依次为 0.75、1、1.25、2、0.375、1.625 秒。保存了未选时刻供审查，送入解码器的只有所选的四对后续图。
- 回答文件的 `clock` 是组 × 相机状态，1 和 2 分别为 A 和 B。其余 `address`、`mask`、`policies` 的前四轴为组、相机状态 C/J、执行条件 0 到 4、世界。0 表示正常，1 到 4 表示实际选中时刻按时间排序后仅第几个反向执行。查询地址从 0 到 3。候选集合的两位掩码分别指向两个出口。`policies` 还包含规则和实际收到的 0、1 两种回复。对同一个输入取两列用于求期望，单次决策只收到一位。
- 各组合的 `*_labels.npz` 按组拼接，前四轴和对应的回答文件相同。`truth` 为入口和出口两件工件的排序异或，`true_paths` 记录 24 条路径与真值的相容性，`status` 是查询位置实际有无反序。`changed_pixels` 对照同一世界正常执行，`different_pixels` 对照同一执行条件下的另一个世界。标签和真实位由 [评分程序](../../b4517a_score.py) 在预测锁定后计算。
- [逐组表](groups.npz) 中 `seed` 只含 720 组。`risk20` 为 4 层 × 7 方法 × 720 组，前两层常规、后两层退化，每种成像先正常、后单反序。方法为 G、G0、P、P0、L、L0、B。`gain20` 每行对应 [24 项检验](contrasts.csv) 中的一行。两种表均以 1/20 次错认为一格，用对照减待验计算净少错。[结果摘要](results.json) 记录表格和整数数组的摘要。

- [描述性分解](accounting.csv)由 [分解程序](../../b4517a_account.py) 在主检验后生成。`constant` 表示 P 收到哪一位都一样，`B_on_0` 和 `B_on_1` 分别表示 P 的哪一列与 B 相同。`status` 为查询位置是否实际反序，`twins` 为同图且身份相反的世界对数，`P0` 和 `P1` 分别是固定取两列的错误数。列名以 20 结尾的数值除以 20 得到期望次数。`total` 为同层合计，不能与细项重复相加。
- [交互图生成程序](../../b4517a_view.py)核验三张表后，固定上报错误概率 5%，只改变正常与单反序的混合比例。运行时不读取外部资源。

## 云端作业与核验边界

下列两次测试和文末的端到端复核均使用 GitHub 公开仓库标准 Ubuntu 24.04 CPU，全部步骤通过。三个工作流只在各自测试分支首次创建时触发。工作流没有仓库写权限，读取固定的公开提交，未涉及模型训练或付费算力。下表中的程序链接指向对应的原始工作流。

| 任务 | 版本 | 核对内容 |
|---|---|---|
| [首次评分和光学复算](https://github.com/zhegu-sky/OccLoop/actions/runs/52937120646) · [程序](https://github.com/zhegu-sky/OccLoop/blob/56c974d6068ea50310dfba30602e24346c55c200/.github/workflows/b4517-exec-c38b158.yml) | Python 3.12.3，NumPy 2.5.5 | 从无标签文件的锁定版本评分。20 项测试，80 片重建，80 片逐帧程序核对 |
| [跨版本只读复算](https://github.com/zhegu-sky/OccLoop/actions/runs/52939235985) · [程序](https://github.com/zhegu-sky/OccLoop/blob/85cbe65df2eab8b2fea8df79ca37a064853400aa/.github/workflows/b4517-exec-stats-684c550.yml) | Python 3.12.3，NumPy 2.2.6 | 读取[证据提交](https://github.com/zhegu-sky/OccLoop/commit/684c55026c4de8c10b6e9565ce9311a676b763f4)。6 项公开材料检查，重算 24 项比较、48 万个重采样总差和分解表，校验交互图。工作区无改动 |

主作业的 [cloud.json](cloud.json) 与 [跨版本记录](portable.json) 中的 `review` 对象完全相同。Windows 本机使用 Python 3.12.14 和 NumPy 2.5.5，从同一冻结版本单独评分。五张主表、四份标签和逐组表的数值摘要、24 项判定及排序后的重采样总差摘要一致。与[上一轮的差异](../reference/bootstrap.md)相比，这次预先规定了从原始随机数映射到组编号的整数方法。跨版本作业没有再次模拟相机。

四个压缩标签文件的整体 SHA-256 在 Linux 和 Windows 上不同。逐数组核对名称、类型、形状和内容均相同。进一步在内存中仅改变 ZIP 中央目录的创建系统标记，Windows 为 0，Linux 为 3，每个文件九处。四个文件都精确复现了另一系统的文件摘要。保留两组原始摘要，未修改已发布归档。

### 覆盖范围

- 每个组合 800 组，每组保存 8 张白光历史、4 张入口和 96 张后续单相机图像，合计 **345,600 张，6,635,520,000 个像素**，包括未入选的后续时刻。每个像素与独立计算一致。
- 6,400 次前缀选时、64,000 份输入、1,536,000 条候选路径，111 种规则的 14,208,000 个条件回答全部吻合。选时分数归一化差的最大值小于 2.76 × 10⁻¹³，中心坐标最大差小于 1.39 × 10⁻¹⁶。逐帧接口共接收 288,000 对图，每份五对图历史只输入一次，全部 128,000 个 G 条件回答一致，选时分数绝对差小于 6.67 × 10⁻¹⁵。这些计数含未放行组。
- 补充端到端核对后，本机 B45 系列回归测试共 455 项，全部通过。按本页取回的精简副本含 911 个文件，共 42,741,370 字节，逐件与提交一致。该历史版本所含的 26 项 B45.17a 测试在该副本全部通过。不同环境中的同名测试存在重叠，不能重复计为新样本。
- 离线对照页按两种成像、四个对照、1,001 个百分比刻度核对 8,008 种组合，逐一与原表加权后的错认率及净少错数比较，另在桌面和 390 像素宽度检查排版。

### 各程序的核对方式

1. [第二套统计程序](../../b4517a_review.py) 从锁定的两列回答逐组计算收到 1 的概率，分别为 1/20 和 19/20。用分数递推二项尾概率，按每次重采样中各组的出现次数重算整数总差，核对全部排序结果的摘要、区间、判定、混合零点和 40 个保留单元。
2. [图像与决策复核](../../b4517a_verify.py) 对照种子、相机变换、曝光、位姿和位置替换。灰度积分独立分解为均匀项与时间一阶矩，反序时只改变一阶矩的符号。重构 Bayer 和灰度像素，重算增益、选时、姿态、运动、相容路径、查询地址和两列回答。连续量逐段通过容差后，后段使用封存的数值，避免把末位舍入差误当成分支变化。像素、候选、时刻、查询与身份回答要求逐项完全相等。
3. [逐帧复核](../../b4517a_stream.py) 使用 [B45.17 原有程序](../reference/online.py)。每份前五对图的历史只计算一次，随后复制状态给两个世界、五种执行条件。相机每次只写一对图，调用返回后立刻覆盖缓冲区。逐项核对强化动态规划 G 的查询地址、候选及两列回答。此处没有给学习解码 P 另测端侧时延。
4. [云端记录核对](../../b4517a_receipt.py) 比较程序摘要、文件中的数值摘要、五张表、任务覆盖数与误差上限。归档的云端记录为测试日志中的数值和作业元数据。实际运行情况可回查 GitHub Actions，日志保留期限由平台决定。

## 从图像直接推断的补充检查

主作业的分段验证会在确认连续量误差后，使用封存的中间值核对下游步骤。逐帧程序只实现了 G。为检查学习解码 P 在另一套系统上从图像开始是否能得到同一答案，又按[补充约定](direct-plan.md)运行[第三次云端测试](https://github.com/zhegu-sky/OccLoop/actions/runs/52940492991)。本项在主结果公布后进行，复用同一批输入，不增加统计样本。

[工作流](https://github.com/zhegu-sky/OccLoop/blob/79702bf6459c7bd9f46051334aa1c85518b73d8e/.github/workflows/b4517-exec-direct-3d362ff.yml)先把八个相机字段、四份参数、冻结的选时程序及依赖项复制到一个新目录。该目录没有本轮工件种子、轨迹、身份真值、放行名单和参考回答。供图程序根据五对图选时，按所选时刻和实际执行条件分别送入九对图。四个进程全部计算结束后，才在原检出目录读入已封存的回答作比较。分离工作目录用于检查程序依赖，没有提供第三方盲测环境。

[云端日志摘要与逐片记录](direct.json)显示，工作目录检查到 111 个程序模块、4 份参数、1 份冻结的选时程序和 80 份相机输入。19 项离散数组逐元素全部相同，80 个分片的摘要逐个匹配。6,400 次选时、64,000 个查询位置、候选集合与 111 种规则的 14,208,000 个条件回答均无差异，其中学习解码 P 和强化动态规划 G 各 128,000 个回答。总摘要与运行前公布的值一致。六个连续量存在末位差异，未观察到分支变化。

| 连续量 | 最大绝对差 |
|---|---:|
| 位置中心 `center` | 4.86 × 10⁻¹⁶ |
| 收益 `gain` | 1.44 × 10⁻¹⁴ |
| 选时分数 `margin` | 1.21 × 10⁻¹³ |
| 预测量 `moments` | 2.91 × 10⁻¹⁴ |
| 运动区间 `prefix_range` | 1.11 × 10⁻¹⁵ |
| 角速度读数 `reading` | 2.25 × 10⁻¹³ |

本次检查覆盖学习解码器完整的批量推断链。逐帧程序的时延和内存数据仍只对应原先测过的 G。没有独立的现场设备试验。

### 复核步骤

仅核对云端数值记录时，使用包含最新报告的目录，执行 `python -B -m unittest -v test_b4517a_direct test_b4517a_records`。它会从已发布的原始回答重算 80 个分片的离散输出摘要，另查参数、拒绝额外输入、错误检出和前两次作业记录。

重新执行端到端推断时，可用本页的精简检出命令，改取提交 `3d362ffd9c13dc6c24b571285036f94b9157f9fe`，或取包含本文的更新版本。保持相同的依赖和单线程环境。下面的目录只用于本次输出，须为新目录。保留临时结果以便定位差异。

```bash
set -e
scene="$(mktemp -d)/scene"
python -B b4517a_direct.py export "$scene"
(
  cd "$scene"
  unset PYTHONPATH
  python -B -E b4517a_direct.py inspect
  for law in F D FT DT; do
    python -B -E b4517a_direct.py infer "$law"
  done
)
python -B b4517a_direct.py compare "$scene"
```
