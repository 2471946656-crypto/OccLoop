# B45.15m · 从传感器原始读数复核选时和身份

[结论与限制](README.md) · [开发组检验](pilot.md) · [事前计划](plan.md) · [局部方程](model.md) · [单条调用](inference.md)

## 先复核已发布的文件

以下命令在仓库根目录运行，需保留 Python 的断言。推断文件只依赖标准库和 NumPy，完整复算沿用项目的 OpenCV、MuJoCo 和 Pillow 环境。本机使用 Python 3.12.14、NumPy 2.5.5，数值库设为单线程，全程使用 CPU。Node.js 只用于检查离线页面。无需采集新样本。

```sh
python -I b4515m_identify.py
python b4515m_calcheck.py
python b4515m_sensorcheck.py
python b4515m_review.py
python -I b4515m_tables.py
python -I b4515m_advice.py
python -I b4515m_export.py
python -I test_b4515m_portable.py
python -I b4515m_portable.py
python -I b4515m_view.py
node b45/spectrum/check_view.cjs
```

- [可辨识性复核](../../b4515m_identify.py)用有理数核对 576 个例子，另用 600 个随机设计检验两种消除未知量的写法。此项与工件样本无关。
- [校准复核](../../b4515m_calcheck.py)从开发档案独立拟合全部 504 个判别器，检查 84,480 个折外选时结果、132 行统计与推进条件。[传感器复核](../../b4515m_sensorcheck.py)用另一种积分和边缘求解方法重建开发图像及特征。见[结果](pilot.md)。
- [统计复核](../../b4515m_review.py)校验 148 个冻结输入与决策文件、48 个标签文件及首次评分。按固定顺序重建早晚选择和反事实交叉角点，核对 61,378,560 个条件答案、放行与未筛选两套计数、144 个物理条件、130 项比较和每条结论的触发条件。不同策略共享同一批输入，这些条件答案不能当成 6,137 万个独立样本。
- [表格导出](../../b4515m_tables.py)在文件已存在时逐字节检查。[交互页](../../b4515m_view.py)使用同样的数据表，检查时无需 `--write`。图像例子从原始顺序的第一个放行组提取。模拟图像、分组汇总和交互脚本都在[单个文件](view.html)内，无需启用网络服务。
- [推断导出](../../b4515m_export.py)核对单文件代码及示例。[回放](../../b4515m_portable.py)使用与大批量代码分离的推断入口，逐条检查主方法在 L 下的时刻、状态查询、候选身份、筛选路径和两个条件回答，另用四种策略抽查单条调用。它复用了算法函数，不构成独立算法复现。

## 完整成像与物理回放

```sh
python b4515m_verify.py optics
python b4515m_verify.py paths
python -m unittest test_b4515m
python -m unittest discover -s . -p "test_b45*.py"
```

[复算程序](../../b4515m_verify.py)允许在 `optics` 或 `paths` 后指定 F、D、FT、DT 中的一项。先复核该工况的成像，再做物理回放。分工况保存记录，重跑会核对已有记录。两次计算沿用同一物理假设、生成参数与标称相机，由同一项目实施。

成像复核从运动方程恢复两种相反身份的轨迹，再从积分时刻和相机投影逐像素重建原始图像。用复数乘法生成径向与横向偏移，用独立程序从每个实际视角的轮廓求增益、颜色偏移和运动读数。先核对 W 和 L 的全部决策分数及 U 的主分数，再核对离散选择。成像档案含模拟器的中间输出和各对照的图像，一次实用决策只接收其中五对前缀图。

| 常规成像 | 退化成像 | 复核范围 |
|---|---|---|
| [F](F_optical.json) · [D](D_optical.json) | [FT](FT_optical.json) · [DT](DT_optical.json) | 轨迹、图像、增益和选时 |
| [F](F_replay.json) · [D](D_replay.json) | [FT](FT_replay.json) · [DT](DT_replay.json) | 物理集合、查询与基本策略 |

本机按四个工况复核 337,920 张常规快门序列图和 138,240 张入口对照图，共 476,160 张相机原始读数，9,142,272,000 个灰度值，逐像素一致。69,120 个调度输入的离散决定均一致，连续分数的最大归一化差异为 9.652e-13，分母为原值绝对值加一。随后重建 276,480 份时刻表输入和 6,635,520 条候选路径，核对 8,294,400 项基础条件输出。这里核对的是全部预定工件组，包括未放行组。

物理回放按状态重建实际选中的图像。历史固定来自对准的相机，入口及后续取对准或偏转的投影。用成像复核过的通道平衡替换入口，再从每种时间表的九对图重建几何中心、运动读数、24 条路径的物理筛选与状态查询。复算时先核对连续量的数值差异，后续离散判断沿用冻结精度，避免舍入改变边界决定。全部下游组合另由统计程序核对。

## 怎样读数据

- [开发数据](development.npz)的 `entry` 依次为 L、W、U、N 四种曝光和传感设置，早、晚两种前缀，320 个组，两台相机，120 行，160 列。N 在开发中指无色差对照。`choices` 存的是五折的折外选择。[校准文件](calibration.json)用 320 个组重新拟合，供新组推断。
- [新组设计](design.npz)包括组种子 `seed`、事先放行位 `keep`、标称投影、相机相对转角 `beta`、传感参数 `radiometry`、场斜率 `slope`、时刻、时间表和积分节点。模拟器参数、完整备选图像和真实轨迹公开供复核。决策接口禁止读取未选的图像及隐藏参数。数据隔离依赖代码与断言，未由外部机构盲管。
- [相机库](bank)每种工况 24 片，每片 40 组。`counts` 轴为组、两个身份世界、11 个可能时刻、两台相机。按 C 序依次从 `index` 与 `pixels` 读取对应数量的非零像素，索引为 $160y+x$。`color` 是入口对照，大小为 (40,3,3,2,120,160)，轴为组、色差场 G/R/T、照明 L/W/U、相机、行、列。两世界入口相同，只存一份。`shift_` 前缀表示按偏转后的投影重新成像。每次先按相机状态取图，随后将指定传感方案的原始读数放到入口。其余时刻仍是原来的灰度积分图。
- 例如 [DTJL 的选择与条件答案](DTJL_potential.npz)为 D 应晚拍、T 横向色差、J 入口突偏、L 彩色照明。若开头为 DT 并且文件名前缀共五个字母，则为退化成像，如 [DTTJL](DTTJL_potential.npz)。`channel_gain` 是从入口图估出的 R/G/B 相对增益。`margins` 和 `choices` 分别记录分数和决策，前三个固定时间表没有分数。此处的 0、1、2 对应 N 原时刻、A 早拍、B 晚拍。L 中 `flat_margin`、`flat_gain` 是独立的 U 负对照。`policies` 轴为组、时间表、身份世界、111 项方法、两种状态答复。方法和决策名称依 [bound.json](bound.json) 的顺序。真实时刻提示 `oracle` 在评分时加入。[标签](DTJL_labels.npz)中的 `truth` 和 `true_paths` 分别是真实出口及路径。
- [逐组结果](groups.csv)提供每种运动、色差和相机状态下的选择与错误。[选时与错认](timing.csv)包含选中有效时刻后仍然出错的次数、反报时的错误以及反报概率为 5% 时的期望错误率。[配对检验](contrasts.csv)中正差代表左侧少错，单位为百分点。最后 10 项中有 8 项的分母是选时次数，另 2 项为身份次数，详见 `unit`。
- [干预分解](changes.csv)比较两种选时与两种解码图像的四个交叉结果，记录实际纠正和误伤。[方向分层](orientation.csv)只在事后计算。[物理筛选](retention.csv)检查全部固定时间表。[实际选时后的覆盖率](coverage.csv)区分单个身份、双重可能、误删和强制错认。
- [补充审查](../../b4515m_advice.py)只读取两套主方案已选定的时间表。以[来源分解](decisions.csv)追溯实际错认，以[假设改成硬筛选](exclusions.csv)检查把角速度约束或转向偏好直接用来移除路径的后果。此项仅做描述，不属于预先登记的 130 项统计比较。未改变候选评分、放行名单或判定。

## 从种子生成

开发阶段与正式阶段分别使用[开发预案版本](https://github.com/zhegu-sky/OccLoop/tree/e8771718a8e371e8ee4a3cb735b9fce32dbc8223)和[评估预案版本](https://github.com/zhegu-sky/OccLoop/tree/2ae36db41b5d4523e8f8892f4dc2fee50fd3aa69)的独立副本。第一条命令重建开发图与判别器。后者已有校准锁与新组设计，依次执行余下三条。已有 `bound.json` 时不会重新生成评估图，已有 `results.json` 时拒绝再次评分。在全新副本中先核对冻结清单再评分。若数值库或压缩字节有差异，保留原始文件作只读复核。

```sh
python b4515m_develop.py
python b4515m_bank.py design
python b4515m_bank.py freeze
python b4515m_score.py
```

| 内容 | SHA-256 |
|---|---|
| [开发参数](calibration.json) | `b173224b666a53b859ab64d151b3f9e5acfb7ff15dfd29578f82cec1e2115eb7` |
| [图像和条件答案清单](bound.json) | `b67e5accba01a35ff0d1284bd0497093b0669ccfce09de1b6d58abb4b0e51e6a` |
| [首次评分](results.json) | `2bd953743539cf64cdb69cc53b53738f37b4e9e91fad9b6077f97ded507b5c5c` |
