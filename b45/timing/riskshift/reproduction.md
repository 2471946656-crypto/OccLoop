# 复算 B45.19e

[结果解读](README.md) · [预登记](plan.md) · [模型参数](timing.json) · [验证清单](bound.json) · [独立复核记录](audit.json)

## 快速核对 36 项比较

把同一版本的 [b4519e_quick.py](../../../b4519e_quick.py)、[groups.npz](groups.npz)、[contrasts.csv](contrasts.csv) 放到同一目录。在该目录使用带 NumPy 的 Python 执行下列命令。脚本校验两个数据文件的 SHA-256、放行名单、每组样本数、误伤与纠正的恒等式、像素下界、检验方向及分片内重采样。它不加载图像。

```powershell
python -I -B b4519e_quick.py .
```

预期最后一行是 `RISK_QUICK 160 144 36 primary True stronger False attribution False failures 0`。三个文件共 1848181 字节。

## 证据顺序

1. [1f7725f](https://github.com/zhegu-sky/OccLoop/commit/1f7725f62b5ea64c61278a6ab7f223f59f118576) 发布采样与判定规则。
2. [62a62ed](https://github.com/zhegu-sky/OccLoop/commit/62a62ed1adbecc865f59be08a33e064f926ef7f8) 公开全部开发扫描、训练行、参数、对照、评分和复核代码。开发集两个分片曾用于验证接收程序与批处理的一致性。
3. [a6792ac](https://github.com/zhegu-sky/OccLoop/commit/a6792ac938cd6af00487f544a70ba29a76f30fd5) 封存 160 组的验证输入与模型输出。推送后先用第二份检出与 Git 对象逐文件比对，再打开评分。验证清单摘要为 `7e69cdb5315383496287217fea478d8495400f41a2bd9fa260c409685c2c4aa2`。
4. [b4063fa](https://github.com/zhegu-sky/OccLoop/commit/b4063fade35bfd16dbe1b110ecf9cc3ac33253a5) 提交评分、独立计算、描述性诊断和原始双目案例。速度比例敏感性、格子边界检查和小包复算属于事后复核，未改动已封存方法。验证代码和预测锁均能通过原清单检查。

## 完整检出复算

项目回归共通过 576 项测试。从 GitHub 单独检出的副本完成了下方 17 条复算及回放命令，包括重新生成训练记录、独立重建 384,000 幅图像、全部像素分组检查和 896 次按时序回放。结果文件与发布的版本逐字节一致。

本机环境为 Windows，Python 3.12.14，NumPy 2.5.5，OpenCV 4.11.0。使用已有 NumPy 和 OpenCV，CPU 单线程。请在含项目依赖的环境执行。仓库应按 LF 检出。历史 11 个 Python 文件封存时仅末行带 CR，Git 归一化了该字节。下面的准备程序只在新目录里验证旧清单并按摘要恢复，不改 Git 工作树。先在 OccLoop 根目录运行，目标目录须尚不存在。

```powershell
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"
python -B b4518_checkout.py ../OccLoop-19e-replay
Set-Location -LiteralPath ../OccLoop-19e-replay
$lock="7e69cdb5315383496287217fea478d8495400f41a2bd9fa260c409685c2c4aa2"
python -B -m unittest -q test_b4519e_shift
python -B b4519e_bank.py --redo
python -B b4519e_fit.py
python -B b4519e_stat.py
python -B b4519e_quick.py b45/timing/riskshift
python -B b4519e_design.py verify --lock "$lock"
python -B b4519e_score.py --lock "$lock"
python -B b4519e_stat.py --lock "$lock"
python -B b4519e_check.py --lock "$lock" --redo
python -B b4519e_alias.py --lock "$lock"
python -B b4519e_stress.py --lock "$lock"
python -B b4519e_diagnose.py --lock "$lock"
python -B b4519e_examples.py --lock "$lock"
python -B b4519e_live.py b45/timing/riskshift/rescued_014.npz --bit 0
python -B b4519e_live.py b45/timing/riskshift/damaged_014.npz --bit 0
python -B b4519e_live.py b45/timing/riskshift/avoided_034.npz --bit 0
python -B b4519e_live.py b45/timing/riskshift/missed_034.npz --bit 0
```

上面的 `b4519e_bank.py` 重建拟合和开发图像并比较条件错误与像素摘要。只想复算已发布的训练行与统计结果，可跳过耗时的图像重建，并将 `b4519e_check.py` 的 `--redo` 去掉以验证复核检查点。完整流程还会独立积分运动、重建传感器像素、测角、检查时钟与每种读出的两个条件答案。在线示例每次加载一个付费包，末尾的回复位可取 0 或 1。两种可能的回复均由 examples 程序检查。

## 文件说明

- 每份 `fit_*.npz` 或 `dev_*.npz` 包含 40 个组，含 Z 原定动作、四维角度特征、早晚各在两种误码条件下的错误标志、保护标志、种子和图像摘要。训练图可以从种子及公开代码复建。逻辑次序为同源块、交叉源块，每块再依次排列组、标定、快门执行、来源、左窗、右窗、世界。
- 例如 [K0_00_raw.npz](K0_00_raw.npz) 是 K 规律、原中停、分片 00 的传感器数据。前四对图和入口图直接保存，后续图像用非零索引、像素值、数量和复用表无损表示。[同来源输出](K0_00_same.npz)含 OO、PP，[交叉来源输出](K0_00_cross.npz)含 OP、PO。编号 1 代表缩短中停，分片 01、03 使用退化成像。
- [summary.json](summary.json) 给出时钟、读出和运动的维序。组文件中的 score 形状为 160 × 8 × 13 × 27，单位为一次错认的二十分之一。recover 和 damage 相对方向策略 Z，wait 是晚拍次数。旧审计保留的 loss 只含原六个时钟，不能用它代替 score。
- [results.csv](results.csv)、[paired.csv](paired.csv)、[contrasts.csv](contrasts.csv) 中的错数、净差和区间端点除以 unit 才是期望次数。Macro 的 unit 为 60，单个面板或单种运动为 20。n 已是有效分母。晚拍及像素分组等频数除以 div。校准表的 predicted 和 observed 已折算，count 仍需除以 div。
- [safety.csv](safety.csv) 逐分片、运动、来源块保存两种时刻的完整保护检查，all 含未放行组，released 是子集，二者不相加。[流式记录](stream.json) 对 128 个抽样行各回放 7 种策略，并输出六种事件的首例。案例可能共用同一行，不能按例数推断频率。

独立性指同一项目内不同实现的交叉核对，使用了同一平台定义和已有复核库。没有外部团队复现或真实相机验证。
