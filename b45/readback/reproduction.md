# B45.15b · 如何从公开数组核对结论

[报告](README.md) · [方案](plan.md) · [实现冻结](freeze.md) · [评分前文件摘要](bound.json) · [评分与标签摘要](results.json) · [事后诊断](trace.json)

## 只读复算

从仓库根目录运行，需 Python 3.10 或更新版本和 NumPy，保留断言。只做此项时，只需根目录下的 [b4515b_review.py](../../b4515b_review.py) 和完整的 [b45/readback](.) 目录，保持原相对位置。

```sh
python -I b4515b_review.py
```

程序固定核对首次评分的 SHA-256，经由两份清单检查 51 个 NPZ 文件。它读取查询前保存的输出，根据掩码和地址重新取得一个答复，逐项还原记录正确及相反时的结果，核对五族放行名单、候选保留、17 种方法的错误数和十个分层重采样区间。不会渲染、推理或改写任何结果。预期得到 45,504 次检查，3,947 个单解，41,557 个双解，49,704 条兼容路径。主终点 `query` 在两种记录下错 451 和 13,373 次，`peak` 错 397 和 13,427 次。

## 一对具体的图像和回复

下例使用 T 的首个放行组。掩码 3 表示第一个、第二个窗口反序，12 表示第三个、第四个反序。程序检查整个输入的 345,600 个像素是否相等，并从评分前的表读取主方法的地址和候选输出。

```python
from pathlib import Path
import numpy as np

r = Path("b45/readback")
with np.load(r / "bank/T_00.npz") as f:
    i = int(np.flatnonzero(f["keep"])[0])
    assert f["seed"][i] == 1452600015
    count = f["counts"][i]
    start = int(f["counts"][:i].sum())
    section = slice(start, start + int(count.sum()))
    img = np.zeros((count.size, 120 * 160), "u1")
    rows = np.repeat(np.arange(count.size), count.ravel())
    img[rows, f["index"][section]] = f["pixels"][section]
    img = img.reshape(2, 2, 9, 2, 120, 160)

def packet(mask, world):
    ix = [0]*5 + [int(bool(mask & bit)) for bit in (1, 2, 4, 8)]
    return img[ix, world, np.arange(9)]

assert np.array_equal(packet(3, 0), packet(12, 1))
with np.load(r / "T_potential.npz") as p, np.load(r / "T_labels.npz") as y:
    for m, w in [(3, 0), (12, 1)]:
        address = int(p["address"][i, m, w, 0])
        outputs = p["potential"][i, m, w, 0]
        reply = (m >> address) & 1
        truth = int(y["truth"][i, m, w])
        assert address == 1 and outputs.tolist() == [1, 0]
        assert reply == y["reply"][i, m, w, 0]
        assert outputs[reply] == truth and outputs[1-reply] != truth
        print(m, w, address, outputs.tolist(), reply, truth)
```

两行结果分别为 `3 0 1 [1, 0] 1 0`、`12 1 1 [1, 0] 0 1`。两种输入都查 1 秒处的窗口，答复为 0 时输出身份 1，为 1 时输出身份 0。真实答复刚好相反。该例仅演示原始数组的索引方式。

## 数组和计数单位

- [design.npz](design.npz) 的 `T_seed`、`T_keep`、`T_slot`、`T_patterns` 是 T 族编号、名单、位置异常设定和反序掩码列表，其他族换首字母。掩码的时间位权依次为 1、2、4、8。T/Q 列表为 0–15，R/J/L 为 0、1、2、4、8。掩码只用于组成模拟输入、取得真实执行位和评分。
- [bank](bank) 每族八个分片，每片 80 组。`counts` 的五轴为工件组、执行版本、世界、九个窗口、两台相机。执行版本 0 为执行指令，1 为反序，前五个窗口的两版相同。`index` 与 `pixels` 依次拼接每张图的非零像素行优先下标和八位灰度。`hom`、`width`、`polarity` 为标定、曝光跨度和原指令。`target` 为真实曝光首尾的相对转角除以跨度，仅供审计。轨迹、位置替换、编号、实际执行位、名单和另一世界均不进入查询策略。
- [T_potential.npz](T_potential.npz) 等五个文件在评分前发布。前三轴为组、掩码序号、世界。`address` 再按 [bound.json](bound.json) 的 `methods` 排列，数值 0–3 为查询地址。`potential` 最后增加一轴，依次对应收到的 0 和 1。`routes` 按 `routes` 名单存储 15 种非投票方法的两条路径编号。`center`、`reading` 是九个窗口的估计位置与九种角速率，最后一种是拟合值。
- [T_labels.npz](T_labels.npz) 等评分文件中，`truth` 为真实出口身份，0 表示原序，1 表示交换。`reply` 是各方法所查时刻的实际执行位。`decisions` 的末轴按正确回复、错误回复排列，和 `potential` 的 0、1 顺序含义不同。两个结果仅用于求期望，每次判定只取一个。
- `cuts` 末轴为 24 条路径，低两位均为 0 表示物理筛选保留。路径编号除以 8 向下取整，表示跳过前三个可查询时刻中的哪一个位置。路径奇偶给出对应出口身份。`mask` 为出口集合，0 空集、1 仅原序、2 仅交换、3 双解、4 缺失。`true_paths` 是兼容真值的路径，`intended` 还要求符合实际位置异常。`mask` 与曝光反序掩码相互独立定义。
- [results.json](results.json) 的 `scores` 同时报全量和放行，`endpoint` 为两次反序主终点，`unfiltered` 为放行前的同一终点。`units20`、`corrected20`、`added20` 除以 20 才是 5% 误码下的期望错数、纠正和新增。两方法的纠正与新增数共享同一个通道误码事件，即使地址不同。期望总差不依赖这种配对约定。`error_percent` 依次对应 0%、1%、5%、10%、25%、50%。
- [trace.json](trace.json) 的 `laws` 对两种答复均错、均对、仅记录正确时错、仅记录相反时错分别计数。`path_signs` 只检查记录正确时的错误样本，区分未采用答复、局部方向错误、方向正确但两出口都匹配，以及仅错误出口匹配。这里的匹配专指净转角同号。

## 重新计算与独立实现

本机为 Windows x64、Python 3.12.14、NumPy 2.5.5，BLAS 和 OpenMP 各用一线程。完整程序沿用的模块还会导入 opencv-python-headless 4.11.0.86、MuJoCo 4.2.0 和 Pillow 13.0.0。仅使用本机 CPU。以下复核命令会写各自的报告，适合在含数据的副本执行。

```sh
python b4515b_verify.py decisions
python b4515b_verify.py images
python b4515b_trace.py
python -m unittest test_b4515b
```

[独立核对程序](../../b4515b_verify.py)沿用前序参考实现，不调用本轮查询策略或评分函数。由图像重算位置和角速率，最大绝对差分别为 1.67 × 10⁻¹⁶ 和 1.76 × 10⁻¹³。核对后以下游共用的存档双精度值为准，另行筛选路径、排序、投票并复算精确尾概率。50,560 份输入下的 1,213,440 个路径筛选、859,520 个地址、1,719,040 个条件身份输出和 1,516,800 个条件路径编号全部一致。[图像核对](image_replay.json)通过反转时间权重重算 161,280 张存档图像，3,096,576,000 个灰度值无差异，T/Q 共核验 20,480 对互补输入。图像数包含不同执行版本，多个掩码可以复用同一次曝光。以上是同一研究环境内的代码复核。

从种子重建请另建空副本，放入根目录 Python 源文件、`b45/arrow/model.json`、`b45/arrow/ties.json`、`b45/arrow/design.npz`、`b45/turns/design.npz`、`b45/turns/guard/design.npz` 和 `b45/polarity/design.npz`。先执行以下命令，再做上述独立复核。若已有完整图像分片，生成器会核对编号和长度后跳过。`b4515b_review.py` 固定校验发布文件字节，其他平台重建时压缩差异也可能改变摘要。

```sh
python b4515b_grid.py design
python b4515b_grid.py render
python b4515b_potential.py
python b4515b_score.py
```

本次同时在完整开发环境运行 `python -m unittest discover -s . -p "test_b45*.py"`，149 项全部通过，其中六项为本轮预检。全套回归另需旧实验的数据及相应依赖。
