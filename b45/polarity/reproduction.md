# B45.15a · 复算、输入格式和审计范围

[研究报告](README.md) · [反例推导](proof.md) · [事前登记](plan.md) · [生成前冻结记录](freeze.md)

## 只读复算

从 OccLoop 仓库根目录运行。只读程序只需要 Python 和 NumPy。

```sh
python -I b4515_review.py
```

[程序](../../b4515_review.py)固定核对 [results.json](results.json) 和其中记录的 46 个文件的 SHA-256，检查共同名单，逐组重新计算 16 种方法的单故障错误和物理候选。还会从存档的双相机读数中，检查 1,280 个镜像组的真实像素互补关系。预期得到 45,504 次放行候选检查、3,936 次正确唯一、41,568 次两解、49,824 条保留的参考路径。快速检查不重算图像提取或模型推断。

[离线展示文件](witness.html)下载后用浏览器打开。数据全部内嵌，T 和 Q 各取第一组放行样本，编号分别为 1451500014、1451600018。选择两种真实轨迹的反序位置，页面根据存档灰度值计算差异，所列身份预测和推测时刻来自冻结输出。窗口内逐时间步的图像没有提供给算法。事后选取的演示只用于复核。

## 图像与元数据

[设计文件](design.npz)给出曝光权重、九个时间点、基础投影、分组种子、事前名单、位置异常设置与时间反序组合。单个文件 `bank/Q_00.npz` 含 80 组。每族八个文件，共 40 个分片。随机化先按 20 组的区块完成，再按 80 组写盘。每个相机每个窗口在每种执行方式下只有一张积分图。重复使用同一曝光的反事实比较不增加在线读图次数。

| 图像分片字段 | 数组说明 |
|---|---|
| `counts` | 组 × 2 种执行方式 × 世界 × 9 窗口 × 2 相机。每张图的非零灰度数。世界数在 T/Q 为 2，其余为 1。|
| `index`、`pixels` | 按上述次序逐图拼接的非零像素行优先下标和 8 位灰度。每张图 120 行、160 列。|
| `hom`、`width`、`polarity` | 组内相机标定、九次曝光的时间跨度和算法收到的指令。实际执行反序时不更改指令。|
| `actual`、`target`、`rotation`、`parameters`、`jitter`、`envelope` | 仅供仿真或审计的轨迹、角速率、位置替换、生成参数、扰动与运动界。|
| `seed`、`slot`、`keep` | 工件组编号、异常类别、固定名单。均不送入模型。|

两个执行版本在前五个窗口逐像素相同。后四个时刻的位权按时间依次为 1、2、4、8。读取一个掩码时，每个窗口只选一个执行版本中的一对图。T/Q 的掩码按 0–15 顺排，R/J/L 的掩码数组依次为 0、1、2、4、8。

以下代码仅依赖 NumPy，从第一组 T 构造相反身份但完全相同的两份输入。位掩码只用于取出对应的模拟图像，未包含在模型输入中。两条轨迹共用同一组的相机信息。

```python
import numpy as np

with np.load("b45/polarity/bank/T_00.npz", allow_pickle=False) as f:
    n = f["counts"][0]
    frame = np.zeros((n.size, 19200), "u1")
    s = slice(0, int(n.sum()))
    frame[np.repeat(np.arange(n.size), n.ravel()), f["index"][s]] = f["pixels"][s]
    frame = frame.reshape(2, 2, 9, 2, 120, 160)
    print(int(f["seed"][0]), f["polarity"][0])

def packet(world, mask):
    flags = [0]*5 + [int(bool(mask & bit)) for bit in (1, 2, 4, 8)]
    return frame[flags, world, np.arange(9)]

a, b = packet(0, 3), packet(1, 12)
assert a.size == 345600 and np.array_equal(a, b)
with np.load("b45/polarity/T.npz", allow_pickle=False) as result:
    assert result["keep"][0]
    assert result["truth"][0, 3, 0] == 0 and result["truth"][0, 12, 1] == 1
    assert np.array_equal(result["answers"][0, 3, 0], result["answers"][0, 12, 1])
print("equal inputs, opposite labels")
```

[逐项输出](T.npz)按族单独存储，前三轴为组、掩码序号、世界。`truth` 取 0 为原序，1 为交换。`answers` 最后一轴按 `results.json` 的 `methods` 排列。`routes` 只存前 14 种具有单路径答案的方法。`timing` 的两列分别为传统与学习方向推断的反转位置。0 表示未发现故障，1–4 对应四个时刻。`fault` 单独记录真实位置异常。`reading` 为九个时间点的测量，`center` 为测得的圆心。`pixel_diff` 的轴为组、世界、入口后四个时刻。

`cuts` 对每条输入有 24 个路径标志，低两位均为零即保留。`mask` 的 0、1、2、3、4 分别为空、仅原序、仅交换、两解、缺失。`true_paths` 和 `intended` 为真值兼容路径和满足指定位置替换条件的子集。`mask` 是物理候选，与选择曝光版本的四位掩码无关。

## 重建与独立计算

本机使用 Windows x64、Python 3.12.14、NumPy 2.5.5、单线程 BLAS 和 OpenMP。全量流程沿用旧模块，导入依赖包括 opencv-python-headless 4.11.0.86、MuJoCo 4.2.0 和 Pillow 13.0.0。该研究仅使用 CPU。`b4515_images.py` 的第一版文件头低估了传递依赖，已修正文档。无需仿真依赖的只读检查使用上文的 `b4515_review.py`。

在包含数据的仓库副本中，下面的命令分别进行数值复核、曝光积分复算、事后描述、生成离线展示及回归测试。前四项会写入各自的输出。请保持 Python 断言开启。

```sh
python b4515_verify.py
python b4515_images.py
python b4515_diagnostics.py
python b4515_witness.py
python -m unittest discover -s . -p "test_b45*.py"
```

要从种子重建，在一个新的空目录中放入仓库根目录的 Python 源文件，以及 `b45/arrow/model.json`、`b45/arrow/ties.json`、`b45/arrow/design.npz`、`b45/turns/design.npz`、`b45/turns/guard/design.npz`。若还要生成展示文件，带上 `b45/polarity/witness.tmpl`。先运行以下三条命令，再运行上述复核。若已有分片，生成器核对其编号、设置及像素长度并跳过，避免覆盖。摘要以首次发布版本为准，不应因库版本、浮点或压缩差异调整分组或重新选参。

```sh
python b4515_grid.py
python b4515_bank.py
python b4515_score.py
```

[图像复核](../../b4515_images.py)沿用上一轮复核的连续轨迹积分，直接改变时间权重的一阶矩。它还枚举了每组镜像输入的 16 × 16 对组合。共检查 161,280 张存档图像，所有灰度值一致。[路径复核](../../b4515_verify.py)分别用特征向量法与复数角度差重建位置、速度，以五次显式平方残差计算替代最小改变量公式，再用多项式系数计数复算精确尾概率。测量数值核对后用存档的双精度测量作为下游计算的共同边界。50,560 份输入中身份、路径、反转位置均无差异。原始图像和不同组合下的输入数量不同，因为相同曝光会在多个反事实组合中共享。

[分层诊断](diagnostics.json)只重新统计原有答案，区分事前重合条件与事后按时间划分的子集。没有依据这些子集选择新规则或参数。
