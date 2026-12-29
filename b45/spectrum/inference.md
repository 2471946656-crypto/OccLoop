# 在一条输入上运行彩色照明方案

[独立脚本](recover.py) · [输入示例](example.npz) · [批量核对记录](portable.json) · [观测条件](plan.md)

程序只依赖 Python 和 NumPy。五对输入确定补拍时间，九对输入返回状态查询地址和物理候选集。调用方在已知上报状态后，可以额外要求一项强制身份决定。

```sh
python -I recover.py example.npz
python -I recover.py example.npz --reported-flip 0
```

示例取自原始次序第一个放行组，应晚拍、常规成像、横向变化场、入口相机突偏、彩色照明 L，第一条身份轨迹。此文件只保存所选的图像、标称投影、曝光宽度、光源极性和时间。没有工件组编号、真实摄像机偏移、光谱参数、运动标签或身份答案。

## 数据与调用顺序

- `gray` 是形状 (5 或 9, 2, 120, 160) 的 `uint8` 图。时间、相机、纵坐标、横坐标依次排列。只有入口一对，即下标 4，使用未插值的 Bayer 读数。相机 0 要求 RGGB，相机 1 要求 GRBG。其他图沿用仿真器的灰度双目曝光。光源时间顺序必须与[编码方案](pilot-plan.md)一致。
- `hom` 为 (2,3,3) 的标称平面到像素投影。`width` 为每对图的积分时长，限本次模型使用的 0.020 至 0.022 秒。`polarity` 为每对图的方向指令。`times` 记录采集时刻，单位为秒。五对前缀的时间固定为 −1、−0.75、−0.5、−0.25、0。
- 仿真目标为两个没有人工标记、半径 0.070 的明亮圆盘。所有图都使用相同的黑色背景。输入前不要自动白平衡、解码颜色或去除模糊。程序在入口图内部估计颜色增益。它不具备自动确认色彩格点顺序和照明指令已正确执行的能力。

```python
import numpy as np
from recover import schedule, query

with np.load("example.npz", allow_pickle=False) as z:
    case = dict(z)
prefix = {k: v if k=="hom" else v[:5] for k,v in case.items()}
next_step = schedule(**prefix)
print(next_step["clock"], next_step["supplement_seconds"])

request = query(**case)
print(request.index, request.seconds, request.candidates)
print(request.resolve(0))
```

`schedule` 用前五对图决定 A 或 B。A 的后四对时刻为 0.375、0.75、1.25、2 秒，B 为 0.75、1.25、1.625、2 秒。分数 `margin` 大于等于零选 B。该值是相对经验切点的有符号距离，没有概率含义。`query` 重新核对时间表和决策是否一致。`index` 为从零开始的帧对下标。`resolve(0)` 表示查询时的曝光极性报告与指令一致，`resolve(1)` 表示报告相反。这里的查询没有询问工件身份。

入口和出口都按工作平面的横坐标从小到大排序。`forced_exit` 为 0 或 1，分别表示入口较小者被分配到出口较小或较大者。`candidates` 可能同时含 0 与 1，此时 `ambiguous` 为真。强制决定不能当作证据唯一支持的结果。脚本不向设备发出指令，也未实现实际的生产放行控制。

四种可选 `policy` 为 `logit48`、`fisher48`、`fisher16`、`weighted`。都使用共享色差处理。另选策略时，补拍时刻可能变化。示例的九对图只适用于选到相同时间表的策略。

## 验证与耗时

[导出器](../../b4515m_export.py)复用前一版中已核验的物理约束与几何函数，增加原始颜色格点校正和两工件共同色差处理，固化 320 组开发集的权重。生成的单文件运行时无需项目的其他源码和训练集。[逐条核对](../../b4515m_portable.py)覆盖全部 23,040 条 L 前缀、46,080 条所选轨迹、92,160 个条件回答。逐一检查选时、地址、24 条路径的筛选结果、身份集合及两种上报下的强制判断，另对四种策略完成 288 次单条调用。

本机 CPU 的单条样例在预热 5 次后重复 120 次。单独调用选时的中位耗时为 19.80 毫秒，95 分位为 25.91 毫秒。九对图查询和返回结果的中位耗时为 32.66 毫秒，95 分位为 41.33 毫秒，包含程序对选时的再次核对。两段均不含图像采集、硬件等待、磁盘加载与进程启动。结果只反映一条仿真样本和本机条件，不代表部署帧率。

从完整仓库根目录复核

```sh
python -I b4515m_export.py
python -I test_b4515m_portable.py
python -I b4515m_portable.py
```
