# 只给已拍图像，能否复现选时和判断？

[报告](README.md) · [接收程序](observer.py) · [流式核对](stream.json) · [复算](reproduction.md)

## 用三份观测包看一对相反身份

以下三份文件只有按时间送达的灰度图像和标定、曝光信息。它们来自同一放行组 `1477800018`，D 晚分叉，拟态替代 M，标定原位，无反序。示例按第一个满足条件的组确定，未查看读出表现来挑选。U 在第六对之后选择 014，所以在 0.75 秒拍第七对，跳过 1.25 秒。晚分叉能显示区别的两个时刻里只剩 1.625 秒。

* [sync.npz](sync.npz) 中两台在 1.625 秒都错检。相反身份的九对图逐字节相同，两个世界共用这一个文件。
* [split0.npz](split0.npz) 和 [split1.npz](split1.npz) 保持左侧故障在 1.625 秒，右侧挪到 0.75 秒。因此 1.625 秒右侧有一次干净观测。两份文件各代表一个世界。
* 0.75 秒的假工件在本例中模仿的恰好是 D 的共同运动。切换故障后，仅第八对的右相机图与原同图情形不同。把错开的两个世界互相对照，左相机九帧没有一个像素不同，右相机第八帧有 242 个像素的灰度变化。三份样本的前六对完全相同，所以任何确定性的因果控制器在选择第七对时都还看不出差异。

[在交互页逐帧核对](evidence.html)，下载文件后本地打开。以下为完整九对图后的回答。

| 条件 | 正确身份 | H 原网络 | K 同配方重训 | J 加方向差 |
|---|---|---:|---:|---:|
| 同时错检，甲乙共享 | 甲为 1，乙为 0 | 1 | 0 | 0 |
| 错开，甲 | 1 | 1 | 1 | 1 |
| 错开，乙 | 0 | 1 | 0 | 0 |

本例中 H 看到了不同的图，却仍两次都选 1。K 与 J 都能随新增线索改变答案。

身份 0 表示出口的检测顺序与入口一致，1 表示调换。它们与文件名中的世界编号没有必然对应关系。上表真值由模拟轨迹和两端检测顺序重新对齐，只用于说明示例。两个同图世界的真值相反，同一个确定性答案最多命中其一。单个示例无法代表整体收益。

## 使用

在仓库根目录运行，无需完整仿真环境。独立接收器只依赖 Python、NumPy 及下列文件所构成的相对目录结构。

```text
b45/reference/online.py
b45/timing/stream.py
b45/timing/stable.py
b45/timing/network.json
b45/timing/dual/observer.py
b45/timing/dual/trained.json
```

```sh
python -B b45/timing/dual/observer.py b45/timing/dual/sync.npz --bit 0
python -B b45/timing/dual/observer.py b45/timing/dual/split0.npz --bit 0
python -B b45/timing/dual/observer.py b45/timing/dual/split1.npz --bit 1
```

```python
import numpy as np
from b45.timing.dual.observer import Observer, Query

with np.load("b45/timing/dual/split0.npz", allow_pickle=False) as sample:
    tracker = Observer(sample["hom"])
    frames = zip(sample["gray"], sample["width"], sample["polarity"],
                 sample["times"], strict=True)
    for image, width, polarity, time_s in frames:
        assert time_s == tracker.expected_seconds
        response = tracker.push(image, width, polarity, time_s)
        if isinstance(response, dict):
            print(response["clock"], response["remaining_seconds"])
        elif isinstance(response, Query):
            print(response.seconds, response.resolve(0))
```

每次送入一对 120 × 160 的 uint8 灰度图，另给曝光宽度、指令极性和物理时间。相机矩阵是两台相机各一个 3 × 3 的名义平面投影。收到第六对后返回后续时间表，收到第九对后返回一次快门状态查询。H、K、J 不使用返回值，仍计一次查询。示例中的 --bit 1 展示反转上报。输出 retained 给出保留身份，ambiguous 表示两者都保留，alarm 表示缺乏共同可行身份等保护故障，forced 是研究用强制排序。

## 复查范围

[回放脚本](../../../b4518d_stream.py)对每个新组按固定种子抽取一种成像运动、标定、执行状态和干扰，取一组 S 和一组 A，逐个送入两个世界的相机画面。共 1,600 段、14,400 对图、9,600 个条件答案，选时、查询位置、身份集合、保护状态及三个读出的两个分支都与封存表一致。单个序列的数值历史缓冲区为 1,224 字节。这只包括常驻历史数组，未计入相机参数、网络权重、输入、临时计算和 Python 进程。没有据此估算端侧内存或吞吐量。

输入校验只能拒绝错误的时间、维度、缺图或明显不合规的数值，不能判断真实环境是否满足位移、成像误差和每台至多一次错检等前提。该程序未连接机械臂，不发送放行动作。即使候选只剩一个，也不能把仿真约束下的保留结果当作工业安全认证。
