# OccLoop B44.4 · 单次双相机推理

本目录可独立运行。只测了三件平面、同形、无标记工件。相机标定已知，输入必须满足同一时序。**这是研究原型，不能将输出的概率直接当作生产放行许可。** 在 B44.4 的四种未见运动上，物理组合比学习组合少错。此处同时保留两种实现用于研究比较。

## 两条运行路线

使用 Python 3.12。在本目录运行。已有中心点时只需 NumPy。直接处理图像时另需 OpenCV，运行下面的演示和测试需安装二者。

~~~sh
python -m pip install numpy opencv-python-headless
python occ_edge.py --policy physical
python occ_edge.py --policy learned
python test_edge.py
~~~

两个演示都读取 sample.npz。它来自开发数据 B44.3 第 72 流第一个放行工件组，种子 61007217，只含图像与单应矩阵。预期 class_id 为 4。exit_to_entry 为 [3, 1, 2]，即从左往右的出口分别对应入口第三、第一和第二件工件。初判和最终判定一致时 changed 为 false。各策略都支持同一结果时 unanimous 为 true。若无法提取完整位置，则 valid 为 false，class_id 为 −1。研究评测把此类情况计错。

- physical 采用 [B44.4](../mixture/README.md) 的 prior_pool。物理似然决定当次权重，策略本身的温度由模拟开发集标定。推理不载入网络权重。
- learned 采用主模型 gate。网络额外更新组合权重，5,748 个参数，权重压缩文件 22,687 字节。未指定参数时选用这个版本。此处保留默认值以便复现模型，未基于测试结果替换默认实现。

## 输入合同

外部先输入入口、出口各五对，最后是两对内部观测。时间顺序为 −0.6、−0.5、−0.4、−0.3、−0.2、1.2、1.3、1.4、1.5、1.6、0.375、0.625。一次判定要等工件离开遮挡区取得外部帧。代码不读整个视频，也不把多次拍摄的四个版本输入同一判定。

~~~python
import numpy as np
from occ_edge import OccLoop

model = OccLoop('physical')
with np.load('sample.npz', allow_pickle=False) as f:
    result = model.frames(f['frames'], f['hom'])
print(result)
~~~

自有文件运行 python occ_edge.py input.npz --policy physical。文件需包含 frames 和 hom，或仅包含 centers。图像要求 uint8 灰度，形状 (12,2,120,160)。两个从平面坐标到像素的单应矩阵形状 (2,3,3)。中心点形状 (12,3,2)，使用与仿真相同的平面单位，外部按横坐标从小到大排序。推理时 model.predict 接收一个场景，model.batch 接收 (批量,12,3,2)。

## 本机核验范围

- [研究版一致性](verification.json)共 15,360 个场景，460,800 张原始灰度图。重提取中心最大差值为 0。61,440 次初判和学习判定无变化，最大概率差小于 0.000002。另见[物理版判定复核](physical.json)。浮点运算依赖平台，不能保证在其他硬件上逐位一致。
- [耗时明细](latency.csv)与[环境及分位数](latency.json)为本机 Windows、i9-14900HX CPU、单个输入，预热 32 次后测 320 个历史场景。学习版图像处理及关联总耗时中位数 5.98 毫秒，95 分位 7.95 毫秒。排除图像采集、等待出口、模型加载和磁盘 I/O。未测嵌入式设备、功耗或生产周期。
- verify.py、check_physics.py 和 latency.py 需要上级研究仓库的图像和策略存档。独立包只需 occ_edge.py、kernels.py、perception.py、config.json、weights.npz 及示例和测试。
