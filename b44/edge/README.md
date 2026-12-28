# OccLoop B44 · 双相机单次与连续推理

本目录可独立运行。只测了三件平面、同形、无标记工件。相机标定已知，输入必须满足同一时序。**这是研究原型，不能将输出的概率直接当作生产放行许可。** 在第四轮和第五轮各自的新运动上，物理组合均比当轮学习组合少错。套件保留各版本供复核。

## 运行路线

使用 Python 3.12。在本目录运行。已有中心点时只需 NumPy。直接处理图像时另需 OpenCV，运行下面的演示和测试需安装二者。

~~~sh
python -m pip install numpy opencv-python-headless
python occ_edge.py --policy physical
python occ_edge.py --policy learned
python occ_stream.py --policy memory
python occ_stream.py --policy forget_2
python test_edge.py
~~~

默认演示都读取 sample.npz。它来自开发数据 B44.3 第 72 流第一个放行工件组，种子 61007217，只含图像与单应矩阵。预期 class_id 为 4。exit_to_entry 为 [3, 1, 2]，即从左往右的出口分别对应入口第三、第一和第二件工件。初判和最终判定一致时 changed 为 false。各策略都支持同一结果时 unanimous 为 true。若无法提取完整位置，则 valid 为 false，class_id 为 −1。研究评测把此类情况计错。

- physical 采用 [B44.4](../mixture/README.md) 的 prior_pool。物理似然决定当次权重，策略本身的温度由模拟开发集标定。推理不载入网络权重。
- learned 采用主模型 gate。网络额外更新组合权重，5,748 个参数，权重压缩文件 22,687 字节。未指定参数时选用这个版本。此处保留默认值以便复现模型，未基于测试结果替换默认实现。

- memory 是 [B44.5](../history/README.md) 的共享网络。针对 16 路策略，根据当前证据及快慢历史修正相对权重。1,081 个参数，每条流保留 321 个 float32 数，合计 1,284 字节，不含临时数组。初判采用 physical。指定连续的 NPZ 路径可顺序处理多个工件组，每行输出一个 JSON。
- forget_2 是在历史开发集选出的传统对照，累计相对物理对数支持，遗忘因子为 0.98。其 score 是组合分数，未通过额外的温度校准。和 memory 一样仅在测量完整时写入下一组状态。

## 输入格式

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

若从连续工单调用，复用同一个实例。一个工件组只送入一次。不同设备、工位或独立流用不同实例。为复现切换试验，工况切换时保留状态，只在独立测试流开始时清零。

~~~python
from occ_stream import OccLoopStream

model = OccLoopStream()
for filename in ['sample.npz', 'sample.npz']:
    with np.load(filename, allow_pickle=False) as f:
        print(model.frames(f['frames'], f['hom']))
model.reset()
~~~

重复示例只是展示接口。多路输入可用 OccLoopStream(lanes=n).step 接收 n × 12 × 3 × 2 的坐标，每个索引对应一条固定独立的流。四个噪声版本不可喂入同一条历史。

## 本机核验范围

- [研究版一致性](verification.json)共 15,360 个场景，460,800 张原始灰度图。重提取中心最大差值为 0。61,440 次初判和学习判定无变化，最大概率差小于 0.000002。另见[物理版判定复核](physical.json)。浮点运算依赖平台，不能保证在其他硬件上逐位一致。
- [耗时明细](latency.csv)与[环境及分位数](latency.json)为本机 Windows、i9-14900HX CPU、单个输入，预热 32 次后测 320 个历史场景。学习版图像处理及关联总耗时中位数 5.98 毫秒，95 分位 7.95 毫秒。排除图像采集、等待出口、模型加载和磁盘 I/O。未测嵌入式设备、功耗或生产周期。
- [B44.5 逐工单回放](history_check.json)重提取 614,400 张图像。稳定顺序 81,920 个输出，另两次各重排其中 40,960 个输出。历史网络、物理组合与传统遗忘三条路径的身份判定均与研究版一致。最大类别概率差小于 0.0000013。此处包括未放行组及旧运动复测，重排没有增加独立样本。
- [B44.5 耗时](history_latency.json)及[逐例数据](history_latency.csv)沿用相同 CPU 与 320 个历史场景，模型预热后清空状态。中位数 6.19 毫秒，95 分位 9.30 毫秒。不同时间测量的两个版本不可直接用于速度排名。
- [整库核对脚本](https://github.com/2471946656-crypto/OccLoop/tree/main/b44/edge)中的 verify.py、check_physics.py、check_history.py 和 latency.py 需要上级研究仓库的图像和策略存档。独立包只含推理所需代码、权重、演示、测试、统计与许可。
