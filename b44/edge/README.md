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
python occ_axis.py --policy anisodp
python occ_axis.py --policy axis
python paired_demo.py
python test_edge.py
~~~

三个 occ_ 开头的命令行程序在未指定输入时都读取 sample.npz。它来自开发数据 B44.3 第 72 流第一个放行工件组，种子 61007217，只含图像与单应矩阵。预期 class_id 为 4。exit_to_entry 为 [3, 1, 2]，即从左往右的出口分别对应入口第三、第一和第二件工件。初判和最终判定一致时 changed 为 false。各策略都支持同一结果时 unanimous 为 true。若无法提取完整位置，则 valid 为 false，class_id 为 −1。研究评测把此类情况计错。

- physical 采用 [B44.4](../mixture/README.md) 的 prior_pool。物理似然决定当次权重，策略本身的温度由模拟开发集标定。推理不载入网络权重。
- learned 采用主模型 gate。网络额外更新组合权重，5,748 个参数，权重压缩文件 22,687 字节。未指定参数时选用这个版本。此处保留默认值以便复现模型，未基于测试结果替换默认实现。

- memory 是 [B44.5](../history/README.md) 的共享网络。针对 16 路策略，根据当前证据及快慢历史修正相对权重。1,081 个参数，每条流保留 321 个 float32 数，合计 1,284 字节，不含临时数组。初判采用 physical。指定连续的 NPZ 路径可顺序处理多个工件组，每行输出一个 JSON。
- forget_2 是在历史开发集选出的传统对照，累计相对物理对数支持，遗忘因子为 0.98。其 score 是组合分数，未通过额外的温度校准。和 memory 一样仅在测量完整时写入下一组状态。

- anisodp 单独运行纵向加速度代价为 3 倍的五帧拟合 DP，使用相同的 216 条全局分配直接求最小代价，不加载网络。此项与研究版的动态规划目标等价。命令行不传模型权重。
- axis 为 [B44-DP 补充试验](../axis/README.md)的主方法。先运行 anisodp，再用 4,419 参数的网络对 17 路策略提出的不同身份排列做双向比较。历史为 33 个 float32 数，共 132 字节，不含临时数组。votes 列出各策略的首选类别，alternatives 给出各备选的救回、误伤、两种判断都错的三项估计。gain 为救回减误伤，可正可负。它们未通过生产校准。已知运动的新样本上，axis 比初判少错，全新运动上整体多错，尤其是倾斜分流。请勿仅凭 gain 自动指挥设备。

## 回放六个有完整前序的工件组

python paired_demo.py 在每条独立流的开头清空状态，用 prefixes.npz 中未经标注的原图和投影矩阵依序推断。每条流只含一个成像版本，从该流的第一组一直到选定案例，合计 139 个工件组。所有推断结束后，评分器才读取 examples.json 的真值和参考预测。添加 --json 可查看完整的备选收益分数。命令不访问网络。

|来源流与行号|强 DP|网络|真值|结果|
|---|---|---|---|---|
|048 的第 7 行|321|231|321|误伤|
|072 的第 60 行|321|231|231|救回|
|024 的第 9 行|213|231|213|误伤|
|000 的第 23 行|312|321|321|救回|
|032 的第 18 行|213|231|213|误伤，DP 是唯一给对的策略|
|001 的第 16 行|321|321|312|没有正确建议|

行号从 0 开始。321 表示从左到右各出口分别对应入口的第三、第二和第一件。选例覆盖不同结果，不能用这六例估计发生率。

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

若改用补充试验版本，使用 from occ_axis import OccLoopAxis 并将实例换成 OccLoopAxis()。两个类均不保存上一组工件的身份标签。重复示例只是展示接口。多路输入可用 OccLoopStream(lanes=n).step 接收 n × 12 × 3 × 2 的坐标，每个索引对应一条固定独立的流。四个噪声版本不可喂入同一条历史。

## 本机核验范围

- [研究版一致性](verification.json)共 15,360 个场景，460,800 张原始灰度图。重提取中心最大差值为 0。61,440 次初判和学习判定无变化，最大概率差小于 0.000002。另见[物理版判定复核](physical.json)。浮点运算依赖平台，不能保证在其他硬件上逐位一致。
- [耗时明细](latency.csv)与[环境及分位数](latency.json)为本机 Windows、i9-14900HX CPU、单个输入，预热 32 次后测 320 个历史场景。学习版图像处理及关联总耗时中位数 5.98 毫秒，95 分位 7.95 毫秒。排除图像采集、等待出口、模型加载和磁盘 I/O。未测嵌入式设备、功耗或生产周期。
- [B44.5 逐工单回放](history_check.json)重提取 614,400 张图像。稳定顺序 81,920 个输出，另两次各重排其中 40,960 个输出。历史网络、物理组合与传统遗忘三条路径的身份判定均与研究版一致。最大类别概率差小于 0.0000013。此处包括未放行组及旧运动复测，重排没有增加独立样本。
- [B44.5 耗时](history_latency.json)及[逐例数据](history_latency.csv)沿用相同 CPU 与 320 个历史场景，模型预热后清空状态。中位数 6.19 毫秒，95 分位 9.30 毫秒。不同时间测量的两个版本不可直接用于速度排名。
- [B44-DP 独立回放](axis_check.json)从 307,200 幅图重建 10,240 个场景，在稳定顺序和逐组切换两种情况下核对了 40,960 和 30,720 次判定。强 DP 初判、可用候选和最终身份均与研究版一致。三结果分数最大差小于 0.0000021。
- 用同样的 320 个开发工件组各做一次 CPU 回放。[强 DP](dp_latency.json)图像到身份判定中位 2.48 毫秒，95 分位 4.85 毫秒。[纠错网络及候选](axis_latency.json)中位 6.41 毫秒，95 分位 8.95 毫秒。计时包含 Python 和像素处理，未包含采集等待、网络通信和磁盘读取。没有锁定系统负载。记录见 [DP 逐次数据](dp_latency.csv)与[模型逐次数据](axis_latency.csv)。
- [整库核对脚本](https://github.com/2471946656-crypto/OccLoop/tree/main/b44/edge)中的 verify.py、check_physics.py、check_history.py、check_axis.py 和 latency.py 需要上级研究仓库的图像和策略存档。独立包只含推理所需代码、权重、演示、测试、统计与许可。
