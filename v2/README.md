# OccLoop-V2 · 同色工件遮挡后何时恢复跟踪？

给定首帧目标、固定竖直挡板范围和输送带累计位移，在线输出一个位置或拒绝写入。B02 方形组支持三轮模型优于指定几何规则，尚无充分证据证明多算两轮有稳定价值。真实摄像头、机器人和端侧时延未验证。建议保留单轮对照。

## 一分钟复查

在仓库根目录安装 requirements.txt。无需下载其他权重。使用新的输出目录。

~~~bash
python -m unittest -v
python -m zipfile -e v2/confirm/inputs.zip runs/b02-in
python occv2.py runs/b02-in/square/16000 --point 14 22 --weights v2/confirm/weights/three_42.npz
python b02.py runs/b02-check --source runs/b02-in
python -m zipfile -e v2/inputs.zip runs/b01-in
python b01.py runs/b01-check --source runs/b01-in
~~~

单段输入为 RGB PNG、encoder.csv 和 cover.json（挡板左右界，左闭右开）。首帧仅用指定点选择最近的彩色候选。occv2.py 命令行执行三轮，未指定权重时使用 B01 版。完整实验脚本按各版本配置深度；传入单轮权重时应直接使用 Joint(...,loops=1)。

### 从头训练

~~~bash
python -m zipfile -e audit/inputs.zip runs/train-a01
python -c "from pathlib import Path as P; from occv2 import train; train(P('runs/train-a01'),P('runs/w1'))"
python -c "from pathlib import Path as P; from b02 import train; train(P('runs/train-a01'),P('runs/w2'))"
python b01.py runs/b01-new --weights runs/w1
python b02.py runs/b02-new --weights runs/w2
~~~

两个脚本不带 --source 时从种子生成视频与标注。B02 中 v2 这一描述性对照沿用已发布的 B01 权重。训练集为 A01 的全部 64 段，包含 2,880 条可用记录。使用标注选最近的正确候选来推进训练记忆，评测时只用自己的预测。样本按候选数分组，每批 64，Adam 更新 500 次。不同 NumPy 或线性代数实现可能导致细小差异。

## 模型

[occv2.py](../occv2.py) 沿用 V1 颜色连通域、方形补全和因果校准。V1 两个参考分别投票，V2 用一个网络联合读入两种参考的有符号横向偏差与距离、面积差、颜色差、参考间偏差、距离上次写入的时间、参考和候选到挡板的关系及空候选标记。每帧从零状态开始，迭代更新 h = tanh(xW + hU + mean(h)C + b)，每轮共享权重。末轮在所有候选与拒绝选项中取最高分。跨帧保留几何参考；隐藏向量不跨帧。11 维输入、16 维隐藏、720 个参数。V1 的 640 参数量不能直接与之比较。拒绝写入时不输出位置。

[测试](../test_v2.py) 核对权重、零置循环矩阵、候选排列、无真值推理、全部逐帧标签和汇总。三轮计算能改变输出分布，但这不等于能显著提高跟踪率。

## B01 探索

[预案 7d7c6d4](plan.md) · [输入 3584 帧](inputs.zip) · [逐帧 CSV](frames.csv) · [汇总](summary.json) · [权重](weights/)

每段 56 帧，初始化不计分，中心误差不超过 3 像素为成功，漏检计失败。每段先算可见正确率再等权平均。B01 用 32 对新种子。主模型以移除真候选后监督空候选的附加样本训练。三轮 98.53%，单轮 92.95%，几何 94.92%。三轮相对几何差值 95% 区间下界为零。边界组三轮 80.57%，低于几何 83.99%。不移除训练在主组达到 100%，据此选择 B02 候选。B01 对这次选择不再是确认性结果。

## B02 预先指定的确认实验

[确认方案 4af3ae1](confirm-plan.md) · [输入 5376 帧](confirm/inputs.zip) · [逐帧 CSV](confirm/frames.csv) · [汇总](confirm/summary.json) · [权重](confirm/weights/)

48 对新种子，沿用 B01 生成器。两组仅改变条件，不把配对当成 96 个独立运动样本。单轮和三轮均不移除真候选，分别训练三次，先在每段内平均初始化 42、43、44 的指标，不做集成。规则使用相同候选、补全和参考，按两参考平均距离加面积、颜色代价选最小，超过 1.2 拒绝。它没有使用网络的全部时间与挡板特征，不构成所有可能规则的上界。

|方法|方形正确率|边界正确率|
|---|---:|---:|
|V1 calibrated|94.77%|72.38%|
|新几何规则|96.55%|74.70%|
|单轮|99.33%|79.43%|
|三轮|100.00%|79.90%|

主组对几何提升 3.45 个百分点（97.5% 配对区间 0.22 至 7.99），对单轮提升 0.67 个百分点（0 至 1.72）。预案要求两者同时通过，故总体判据未通过。三轮的三个初始化均在 2274 个可见帧全部正确，366 个完全隐藏帧均未误更新。单轮已经接近满分，不能据此推广到复杂工况。

边界组同时改变为长方形、反向滑移、挡板误标和断读。三轮每次平均错位 33.33 帧、漏检 471 帧。三帧内恢复平均仅 5.33/46 段。种子 16027、16038 未完全隐藏，首次汇总对空列表取最大值失败。修正恢复统计后沿用全部原始预测，这两段只排除于恢复分母。未更改主指标。不得把低遮挡误更新当作稳定重捕获。

## 原创性核查

- [KeepTrack](https://openaccess.thecvf.com/content/ICCV2021/papers/Mayer_Learning_Target_Candidate_Association_To_Keep_Track_of_What_Not_ICCV_2021_paper.pdf) 已学习关联目标与干扰候选。[SuperGlue](https://arxiv.org/abs/1911.11763) 已学习匹配与拒绝不可匹配项。
- [TrackMPNN](https://arxiv.org/abs/2101.04206) 已在关联图中做神经消息传递。[US20220373998A1](https://patents.google.com/patent/US20220373998A1/en) 已有视觉纠正输送带编码器位置的方案。另见 [A01 先例](../audit/README.md)。
- 本次实现的候选贡献是把长期校准残差、短期原始残差和挡板几何输入同一个小型集合评分器，并在同色遮挡中测拒绝和恢复。检索涉及英文 candidate association、message passing、conveyor encoder residual tracking 和中文传送带视觉编码器关联。没有排除等价工作。未分别剥离每种残差输入，也没有实机证据，不能主张首创。

后续优先检查边界断读期与恢复期，比较参数量匹配的非循环网络、单参考版本和现场视频。B02 结果一旦用于调参，后续确认应换新数据。
