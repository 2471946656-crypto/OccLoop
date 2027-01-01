# 遮挡工件恢复中的观测时刻风险与运动分布变化

研究稿节选 · 仿真证据 · [预登记方案](plan.md) · [原始结果](results.csv)

## Abstract

Recovering the identity of two unmarked parts after an occlusion can depend on when a stereo pair is acquired. Moving one exposure forward in time may remove the only opportunity to verify a later change in direction. On each simulated track we exchange only the seventh stereo pair and record how often this switch repairs a mistaken identity or breaks a correct association. A small decision table links angular compatibility across cameras to the consequences of changing the schedule under two training distributions. All policies use nine stereo pairs and a single noisy shutter report. We evaluate 144 previously unseen groups chosen before inference. Equal weighting of three paired motion panels yields an expected identity error of 0.3065% for the proposed scheduler, compared with 0.6585% for a prior timing rule and 0.2905% for a tuned geometric comparator. The difference from the geometric comparator remains inconclusive under the registered paired tests. The learned scheduler introduces fewer new errors but also misses more opportunities for correction. Its estimated benefit is optimistic on histories shared by different motions. These findings motivate separate reporting of harm, recovery, and operating frequencies when comparing sensing policies.

## 研究问题

对于外观相同、遮挡后可以到达相同无序位置的两个圆件，身份线索存在于运动过程。能否看见一次转向取决于相机触发的时刻。已有目标身份管理研究将减少身份不确定性作为传感器调度的目标，[Zhang 与 Hwang](https://doi.org/10.1016/j.ejcon.2020.01.004)给出了主从传感器的调度方式。[AdaFrame](https://arxiv.org/abs/1811.12432)研究了视频帧的未来效用。本文关注一个更小的干预，在观测总量已定时，把原定于遮挡后段的一对图移到前段，会改变哪些工件的恢复结果？

## 成对损失的定义

[项目早期的快门反序实验](../../polarity/plan.md)已经对身份解码器分别统计纠正和新增错误。这里固定解码器，把同一条轨迹的两次潜在拍摄作为比较对象。令 E、L 表示对同一条轨迹采用早、晚两个补拍时刻时的错认指示量。若延后本来能够答对，提前后发生的错误计作损害。相反的变化计作纠正。对给定历史 h，定义

$$
B(h)=\Pr(L=1,E=0\mid h),\qquad H(h)=\Pr(L=0,E=1\mid h).
$$

提前的期望降错量为 B(h)−H(h)。这两个量依赖同一轨迹在两种处置下的联合结果。观察数据中这类量的识别需要额外条件，参见 [Vaskov 等](https://proceedings.mlr.press/v242/vaskov24a.html)及 [Chaoge 等](https://pmc.ncbi.nlm.nih.gov/articles/PMC13703171/)。本研究在模拟器内固定轨迹、潜在异常与回复翻转事件，仅替换一个采样时刻，因而可以在指定耦合下分别核算两项。由此得到的成对结果不能直接外推到未观察另一种处置的产线日志。

## 设计与实测

从各目灰度图独立恢复转角，计算两目共享某一角速度所必需的测量容差，并记录观测对分叉运动范围的偏离。按照这些量构造离散条件风险表。对原本需要晚拍的输入，分别在两种训练速度分布下估计 B 和 H，通过开发集预选的准则决定是否将拍摄提前。选时器没有读取此后的图像或快门回复。单台相机最多一次异常的约束由独立的候选筛选步骤处理。

验证包含四条运动规律，每条有两档中停。预定的三种混合分布各以相同概率抽取早分叉和一种晚分叉，再对三个混合分布给予相同权重。共享工件、相机和成像误差的重复记录构成一个配对组。在控制 36 次比较的家族错误率后，跨环境风险表相较旧风险规则与方向策略均减少了错认。相较同样利用双目相容程度和分叉角距离的几何规则，风险表在 27 组减少错误、30 组增加错误，其余 87 组相同。组符号检验 p = 0.7914。按每 294,912 行的期望计数，几何规则多纠正 154 次，同时多损害 106.67 次。

## 限制与可证伪性

某些工件组中，拍摄时刻改变的影响集中在少量高度相关的故障组合上。总体均值因而不能代替对局部损害的报告。用冻结后的风险表移除显式容差条件，动作保持不变。对表格单元边界的核对表明，模型允许提前的单元已全部满足该条件。因此，本实验无法估计单独增加这一条件的价值。两个环境分别同意再提前的机制也没有取得相对合并估计的明确优势。

当前证据支持在本模拟任务中分别核算纠正与损害。对真实设备、未建模运动和多次异常的适用性仍然未知。若以更强的几何方案为参照，实验尚未证明风险表带来额外的平均精度收益。
