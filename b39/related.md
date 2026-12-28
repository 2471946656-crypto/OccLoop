# B39 证据价值与观测调度查新

检索方向包括多目标跟踪时序采样、传感器调度、信息价值、强化学习跳帧、跨路径身份关联和边缘帧率控制。以下定位来自公开论文及预印本，未对这些系统做本机跑分，未穷尽专利与付费文献。

|工作|已研究的问题|与 B39 的区别|
|---|---|---|
|[Non-Myopic Approaches to Scheduling Agile Sensors for Multistage Detection, Tracking and Identification](https://web.eecs.umich.edu/~hero/Preprints/2005ICASSP_a.pdf)|面向检测、跟踪和识别，通过信息收益与非短视决策安排观测。|本轮候选动作是同一对相机的未来取图时刻，目标直接来自冻结指派算法的整组身份错误。|
|[FrameHopper](https://arxiv.org/abs/2203.11493)|利用离线强化学习得到在线跳帧策略，降低检测计算量。|本轮不改变观测总数，锁定双视角预算，只改变采样时间。|
|[Self-Supervised Multi-Object Tracking with Path Consistency，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Lu_Self-Supervised_Multi-Object_Tracking_with_Path_Consistency_CVPR_2024_paper.pdf)|通过不同跳帧路径的一致性学习多目标关联。|这里把同一场景各路径的实际判错差作为有监督目标，选择未来观测，保持 DP 不变。|
|[FlexTrack，预印本](https://arxiv.org/abs/2612.26504)|通过已有跟踪输出进行边缘设备上的自适应帧率控制。|本轮先取一对图，之后一次确定剩余日程，比较同一预算、同一放行名单下的效果，未实测设备功耗。|

## 潜在贡献与放弃条件

项目 B33 已有入口选时机，B38 已有延迟证据复核。B39 新增首对图像条件化的未来日程风险估计和冻结 DP 的反事实审计。B39.2 对相同轨迹分别计算从错到对、从对到错的概率，检验保守换时能否减少误伤。重复使用同场景不意味着独立样本增加。

只有在新轨迹上，按观测前确定的同一名单仍能稳定优于校准定时、动作先验和简单几何分支，才能支持学习调度具有独立实用收益。现有数据未达标。主动取图、信息价值和多路径关联都有相关先例，本轮不能证明算法首创，也没有证明对上述论文系统的性能优势。
