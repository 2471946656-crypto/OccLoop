# B40 方法查新与边界

本轮公开检索覆盖主动感知、非短视传感器调度、观测价值、动态采样、概率校准及异质干预收益校准。未做穷尽专利与数据库检索，未复现下列外部算法的实测结果。

|相关工作|已有方向|本项目验证的问题|
|---|---|---|
|[Non-Myopic Approaches to Scheduling Agile Sensors](https://web.eecs.umich.edu/~hero/Preprints/2005ICASSP_a.pdf)|以预期信息收益选择跟踪、检测及识别观测，研究多步规划。|B40 固定两次预算与同一 DP，直接预测相邻取图时刻的判错差。|
|[FrameHopper](https://arxiv.org/abs/2203.11493)|离线学习视频跳帧策略并用于在线处理。|这里不减少帧数，只选择第二次双相机采样时刻。|
|[Guo 等，On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)|分析现代网络置信度及温度缩放等校准方法。|B40 对两个输出分别做带偏置的尺度调整，另在校准数据上选策略门槛。两类校准的效果须分开计。|
|[Xu 等，Calibration Error for Heterogeneous Treatment Effects](https://proceedings.mlr.press/v151/xu22c.html)|研究不同个体的干预效果预测是否校准。|本轮同一仿真可重放两个动作，检验成对收益及其符号复现性，不将其等同于真实观测数据上的因果推断。|
|[Lu 等，Self-Supervised Multi-Object Tracking with Path Consistency](https://openaccess.thecvf.com/content/CVPR2024/papers/Lu_Self-Supervised_Multi-Object_Tracking_with_Path_Consistency_CVPR_2024_paper.pdf)|通过不同观测路径之间的一致性学习多目标跟踪。|本轮用仿真身份真值监督未来动作的纠错、误伤与持平，并分开评估不同噪声下的重复获益。|

与 [B39](../b39/README.md) 相比，成对动作、纠错与误伤双向估计、固定放行名单已有基础。本轮新增条件重复测量设计，将首帧的抽样差异、同一首帧下未来坐标误差的差异和动作净收益分开核算。方法贡献候选是可复现的控制实验和证据价值监督方式。即使优于特定固定与几何基线，若不能同时证明重复监督、概率校准与选择性决策各自贡献，不能据此宣称算法首创。对跨生成器、真实硬件以及既有论文系统的优势尚未验证。
