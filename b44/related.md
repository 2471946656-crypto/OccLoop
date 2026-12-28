# B44 查新与可证伪的差异

检索日 2026-12-28。英文关键词涵盖 permutation / identity management、multi-hypothesis tracking、interacting multiple models、learned data association、hypothesis scoring / reranking、deferral to multiple experts、confidence calibration。核对原论文或预印本，未做穷尽专利检索，未复现这些外部系统。不同任务的论文指标不直接与本仿真比较。

## 已有工作

|先例|与本任务相关的内容|B44 能检验的差异|
|---|---|---|
|[Kondor、Howard、Jebara，AISTATS 2007](https://proceedings.mlr.press/v2/kondor07a.html)|在排列空间表示多目标身份关联的不确定性，研究对称群表示。|三件工件的六种排列可以直接枚举。将竞争关系分成一对互换与三循环，再做共享特征比较，需要优于不作邻接比较的版本。|
|[Kim 等，ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Kim_Multiple_Hypothesis_Tracking_ICCV_2015_paper.pdf)|保持多个轨迹假设，结合在线外观模型选择相互兼容的轨迹。|本任务在固定盲区两端恢复整组排列，无外观标签，不维护开放长度的假设树。|
|[Schulter 等，CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Schulter_Deep_Network_Flow_CVPR_2017_paper.pdf)|以可微优化学习多目标网络流的关联代价。|B44 冻结底层关联器，比较不同规则和 DP 给整组排列的证据，不对 DP 反向传播。|
|[Brasó 与 Leal-Taixé，CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Braso_Learning_a_Neural_Solver_for_Multiple_Object_Tracking_CVPR_2020_paper.pdf)|在检测图上通过消息传递学习全局关联。|这里图节点是完整排列，比较对象是不同的最终身份解释。图结构推理本身已有先例。|
|[Liu 等，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Uncertainty-aware_Unsupervised_Multi-Object_Tracking_ICCV_2023_paper.pdf)|用关联相似度和竞争差距识别有疑问的匹配。|本轮比较初判与替代排列两者的整组判对概率，直接计入改对、误伤、错上加错及重复错误。|
|[IMM-MOT，2025 预印本](https://arxiv.org/abs/2502.09672)|通过交互多模型滤波适应不同运动模式。|B44 同时保留多个运动解释在同一次观测下的代价，不等同于交互滤波或显式估计真实运动模式。|
|[Du、Lenssen、Bilen，CoMem，2026 预印本](https://arxiv.org/abs/2612.14935)|维护相互竞争的关联历史和各自记忆，在假设内及跨假设学习排序。|与本研究比较多种解释最相近的方向之一。本轮的代价张量来自共同双视角窗口，不维护独立对象记忆历史。不能将保留备选和学习假设排序称为首创。|
|[Verma 等，AISTATS 2023](https://proceedings.mlr.press/v206/verma23a.html) 和 [Jitkrittum 等，NeurIPS 2023](https://papers.nips.cc/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html)|前者研究向多专家转交与置信度校准，后者研究基于置信度的级联转交何时不足。|单靠初判置信度不能得知改判能否救回。本轮不节省观测或计算，约束是同一名单和相同输入。|

## 本项目的实证门槛

- 多个候选可提出同一排列。B43.2 按方法预估风险，B44 在多个规则的代价通道上只为每种结果建一个输出节点。这并不保证对重复输入通道完全不敏感。与按方法预测和不比较邻接的消融分别检验。
- 新增 DP 的收益可以来自候选集中多出正确答案，也可以来自用 DP 分数重新解释旧候选。必须分别比较同分数限制八种建议、完整十种、从头训练八种的结果。
- 切换有价值的证据是同一工单下改对多于误伤，而且稳定优于不切换及无保护版本。风险排序、概率校准、纠错后的判错数是不同问题。
- 原始目标仍是三件匿名工件遮挡后的身份恢复。多运动规律、直接比较完整排列和同名单反事实核验的组合值得研究。若仅综合均值改善、个别运动下退化，须说明适用边界。未见相同组合不能证明首创。
