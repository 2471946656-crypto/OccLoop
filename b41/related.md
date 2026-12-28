# B41 的相关工作和原创性边界

本轮查阅主动感知、多目标跟踪、分布外检测和运行时回退的代表性原始论文。下表概括论文的研究对象，未复现这些外部系统，也未做穷尽的专利或文献检索。

|已有研究|论文所做的工作|B41 应区分的问题|
|---|---|---|
|[Kreucher 等，Sensor management using an active sensing approach](https://web.eecs.umich.edu/~hero/Preprints/2005SP.pdf)|多目标跟踪中，用粒子滤波、预测密度和 Rényi 散度选择传感动作。|本项目固定取图次数，直接比较两个候选时刻对最终身份排列判错的影响。|
|[Chen 等，GenNBV，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_GenNBV_Generalizable_Next-Best-View_Policy_for_Active_3D_Reconstruction_CVPR_2024_paper.pdf)|以强化学习选择无人机视点，检验三维重建策略在未见几何体和数据集上的覆盖率。|B41 只选时间，检验运动生成器和成像条件改变后，既有观测收益预测能否迁移。|
|[Cheng 等，ReST，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Cheng_ReST_A_Reconfigurable_Spatial-Temporal_Graph_Model_for_Multi-Camera_Multi-Object_Tracking_ICCV_2023_paper.pdf)|以可重构时空图进行多相机多目标关联，处理遮挡与身份切换。|B41 各方法共用同一关联器，比较调度决策。相对固定时刻的差值不能证明关联算法领先。|
|[Hendrycks 与 Dietterich，ImageNet-C/P](https://arxiv.org/abs/1903.12261) 和 [Guo 等，Effects of Blur and Deblurring to Visual Object Tracking](https://arxiv.org/abs/1908.07904)|前者系统测试分类模型的常见图像退化，后者直接在视频跟踪中比较运动模糊程度及去模糊的作用。|退化鲁棒性测试已有大量先例。本轮同轨迹成像对照可分析联合退化造成的变化，单项因素仍需分别干预。|
|[Lee 等，NeurIPS 2018](https://papers.nips.cc/paper_files/paper/2018/hash/abdeb6f575ac5c6676b747bca8d09cc2-Abstract.html)|对深度特征拟合类别条件高斯分布，以马氏距离评估异常。|B41 对首帧衍生特征拟合一个共享参考分布。校准集分位数无法保证新环境的误报率或回退收益。|
|[Contreras 等，SODA-MPC](https://arxiv.org/abs/2406.02436)|用校准过的集成模型监测分布外预测，触发基于可达性的车辆控制回退。|B41 的回退只恢复固定时刻采样，仍可能出现错认或测量失败，没有可达性或安全保证。|
|[Guérin 等，Out-Of-Distribution Detection Is Not All You Need](https://arxiv.org/abs/2211.16158)|指出识别分布变化与发现模型错误之间存在差距，主张直接评估错误拦截能力。|本轮还需问固定采样是否在同一场景表现更好。即使检出模型错误，回退方案也可能同样出错。|

## 本轮可检验的贡献

相对 [B40](../b40/README.md)，新增的是在双相机遮挡恢复中，冻结观测收益预测器和关联器，并将跨生成器、像素退化、调度回退置于同一组配对检验。关键证据来自**实际改变取图时刻的场景**。可在这些场景里统计回退后改对多少次、破坏多少次，再在完整放行名单上按[事前方案](plan.md)估计净改善区间。只记录异常触发率会把本来就选择固定时刻的场景计入。两件和四件触发的接口降级也不能作为模型主动识别风险的证据。

若门控版仅优于固定时刻，无法排除收益全部来自已有调度器。若相对冻结的 B40.2 也通过事前检验，才支持门控在指定主条件下有附加价值。即使两者均成立，仍需同等回退频率的随机对照与其他风险评分，才能进一步判断马氏距离是否有针对性地筛出了有害动作。现有文献和仿真设计均不足以宣称算法首创或工业部署可靠。
