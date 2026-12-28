# B43 持续误判、关联风险与回退的相关研究

**最接近的先例已经用候选相似度差判断关联风险。** [Liu 等，ICCV 2023，第 4 页，式 3](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Uncertainty-aware_Unsupervised_Multi-Object_Tracking_ICCV_2023_paper.pdf#page=4) 将匹配相似度低、竞争候选相似度接近作为两类不确定信号，用于无监督跟踪中的关联复查。B43 研究整组三个匿名工件的出口身份排列，检验一次观测能否预测相同轨迹后续重复成像中的错误，以及切换到几何规则能否净纠错。仅用候选分数差来报警，无法构成首创依据。

## 与代表性工作的对照

|研究问题|原论文已有工作|B43 的可检验差异|
|---|---|---|
|学习关联代价|[Schulter 等，CVPR 2017](https://arxiv.org/abs/1706.08482) 将网络流匹配的平滑优化过程纳入反向传播，学习多目标关联代价。|[B42](../b42/README.md) 也已学习路径代价。本轮应在工件相位相互独立、纵向错道不对称时比较旧权重与新模型。|
|按置信度改变关联方式|[Bae 与 Yoon，CVPR 2014](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Bae_Robust_Online_Multi-Object_2014_CVPR_paper.html) 利用可检测性和连续性评估轨迹片段，按置信度分配不同关联步骤。|比较两种方法在完全相同的图像和放行名单上做出的最终身份判断，统计回退改对与误伤。|
|有针对性地处理身份混淆|[Huang 等，DeconfuseTrack，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Huang_DeconfuseTrack_Dealing_with_Confusion_for_Multi-Object_Tracking_CVPR_2024_paper.pdf) 将关联分解为子问题，用针对性线索缓解混淆。|只改变现有观测的解释方式，比较相位、插值和强化动态规划等对照，各方法使用相同的取图次数。|
|选择性转交|[Jitkrittum 等，NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf) 分析只按当前模型置信度转交的局限，以及下游方法的条件优势。|判断学习模型容易出错，还需判断替代规则是否可能改对。同一场景两者都错时，预警正确也不会产生纠错。|
|分布变化下的概率质量|[Ovadia 等，NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/file/8558cb408c1d76621371888657d2eb1d-Paper.pdf) 在分布变化下评测分类模型的不确定性，使用 Brier 等指标。|分运动族评价高风险场景是否集中、预测概率是否可信。排序和概率校准须分开解读。|
|时序稳定性|[Zhang 与 Wang](https://arxiv.org/abs/1611.06467) 单列视频检测的碎片、位置、尺度与长宽比稳定性。[Shankar 等，ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Shankar_Do_Image_Classifiers_Generalize_Across_Time_ICCV_2021_paper.pdf) 检验相邻视频帧的自然扰动。|本轮在同一轨迹和时刻重采样第二次取图。四抽全错只反映相同条件下的重复失误，不能推断错误在连续生产时间中持续多久。|

## 哪些证据会推翻贡献主张

1. **机制归因**。[B42 原始审计](../b42/audit.json) 的 15 个四抽全错场景只适合诊断。若四次错误给出不同排列，不能说同一错误身份被锁定。即使四次都给出同一错误排列，共用的首帧偏差仍可能造成重复错误。对完整轨迹重采样或使用理想观测的对照有助于区分成像与关联因素。
2. **迁移能力**。按[事前方案](plan.md)在新运动族上比较相同前景分离、相同观测预算的强化规则和冻结模型。若优势仅见于合并样本或某一运动族，结论限于对应分布。总错数下降也可能伴随四抽全错场景增加。
3. **风险判断与动作价值**。第一次判定给出的风险分数预测其余三次全错，避免把第一次结果直接计入预测目标。可用校准集常数概率检验稀有事件下的 Brier 改善。若风险排序较好但真实回退净收益不及同次数随机回退，或未稳定胜过关闭门控的同一模型，只能报告风险识别，不能认定自主干预有效。

候选贡献在于把完整身份排列的重复误判、跨运动规律验证和有代价的几何回退放在同一双相机配对试验中逐项检验。本页是针对性论文查新，未复现外部论文系统，未穷尽专利与数据库，不能证明算法首创或实机可靠性。

## B43.2 多候选选择

[Verma、Barrejon 与 Nalisnick，AISTATS 2023](https://proceedings.mlr.press/v206/verma23a.html) 已系统研究多专家转交的损失函数、置信度校准和专家集成。八候选分派本身没有首创依据。本次的可检验差异是用匿名工件出口排列的相同预算重放，逐候选预测单次和条件重复错误，并比较保留首抽选择与每抽重新选择两种口径。持续风险的显式惩罚没有独立改善，不能把整体优势归入这项机制。
