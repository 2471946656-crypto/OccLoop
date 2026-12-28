# B35 方法查新与可证伪条件

本轮按英文关键词检索公开论文和预印本，覆盖 counterfactual invariance、spurious correlations、motion association、generalizable multi-object tracking、trajectory reconnection 和 shortcut learning。范围有限，未做穷尽式专利或学术数据库检索。以下是相关方向，未在本机复现论文指标。

|相关工作|已有内容|本轮需要单独验证的差异|
|---|---|---|
|[Veitch 等，Counterfactual Invariance to Spurious Correlations](https://arxiv.org/abs/2106.00545)|讨论反事实不变性、虚假关联与分布外预测之间的关系。|速度实际改变轨迹，不能直接当成与任务无关的属性。检验同身份、同一丢帧条件下的预测翻转及其代价。|
|[MotionTrack，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Qin_MotionTrack_Learning_Robust_Short-Term_and_Long-Term_Motions_for_Multi-Object_Tracking_CVPR_2023_paper.pdf)|学习短期和长期运动来关联轨迹。|本轮对六种出入口排列共享残差评分器，在连续漏帧下干预速度关联。|
|[GeneralTrack，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Qin_Towards_Generalizable_Multi-Object_Tracking_CVPR_2024_paper.pdf)|研究不同场景和运动条件下的通用跟踪及多尺度关联。|本轮只处理三个同纹刚体，利用可控轨迹组分离正确线索收益与误导损失。|
|[COAL，预印本](https://arxiv.org/abs/2605.14795)|已在指代表达式多目标跟踪中使用反事实学习，处理语义捷径。|本轮干预物理运动参数，评测遮挡前后身份排列，不涉及语言指代。|

可继续检验的贡献是将物理约束下成组的速度干预、去共同平移的候选路径残差、跨工件共享的循环评分与等预算误导测试结合。三联干预已在本项目 B34.2 使用。GRU、轨迹插值、反事实训练或跟踪泛化均不能作为独立首创点。若配对目标对相同样本普通训练没有稳定增益，或模型未稳定超过共享相同测量的插值规则，则暂不支持算法独特优势。当前两项均未通过。该组实验更适合作为可复现的诊断材料，不能据此宣称首创。
