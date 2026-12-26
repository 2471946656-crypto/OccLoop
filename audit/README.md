# A01 · 输送带跟踪的有效性与原创性核查

[预先公开方案 ec48d34](https://github.com/2471946656-crypto/OccLoop/commit/ec48d34) · [冻结模型 3a1bed6](https://github.com/2471946656-crypto/OccLoop/tree/3a1bed6) · [输入](inputs.zip) · [逐帧结果](frames.csv) · [统计](summary.json)

## 结论

在已知竖直挡板、正方形工件及合成编码器噪声的条件下，整套改动比旧版有收益。未证明神经评分优于同信息规则。不能由本实验推断实机可靠性、论文首创或专利新颖性。

|组别|方法|可见正确|可见错位|可见漏检|遮挡误更新|每段正确率均值|
|---|---|---:|---:|---:|---:|---:|
|方形|guarded|1017|0|226|0/261|81.75%|
|方形|rule_plus|999|0|244|0/261|79.87%|
|方形|matched|1141|0|102|0/261|91.45%|
|方形|calibrated|1161|0|82|0/261|93.23%|
|边界|guarded|1079|22|243|0/160|80.33%|
|边界|rule_plus|1062|4|278|0/160|78.84%|
|边界|matched|1125|21|198|0/160|83.85%|
|边界|calibrated|1125|21|198|0/160|83.85%|

32 个种子各生成两段 48 帧序列，初始化不计分。正确率先按每段的可见帧计算，再对 32 段等权平均。遮挡阶段无输出为正确拒绝。统计单位为轨迹，不能把同一段视频的连续帧当独立实验。种子配对重采样 10,000 次，报告百分位区间。

- 主组相对 guarded 提升 11.49 个百分点（95% 区间 4.62 到 18.33），通过预设判据。
- 相对 matched 提升 1.79 个百分点（0 到 5.36），下界未超过 0，未通过判据。全部差异来自 9108 号序列的 20 帧，去掉这段后优势为零。matched 保留校准、形状补全和参考一致性，宽门限 1.5，至少一个参考须满足 0.9。rule_plus 要求两者都满足 0.9，单用它容易高估网络贡献。
- 长方形、挡板误标 2 像素和编码器断读共同出现时，两种方法的逐帧分类完全相同。calibrated 有 15 段出现错位，合计 21 帧。更保守的 rule_plus 仅错位 4 帧，但漏检多 80 帧。不得据此推荐直接驱动机械臂。
- 数据均来自独立编写的二维生成程序，与开发集仍共享颜色、运动方向、前端和对象形状假设。没有真实视频、硬件计时或第三方复现。边界组同时改变多个因素，不能单独归因。

## 当前模型到底有没有循环

[评分器](../cell.py) 从零状态开始，[输送带推理](../belt.py) 只调用一轮。第一轮中 hU 与 mean(h)C 均为零，等价分数为 tanh(xW+b)O。预案中“三个循环项”措辞不准确，实际是两个 16×16 权重矩阵。640 个参数中 512 个在这次前向不影响输出，剩余最多 128 个；这不排除多轮训练影响共享权重。零置两矩阵测试与直接算分测试见 [test_audit.py](../test_audit.py)。跨帧位置记忆和网络内部循环要区分。现阶段不能把改善归因于循环推理。

## 技术先例与差异

2026-12-26 用英文和中文检索公开论文、厂商文档与 Google Patents。检索方向包括 conveyor tracking encoder vision slip compensation、occlusion amodal tracking、template update backward tracking、输送带视觉编码器校准。以下为技术比较，未做全球专利权利要求检索。

|已有工作|已公开能力|本项目具体区别及证据缺口|
|---|---|---|
|[Universal Robots 输送带指南](https://www.universal-robots.com/articles/ur/application-installation/conveyor-tracking-with-wizard/)|编码器脉冲与输送带位移标定|采用滑动窗口内可信观测比例中位数，只校正起点参考。编码器跟踪本身已有先例。|
|[US20220373998A1](https://patents.google.com/patent/US20220373998A1/en)|用视觉模型位置修正编码器测量，涉及停带、点云和 CAD|当前场景使用二维候选和近期参考限制更新；视觉校正位移的宽泛主张不成立。|
|[TAO-Amodal](https://tao-amodal.github.io/)|在部分遮挡下估计完整物体边界|当前只按正方形面积和固定挡板边缘补列，不支持任意形状。|
|[BackTrack](https://arxiv.org/abs/2308.10604) 与 [DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM)|候选模板反向检查、干扰物感知记忆|本项目使用带面起始与近期坐标的选择一致性。保护跟踪记忆已有大量先例。|

可以继续检验的组合假设是只校正长期参考，保留短期原始位移，再要求二者同意候选且至少一路几何支持。尚无证据排除等价已有方案。下一轮应优先做对称校准对照、独立现场视频和错位代价分析。

## 复算

~~~sh
python -m unittest -v
python -m zipfile -e audit/inputs.zip runs/a01-input
python audit_run.py runs/a01-replay --source runs/a01-input
python audit_run.py runs/a01-regenerated
~~~

第一条复核计数、单轮等价性及既有测试。第二、三条直接从发布数据复跑。最后一条从种子重新生成。输入包 SHA-256 为 2c8bb5dcb80758dff1f67529f3f14e5fcb43422638af956bea7c1ec7263f7603。
