# B45.14 定向查新与可检验的贡献

2026-12-29。围绕时间编码、模糊中的运动方向、双传感器互补、相同外观的身份保持检索。查阅了论文、学位论文和项目页。检索词包括 `coded exposure motion direction`、`complementary shutter sequences`、`temporal order motion blur`、`particle streak directional ambiguity`、`tracking identical targets motion blur` 和 `cross-shutter guidance`。以下是对当前主张约束最大的相邻工作。这是定向查新，覆盖范围不足以给出首创性或专利结论。

## 已有工作覆盖的部分

| 研究问题 | 相近资料与已知方法 | 对本项目的限制 |
|---|---|---|
| 时间编码 | [Raskar 等，Coded Exposure Photography，2006](https://people.csail.mit.edu/bkph/courses/papers/Coded_Aperture/RaskarCodedExpLowres.pdf#page=1)利用快门序列保留模糊中的可恢复细节。[Hutchison，MIT 学位论文，2011](https://dspace.mit.edu/entities/publication/2f9b5dcd-3a58-41d1-a3d2-c761c5a12cf9)研究带符号的曝光编码及速度、形状估计。 | 通过曝光编码取得运动信息已有直接先例。这里每一路快门透过率均非负，跨视角的轴角差带符号。 |
| 互补成像 | [Jeon 等，ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Jeon_Complementary_Sets_of_ICCV_2015_paper.pdf#page=1)用互补快门序列弥补多帧去模糊中的频率损失。[Wei 等，ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/papers/Mian_Wei_Coded_Two-Bucket_Cameras_ECCV_2018_paper.pdf#page=1)展示可编程双存储单元相机。 | 两路互补采光本身不足以支撑新颖性。本实验也没有验证传感器硬件。 |
| 编码后学习时间方向 | [Video Reconstruction by Spatio-Temporal Fusion of Blurred-Coded Image Pair](https://arxiv.org/abs/2010.10052)用完全曝光和编码图像互补恢复有序视频。[Zhang 等](https://arxiv.org/abs/2311.13134)研究用编码曝光和隐式表示从模糊快照恢复视频。[Ji 等，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Ji_Motion_Blur_Decomposition_with_Cross-shutter_Guidance_CVPR_2024_paper.pdf#page=1)利用卷帘逐行延迟帮助全局快门图像恢复时间顺序。 | 用时间编码或不同快门消除方向歧义均已有研究。OccLoop 直接输出身份候选，不重建中间视频。 |
| 从亮度轨迹判断方向 | [粒子条纹测速中的方向消歧](https://www.sciencedirect.com/science/article/pii/S0955598624001924)利用梯度照明判断轨迹方向。[双色粒子条纹测速](https://link.springer.com/article/10.1007/s00348-012-1355-8)使用不同波长的照明调制。 | 亮度沿时间变化可以编码运动方向。这对渐变透过率本身的原创性主张构成直接限制。 |
| 模糊跟踪和身份 | [Tracking by Deblatting](https://link.springer.com/article/10.1007/s11263-021-01480-w)利用帧内运动模糊恢复快速目标的轨迹。[Dicle 等，ICCV 2013](https://openaccess.thecvf.com/content_iccv_2013/papers/Dicle_The_Way_They_2013_ICCV_paper.pdf#page=1)研究外观相似目标的运动关联与遮挡。 | 利用运动维持相同外观目标的身份、将帧内轨迹用于跟踪均已有先例。 |

## 本轮可保留的研究主张

**候选方法贡献。** 对两个无标记工件，位置异常和曝光内部运动异常有时可以分开。只用限速和实体间距排除路径。用双相机相反的时间权重估计无向中心轴的有符号角速度。允许某次位置被跳过，仍将该次的速度证据用于路径排序。交换两件工件的编号不改变这个速度。反转时间码会反转估计。这个组合可以被独立复现。

**候选验证贡献。** 构造同像素、相反出口的成对连续运动。对比居中曝光、反向渐变与均值时刻匹配的错时矩形曝光，严格保持读图次数、积分透过率和放行组一致。将方向估计与最终身份排序放进相同的强化动态规划中逐项替换，同时记录误删真身份和强制错认。以上相邻资料未直接给出这一整套条件下的试验。仍可能存在未覆盖的工作。

**有证据支持的范围。** 在镜像组中，固定动态规划代价，只把传统方向测量换成 72 系数的方向估计，错误从 111 降到 20。学习型排序器在使用相同方向估计后错 40 次。L 极端反向中两者的顺序反转。方向估计的价值与最终排序的价值应分开陈述。详见[结果](README.md)和[补充配对计数](effects.json)。

**被本轮限制的主张。** 非对称渐变曝光未超过平均采光时刻匹配的矩形错时对照。未证明渐变形状有额外优势，未证明学习排序优于共用方向估计的动态规划，也未证明所有保留候选都可安全自动放行。

## 关键可证伪条件

本轮模拟的错误位置是围绕共同中心的一次固定角度替换。在同一曝光内，这个角偏置的时间导数为零，正好保存了运动方向。若整帧过期、替换图像来自其他运动、角偏置在曝光内变化或相机时序有误，这个条件可能失效。在另行登记的新样本上，若保留异常时刻的方向使误伤超过纠错，需撤回跨故障类型的泛化主张。本轮没有用这些新故障调参，也没有拿已有测试组再训练。
