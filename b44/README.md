# B44 多运动假设与自主改判

[第五轮无标签历史与重排试验](history/report.md) · [数据与复现](history/README.md) · [相关研究和验证条件](history/related.md)

[第四轮运动假设组合与失败复核](mixture/report.md) · [轻量版说明](edge/README.md) · [下载独立示例](OccLoop-B44-edge.zip)

[第三轮物理核查与限幅改判](check/report.md) · [同像素四种历史与取图时刻干预](check/twins/README.md) · [复现](check/README.md)

[第二轮跨运动失败及原因](joint/report.md) · [路径方法与复现](joint/README.md) · [新名单和测试统计](joint/results.json)

[首轮结论、机制消融和逐族结果](round1.md) · [预设方案](plan.md) · [相关工作](related.md) · [历史诊断](historical.json)

## 首轮复现

沿用 B43 的 Python 环境。从 OccLoop 根目录运行。使用存档时只需运行 b44.py 和测试。全部重建会覆盖结果，建议另用工作副本。新运动渲染使用 B43 已保存的 V003 投影，无需重新标定。已保存分片会跳过，强制重建可在两条 bank 命令后添加 --overwrite。

~~~sh
python b44_forensics.py
python b44_bank.py dev
python b44_evidence.py
python b44_model.py
python b44_bank.py test
python b44.py
python -m unittest -q test_b44
~~~

[轨迹与图像](../b44_bank.py) · [十种运动证据](../b44_evidence.py) · [训练](../b44_model.py) · [配置](model.json) · [权重](ranking.pt) · [单次推理](../b44_policy.py) · [配对计分](../b44.py) · [核验](../test_b44.py)

run000–011 是开发集补充，另使用 b43/run88–123。run012–023 选择训练轮次，run024–035 校准参数，run036–055、056–075、076–095、096–115 为四种新运动测试。各 NPZ 的 frames 依次存入口五对、出口五对、第一对窗口观测、第二次窗口取图的四个版本，视角、轨迹、运动约束、种子、提取值、分离值、真值和预抽名单同时存档。[设计](design.npz) 区分 seed 和 common。评测文件 [policy.npz](policy.npz) 每一行测量只使用四个版本之一，−1 表示缺失。allow8 与 allow10 分别记录两种候选集中六个身份排列是否存在。输出字段名称和汇总参见 [results.json](results.json)。
