# PaiNN 三键图配对协议

训练前固定两层 SchNetPack 2.1.1 PaiNN，每层各四个标量、四个三维向量通道。采用原论文的 20 项固定 Bessel 径向基、3 Å 余弦包络，交互和过滤器均分层学习。两种元素各对应一行嵌入。标量通道进入 SchNetPack 原子能量读出（4 → 2 → 1，SiLU），逐原子求和。无额外角度、二面角或非键边输入。[原论文，第 4 节](https://proceedings.mlr.press/v139/schutt21a/schutt21a.pdf) · [SchNetPack 2.1.1 PaiNN](https://github.com/atomistic-machine-learning/schnetpack/blob/v2.1.1/src/schnetpack/representation/painn.py)

数据、三键图、角度划分沿用既有 AtomField。三个种子各用一次训练，同一批次索引序列，43 个训练角，FP64，Adam 0.003，批量 8，200 轮。能量差以训练角 0° 为基准。笛卡尔力对总能量求负坐标导数，扭矩由同一组力和每弧度轨迹切向量收缩得到。损失逐项累加训练集标准差归一化的相对能量 MSE、分量 RMS 归一化的笛卡尔力 MSE、投影扭矩 RMS 归一化的扭矩 MSE。按 15 个验证角的标准化能量 MAE 与扭矩 MAE 之和选权重。三次选择全部冻结后，报告 25 个留出角上的 MAE、全轨迹最低点、180° 减 128° 的带符号能量差和 136° 扭矩。每个种子只有一个训练配置，计算时间和参数量另计。
