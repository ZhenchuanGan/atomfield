# 原子中心连续场 GNN

[V1 方法与实验报告](EXPERIMENT_REPORT.md) 更新于 2026 年 11 月 30 日，含方向传递机制、MD 与 QM9 四方法结果、阿司匹林强基线和冻结读出的留出诊断。完整数表见[四方法对照](results/BENCHMARK_TABLES.md)。[带图 PDF](EXPERIMENT_REPORT.pdf) 为 11 月 28 日版。

每个原子保存一个可在任意相对位置查询的四通道标量场。程序用各向同性高斯之和表示这个场，每项保存局部中心、空间方差、四个通道幅度。输入为元素编号和以 Å 为单位的三维坐标，支持非周期分子。

## 模型与读出

初始场只有一个中心位于原点、宽度为 0.6 Å 的高斯，幅度是元素嵌入。每个交互层先用独立的矩阵混合自身场与邻居场的通道，把邻居场的中心平移到接收原子的坐标系，并按 3 Å 半径内的余弦截断加权，得到消息 m。层输出为 h + K * (m + γ ⊙ m²)。逐通道平方包含邻居间的交叉项，K 是积分为一的各向同性高斯卷积核。余弦截断在边界处的值和一阶导数为零，二阶导数在边界两侧不同。

两层的参数相互独立。元素嵌入分量初始标准差为 0.5，通道矩阵和能量读出向量用 Xavier 均匀初始化。交互系数每通道初值为 0.1，传播宽度初值为 0.5 Å，按对数参数化，元素偏置初值为零。默认模型对两种元素有 88 个可学习参数，对五种元素有 103 个。

```python
import torch
from atom_field import AtomFieldPotential
from training import predict_energy_forces

model = AtomFieldPotential(num_elements=2)
z = torch.tensor([0, 1, 1])  # 元素映射后的连续编号
pos = torch.tensor([[0., 0., 0.], [.9, 0., 0.], [-.3, .85, 0.]])
batch = torch.zeros(3, dtype=torch.long)
energy, force = predict_energy_forces(model, z, pos, batch, create_graph=True)
field = model.field(pos, z)[0]
values = field.evaluate(pos.new_tensor([[0., 0., 0.], [.4, .2, 0.]]))
```

能量是所有原子中心场值的线性读出加上对应元素偏置后的总和。力取总能量对各原子实际坐标的负梯度。训练损失按每个分子分别计算标准化的每原子能量平方误差和力分量均方误差，再对分子取平均。能量尺度为训练集每原子能量的总体标准差，力尺度为训练集力分量的均方根。联合训练的可执行示例见 `validate_training.py`。

完整场查询会显式展开各项。三原子全连接示例中，每个原子的项数为 1 → 10 → 505。若一层聚合了 M 项，平方产生 M(M+1)/2 个无序对；显式输出默认上限为每原子 20,000 项。能量路径将末层的高斯乘积和卷积直接在原点求值，按行分块累加有序对，保持相同的解析结果。分块限制临时张量大小，配对计算仍是二次复杂度。

## 每个输入通道的初始宽度

`AtomFieldPotential(5, width_mode="fixed")` 沿用固定宽度 0.6 Å。`width_mode="shared"` 学习一个共享初始宽度，`width_mode="per_channel"` 学习四个输入通道各自的初始宽度。训练参数为 log σ，嵌入仍给出各通道在原点的峰值。层内两个稠密通道矩阵照常混合通道，来自不同输入通道的高斯项保留各自的方差。这使混合后的输出可组合多个空间尺度。传播核宽度 τ 仍按层学习。

在相同的 28 个测试分子上，三个配对种子的平均 MAE 为固定宽度 0.6442、共享学习 0.6391、独立学习 0.6447 eV/分子。独立模型学出了不同角度响应，本次测试中三个种子的误差均略高于共享学习。

[实验协议](results/widths/protocol.md) · [QM9 对照结果](results/widths/REPORT.md) · [角度响应验证](results/widths/angular_response.png)

## 第一层到第二层传递什么

`AtomFieldPotential(5, interlayer="full")` 保留第一层所有高斯项。`interlayer="center_gaussian"` 则先求每个原子的四个中心值，再用这四个值作为原点处单个各向同性高斯的峰值，方差固定为初始场的 σ₀²。第二层的残差、自身消息与邻居消息均读取这份重建场。两版在同一组参数下有相同的第一层中心值；各自训练后，第一层参数也会分别更新。重建会同时丢弃方向分布和偏离中心的径向形状，两版仍然使用真实邻居坐标。

[配对实验协议](results/bridge/protocol.md)和[结果](results/bridge/REPORT.md)记录相同训练预算下的对照。[冻结权重的层间切换实验](results/bridge/frozen_switch/REPORT.md)则记录相同权重下每个验证分子的预测变化。三个配对种子上，完整场的验证 MAE 均较低；在同一批 28 个测试分子上，完整场仅一个种子领先，三种子平均 MAE 为 0.6442 eV/分子，中心重建为 0.6320。两版在种子 43 上的[学习率扫描](results/bridge/learning_rates.md)均以 0.003 为最佳。在项目目录用 PyTorch 环境复现主实验：

```bash
python validate_interlayer.py
for seed in 43 44 45; do
  for mode in full center_gaussian; do
    python tuning.py --model field --interlayer "$mode" --seed "$seed" --lr 0.003 \
      --epochs 200 --patience 0 --output-dir results/bridge --name "${mode}_seed${seed}"
  done
done
python evaluate_bridge.py
```

## 验证与运行

在项目目录执行以下命令。本机使用 `~/miniconda3/envs/yolov5/bin/python`，绘图需要 Matplotlib。

```bash
python validate.py --plot results/field_slices.png
python validate_readout.py
python validate_training.py
python benchmark.py --model field
```

三原子两层的 FP64 检查中，解析场与三维 Gauss–Hermite 积分的最大差为 1.23e-13。验证还包括旋转、平移、反射、原子置换、跨两层传播和坐标有限差分。分块读出与完整解析展开的力及混合参数梯度差小于 6e-15。用不同键角的两个合成构型和解析谐振子对势标签训练，一次 Adam 更新将联合损失从 172.814189 降至 165.920206。

![原子中心场的 xy 截面](results/field_slices.png)

## QM9 能量小实验

后续的[学习率扫描、消融与独立留出评估](results/tuning/REPORT.md)使用同一训练集。调参后，AtomField 与 NequIP 在新增 12 个分子上的 MAE 分别为 0.5056 和 0.3206 eV/分子，元素参考能为 0.9879。下文保留最初 8 轮小跑的设置与结果。

`data/qm9_small.npz` 来自 [DeepChem 的 QM9 SDF/CSV](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip)。用 [QM9 的排除名单](https://ndownloader.figshare.com/files/3195404) 清理后，筛选总原子数（含氢）不超过 8 的完整分子。从 108 个合格分子中按种子 42 选取 96 个，训练/验证/测试分别用 64/16/16 个。目标是带符号的 0 K 原子化能 u0_atom，从 kcal/mol 转为 eV。数据保留原始 QM9 ID 和划分，制备脚本为 `python prepare_qm9.py qm9.zip uncharacterized.txt`。这个来源提供能量标签，原子力验证使用上述独立的合成标签。

两个模型共用 `benchmark.py`。只在训练集上以元素计数对分子能量做最小二乘拟合，两种网络都学习扣除这份固定参考能后的残差，最终分子能量须加回参考能。两者使用相同的批次顺序、3 Å 截断、Adam 学习率 0.001、batch size 8、8 轮、种子 43，按验证集分子能量 MAE 选权重，两者均选中第 8 轮。官方 [NequIP 0.6.2](https://github.com/mir-group/nequip/tree/v0.6.2) 用两层卷积、l_max=1、每种不可约表示四个特征，径向网络使用八个基函数和一个八单元隐藏层。

| 模型 | 可学习参数 | 测试 MAE (eV/分子) | 测试 RMSE (eV/分子) | 测试 MAE (eV/原子) |
| --- | ---: | ---: | ---: | ---: |
| 仅元素计数参考能 | 5 个拟合系数 | 0.5742 | 0.6950 | 0.0774 |
| AtomField + 参考能 | 103 + 固定参考能 | 0.7984 | 1.0547 | 0.1069 |
| NequIP + 参考能 | 1,110 + 固定参考能 | 0.5767 | 0.7067 | 0.0779 |

每原子 MAE 是先除以各分子原子数，再在测试分子上取平均。指标和逐样本误差保存在 `results/{field,nequip}.json`，对应的 .pt 文件包含权重、元素顺序和参考能。两者均在 CPU 上用两个线程运行。这个划分和训练预算下，NequIP 的测试误差比 AtomField 小，两者都高于仅用元素计数的结果。单个种子、16 个小分子的测试结果不足以推断完整 QM9 或力预测性能。

本机复现 NequIP 的环境和命令如下。基础环境提供 PyTorch 2.12.0，两个模型均使用 FP32。

```bash
~/miniconda3/envs/yolov5/bin/python -m venv --system-site-packages /tmp/atom-field-nequip
/tmp/atom-field-nequip/bin/pip install nequip==0.6.2 e3nn==0.5.9
/tmp/atom-field-nequip/bin/python benchmark.py --model nequip
```
