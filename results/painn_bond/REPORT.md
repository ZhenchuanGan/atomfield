# 两层 PaiNN 在过氧化氢三键图上的扭转势

三个种子的扫描最低点均在 128°，与 PBE0/6-31G* 参考一致。180° 相对 128° 的能量分别高 19.24、19.90、17.92 meV，参考为 18.63 meV。三个模型在留出的 136° 均给出负扭矩。[逐角度预测](predictions.csv)

| 种子 | 验证选中轮次 | 扫描最低角 | 180° 减 128°（meV） | 136° 扭矩（eV/rad） | 留出能量 MAE（meV） | 留出扭矩 MAE（eV/rad） |
|---|---:|---:|---:|---:|---:|---:|
| 43 | 177 | 128° | +19.24 | −0.01636 | 0.539 | 0.00262 |
| 44 | 157 | 128° | +19.90 | −0.01818 | 2.074 | 0.00504 |
| 45 | 198 | 128° | +17.92 | −0.01814 | 0.745 | 0.00159 |
| 参考 | — | 128° | +18.63 | −0.01938 | — | — |

表中 MAE 对两个留出区间的 25 个角度等权平均。最低角取 2° 间隔的 91 点扫描。128° 在测试区间，180° 是已见训练构型，该能量差描述已见端点与未见势阱之间的相对高度。扭矩来自模型能量对所有坐标的导数。三个种子的留出笛卡尔力分量 MAE 分别为 0.02266、0.02365、0.02254 eV/Å。[检查点记录](selection.json)

## 模型与配对条件

PaiNN 的两个独立交互块各用 4 个标量和 4 个三维向量通道，采用原论文的 20 个固定 Bessel 径向基，3 Å 余弦截断和两层逐原子读出（4 → 2 → 1）。SchNetPack 2.1.1 的表示、径向基、截断和读出直接参与训练。H/O 种类重映射为嵌入表的两行。可训练参数共 941 个，其中元素嵌入 8、径向过滤器 504、邻居交互 160、原子内混合 256、能量读出 13。PaiNN 和 AtomField 的参数规模与读出非线性均有差异。[官方实现](https://github.com/atomistic-machine-learning/schnetpack/blob/v2.1.1/src/schnetpack/representation/painn.py) · [原论文](https://proceedings.mlr.press/v139/schutt21a/schutt21a.pdf)

两模型只传递六条有向消息（对应三条无向共价键）。PaiNN 直接读取与 AtomField 相同的元素、坐标、邻接掩码、训练角、相对能量锚点和 Cartesian 力标签，从训练集计算三项损失尺度。三个种子的初始化随机数取相同种子，架构不同导致参数和学习轨迹不同。各次 PaiNN 训练与其种子对应的 AtomField 训练已逐项核对数据哈希、完整批序哈希、训练尺度及划分。两者均为 200 轮、Adam 0.003、批量 8、每种子一个预设配置，按同一验证准则独立选轮次。[预设协议](protocol.md)

## 复现

从项目根目录调用。此次运行在 CPU 上使用一个线程与 FP64，环境是 Python 3.10、PyTorch 2.12.0+cu130、SchNetPack 2.1.1。完整运行时版本见机器可读清单。脚本对新版 PyTorch 已移除的 DataLoader 类型注解提供导入兼容；该类型注解供 SchNetPack 导入，与网络模型算子无关。[环境清单](environment.json) · [训练及重放](../../painn_torsion.py)

本机的独立虚拟环境可直接复现：

```bash
for seed in 43 44 45
do
    /tmp/atomfield-painn/bin/python painn_torsion.py --seed "$seed"
done
/tmp/atomfield-painn/bin/python painn_torsion.py --evaluate
```

在本机已有的 PyTorch 基础环境上重建后，亦可用新环境的解释器执行上面的脚本：

```bash
~/miniconda3/envs/yolov5/bin/python -m venv --system-site-packages /tmp/atomfield-painn-repro
/tmp/atomfield-painn-repro/bin/python -m pip install --no-deps schnetpack==2.1.1
/tmp/atomfield-painn-repro/bin/python -m pip install \
    ase==3.29.0 pytorch-lightning==2.6.6 torchmetrics==1.9.0 \
    hydra-core==1.3.8 hydra-colorlog==1.2.0 rich==15.0.0 \
    fasteners==0.20 dirsync==2.2.6 torch-ema==0.3 matscipy==1.3.1 \
    tensorboardX==2.6.5 h5py==3.16.0
```

SchNetPack 2.1.1 包含用于其他模块的较旧 SymPy 依赖约束。此独立环境沿用当前 PyTorch 的 SymPy 1.14.0，使用发行版提供的 PaiNN 计算路径。
