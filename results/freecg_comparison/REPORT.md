# FreeCG 小样本求力对照

## 协议

比较苯、偶氮苯、富勒烯捕获体、Ac-Ala3-NHMe 和双壁碳纳米管。三个种子为 43、44、45。各体系沿用既有的 256/32/64 帧时间划分和 3 Å 非周期图。FreeCG 沿用其原实现的每原子自环，共用其余模型的非自环边。主指标为 64 个留出测试帧上所有原子三个笛卡尔力分量的 MAE。

使用官方 FreeCG 的固定提交 `0d0626ed05e5fc7a2bd8e91afa285c8e6851b780`。保留官方的分组张量积、注意力和等变标量读出，使用本实验的 3 层、64 通道、8 组、每组 8 个抽象边、8 个注意力头、最高角阶 2、32 个径向基。对中心化分子能量和全部原子力采用已有训练程序的标准化平方损失。每批四个构型，学习率 0.001，64 轮 Adam，共 4,096 次更新。验证集选用标准化能量和力 MAE 之和。MACE、PaiNN 和 AtomField 数据来自此前已经复核的运行，各自使用原训练设置。

FreeCG 适配改动包括修正官方仓库中遗留的 ViSNet 导入、将未使用的邻居搜索导入更换为 PyG 入口，以及用固定图上的距离适配器传入实时坐标。适配器保留上游的相对向量符号和自环规则。FP64 核验覆盖批处理、刚体变换和能量有限差分求力。完整耗时单位为秒，对应从新进程启动到输出预测和退出的墙钟时间，使用两张 RTX 4090、每张卡同时运行一个训练任务。

这轮是紧凑配置的同数据对照。官方论文配置采用 9 层、256 通道、4–5 Å 截断以及更长的训练预算。四模型结果应按当前数据和模型配置解读。

[FreeCG 论文](https://openreview.net/pdf?id=sfi2j1Ot6j) · [官方代码](https://github.com/ShihaoShao-GH/FreeCG/tree/0d0626ed05e5fc7a2bd8e91afa285c8e6851b780) · [算子核验](operator_check.json) · [适配补丁](../../freecg_compat.patch)

## 留出测试集结果

| 体系 | 原子数 | AtomField 力 MAE | PaiNN 力 MAE | MACE 力 MAE | FreeCG 力 MAE |
|---|---:|---:|---:|---:|---:|
| Benzene | 12 | **0.11507** | 0.33217 | 0.18501 | 0.19585 |
| Azobenzene | 24 | **0.25247** | 0.49232 | 0.29233 | 0.38756 |
| Buckyball catcher | 148 | **0.44371** | 0.63088 | 0.48517 | 0.73842 |
| Ac-Ala3-NHMe | 42 | 0.42560 | 0.50151 | **0.31059** | 0.43653 |
| Double-walled nanotube | 370 | 0.49026 | 0.56873 | **0.29862** | 0.48447 |

以下为完整耗时的三种子均值，单位秒。

| 体系 | AtomField | PaiNN | MACE | FreeCG |
|---|---:|---:|---:|---:|
| Benzene | 75.4 | 22.7 | 90.9 | 107.0 |
| Azobenzene | 105.8 | 23.5 | 91.8 | 109.1 |
| Buckyball catcher | 99.2 | 23.8 | 96.3 | 209.3 |
| Ac-Ala3-NHMe | 136.7 | 22.8 | 93.1 | 120.0 |
| Double-walled nanotube | 239.4 | 24.0 | 173.1 | 343.5 |

双壁碳纳米管种子 43 的首次 FreeCG 运行因 GPU 达到 99 °C 并触发硬件降频而停止。在另一张 RTX 4090 上用相同配置重跑，表中采用正常退出的重跑记录。另两个碳管种子也在该卡完成。

FreeCG 的体系均值在 1/5 个体系低于 AtomField，逐种子在 5/15 组更低。

FreeCG 的体系均值在 4/5 个体系低于 PaiNN，逐种子在 10/15 组更低。

FreeCG 的体系均值在 0/5 个体系低于 MACE，逐种子在 2/15 组更低。

FreeCG 使用 272,730–272,986 个可学习参数。验证选中轮次中位数为 61，其中 9/15 组落在最后八轮。

苯上的 FreeCG 三种子力 MAE 为 0.33480、0.17640、0.07637 eV/Å。碳管上 FreeCG 三种子平均误差略低于 AtomField，三个配对中只有种子 44 领先。该种子的 AtomField、FreeCG 和 MACE 力 MAE 分别为 0.52658、0.39912 和 0.27221 eV/Å。

## 复算

在项目根目录执行。下面的 PyTorch 依赖与现有训练环境一致，PyG 扩展对应 PyTorch 2.12 和 CUDA 13.0。

```bash
git clone https://github.com/ShihaoShao-GH/FreeCG.git /tmp/atomfield-freecg-source
git -C /tmp/atomfield-freecg-source checkout 0d0626ed05e5fc7a2bd8e91afa285c8e6851b780
git -C /tmp/atomfield-freecg-source apply "$PWD/freecg_compat.patch"
~/miniconda3/envs/yolov5/bin/python -m venv --system-site-packages /tmp/atomfield-freecg
/tmp/atomfield-freecg/bin/python -m pip install e3nn==0.5.9 torch-geometric==2.7.0 pytorch-lightning==2.5.6 ase==3.29.0
/tmp/atomfield-freecg/bin/python -m pip install --no-index -f https://data.pyg.org/whl/torch-2.12.0+cu130.html torch-scatter==2.1.2
export ATOMFIELD_FREECG_SOURCE=/tmp/atomfield-freecg-source
export PYTHONPATH="$ATOMFIELD_FREECG_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
/tmp/atomfield-freecg/bin/python compare_freecg.py --train
```

[逐体系汇总](summary.csv) · [逐种子配对结果](paired.csv)
