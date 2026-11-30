# MD22 与 rMD17 的 MACE 对照

## 数据和协议

比较 AtomField、PaiNN 和官方 MACE 实现。对 MD22 的全部七个体系及 rMD17 的全部十个分子，每个体系单独训练，沿用项目已有的 256/32/64 个按轨迹时间划分的训练、验证、测试构型和 3 Å 非周期邻居图。三个训练种子为 43、44、45。主指标是在测试集上对所有原子的全部笛卡尔力分量计算 MAE，单位 eV/Å。每体系先计算各个种子的测试误差，再等权平均。

从头训练的 MACE 使用官方 `mace-torch==0.3.15` 的 ScaleShiftMACE、两个交互块、隐藏不可约表示 `16x0e + 16x1o + 16x2e`、最大球谐角阶 2、相关阶 3、8 个 Bessel 径向基和 32–32–32 的径向 MLP。每批四个构型，Adam 学习率 0.01，64 轮，合计 4,096 次更新。用训练集能量均值做零点，能量与全原子力采用与 PaiNN 相同的标准化平方损失。三个模型都以验证能量和力的标准化 MAE 之和选模。MACE 首个 32 轮、学习率 0.003 的苯试跑验证力误差仍在下降，因此正式对照采用以上 64 轮配置。试跑记录单独归档。

时间为从新训练进程启动到结束的墙钟时间，含导入、建图、训练、验证选模、测试求力和输出预测。MACE 使用两张 RTX 4090，单卡同一时刻执行一个任务，CPU 单核绑定。PaiNN 和 AtomField 沿用既有实测记录及各自的训练流程。实验衡量上述小样本、同图配置下的精度与完整成本。

[MACE 官方实现](https://github.com/ACEsuit/mace/tree/v0.3.15) · [MD22 协议](../md22_painn/REPORT.md) · [rMD17 协议](../rmd17_painn/REPORT.md) · [初次试跑验证曲线](pilot/benzene_seed43_lr003_32epochs/history.json)

## 留出测试集结果

| 数据集 | 体系 | AtomField | PaiNN | MACE | 最低误差 |
|---|---|---:|---:|---:|---|
| MD22 | Ac-Ala3-NHMe | 0.42560 | 0.50151 | 0.31059 | MACE |
| MD22 | DHA | 0.40214 | 0.49419 | 0.38782 | MACE |
| MD22 | AT–AT | 0.57777 | 0.68764 | 0.46920 | MACE |
| MD22 | Stachyose | 0.50186 | 0.56218 | 0.46351 | MACE |
| MD22 | AT–AT–CG–CG | 0.59190 | 0.71699 | 0.50539 | MACE |
| MD22 | Buckyball catcher | 0.44371 | 0.63088 | 0.48517 | AtomField |
| MD22 | Double-walled nanotube | 0.49026 | 0.56873 | 0.29862 | MACE |
| rMD17 | Aspirin | 0.46019 | 0.51670 | 0.34272 | MACE |
| rMD17 | Azobenzene | 0.25247 | 0.49232 | 0.29233 | AtomField |
| rMD17 | Benzene | 0.11507 | 0.33217 | 0.18501 | AtomField |
| rMD17 | Ethanol | 0.24282 | 0.36167 | 0.13802 | MACE |
| rMD17 | Malonaldehyde | 0.28679 | 0.44574 | 0.21044 | MACE |
| rMD17 | Naphthalene | 0.31263 | 0.47972 | 0.18717 | MACE |
| rMD17 | Paracetamol | 0.50420 | 0.56501 | 0.28726 | MACE |
| rMD17 | Salicylic acid | 0.33016 | 0.57152 | 0.30948 | MACE |
| rMD17 | Toluene | 0.30005 | 0.42603 | 0.22251 | MACE |
| rMD17 | Uracil | 0.32358 | 0.51561 | 0.19443 | MACE |

![全原子力 MAE。圆点为三种子均值，竖帽横线表示种子间范围。](force_comparison.png)

MD22 中，MACE 在 6/7 个体系和 17/21 个逐种子配对上优于 AtomField。逐体系等权计算，MACE 相对 AtomField 的力 MAE 平均降幅为 14.5%。AtomField、PaiNN、MACE 的完整耗时中位数分别为 136.6、23.5、92.8 秒。

rMD17 中，MACE 在 8/10 个体系和 23/30 个逐种子配对上优于 AtomField。逐体系等权计算，MACE 相对 AtomField 的力 MAE 平均降幅为 17.4%。AtomField、PaiNN、MACE 的完整耗时中位数分别为 102.0、23.2、91.4 秒。

MACE 各体系有 21,440–25,184 个可学习参数。选中轮次的中位数为 61，11/51 组选中预算上限的第 64 轮。结果对应已锁定的训练预算和模型宽度。

MACE 在 51/51 个种子配对中低于 PaiNN。AtomField 的三个体系均值胜例各有两个种子优于 MACE。在双壁碳纳米管上，MACE 三组实测时间为 115.1、118.4 和 285.9 秒，报告保留全部记录，数据集层面的计时比较使用中位数。

## 复算

在已安装 MACE 0.3.15 的环境中，从项目根目录运行 `python compare_mace.py`。程序逐种子核对三个模型的测试帧、预测、检查点指纹和选模记录。加 `--train` 可补跑缺少的 MACE 任务。

[逐体系汇总](summary.csv) · [逐种子结果](paired.csv) · [汇总 JSON](summary.json)
