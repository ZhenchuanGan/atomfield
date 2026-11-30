# 阿司匹林冻结 AtomField 截断实验

rMD17 阿司匹林沿用 FreeCG 本地的训练、验证和测试索引。骨干为种子 43 的两层十六通道初始场，场参数固定，能量用原来的多尺度混合读出，力取总能量对坐标的负梯度。每个截断均用于半径图和余弦边权。主指标为全部原子笛卡尔力分量 MAE（eV/Å），能量按每个构型的分子总能量 MAE（eV）报告。

## 与论文规模 FreeCG 的逐构型比较

两种方法使用相同的 950 个训练构型和 50 个验证构型。下表用 FreeCG 加载器的同一组标签重新计算 MAE。FreeCG 使用本地 9 层、256 通道、5 Å 模型在第 2161 轮保存的检查点。两组 AtomField 共用 4 Å 冻结场，在双精度下计算场及其坐标导数，分别用训练集拟合 1,368 个混合读出系数。两档力权重各自在验证集上选岭系数。

| 方法 | 验证力 MAE（eV/Å） | 验证能量 MAE（eV/分子） |
|---|---:|---:|
| AtomField，16 通道，原力权重 | 0.078886 | 0.025625 |
| AtomField，16 通道，10 倍力权重 | 0.066701 | 0.023795 |
| FreeCG，9 层，256 通道 | 0.005043 | 0.001525 |

验证集联合选中了 10 倍力权重。FreeCG 在 50/50 个构型上力 MAE 更低，在 49/50 个构型上能量绝对误差更低。这个 AtomField 的训练力 MAE 为 0.066826 eV/Å。即使直接用全部 50 帧的参考力求最佳读出，4 Å 双精度力特征矩阵的最低 MAE 仍为 **0.032812 eV/Å**。对同一组系数用原始高斯算子直接求能量梯度，两种算法的 MAE 相差约 1.2×10⁻¹⁰ eV/Å。诊断使用了验证标签，适用范围是这组冻结场与混合读出的线性组合。99,000 帧正式测试上的宽模型对比尚待完成。[逐构型同标签比较](../atomfield_varpro/channels16/cpu_cache_fp64/seed43/cutoff4/validation_vs_freecg.json) · [拟合和锁定结果](../atomfield_varpro/channels16/cpu_cache_fp64/seed43/cutoff4/fit.json) · [最佳读出诊断](../atomfield_varpro/channels16/cpu_cache_fp64/seed43/cutoff4/force_span_audit.json)

### 加宽能带来多少改善

固定种子 43，在同样的 64 个训练构型上分别拟合 16 和 32 通道模型。两者共用 25 帧选择岭系数与力权重，再在余下 25 帧上直接求能量和力。两种宽度均选中 10 倍力权重。16→32 通道时，留出力 MAE 从 **0.110145** 降到 **0.103146 eV/Å**，改善 **6.35%**，25 个构型中有 20 个改善。分子能量 MAE 从 **0.039659** 变为 **0.040118 eV**。本项小试只改变通道宽度及随之变化的读出维数，不能给出 950 帧训练时的 32 通道误差。这批留出构型独立于本项读出选模，也来自此前用于探索的 50 帧验证集。[16 通道小试](../atomfield_varpro/channels16/cached_fp64_cpu/seed43/cutoff4/pilot64/fit.json) · [32 通道小试](../atomfield_varpro/channels32/cached_fp64_cpu/seed43/cutoff4/pilot64/fit.json)

在项目根目录运行下面两条命令，可分别复算双精度 16 通道结果，或启动正式 950/50 的 32 通道实验。两者均使用 CPU。对照旧的 256/32/64 时间划分时，应使用对应的 3 层、64 通道 FreeCG 记录。那一协议的 17 个体系、51 个种子配对上，多尺度 AtomField 的测试力误差均更低。[旧测试逐种子结果](../../../../multiscale_four_way/paired.csv)

```bash
./freecg_study/run_aspirin_fp64_cpu_features.sh 6
./freecg_study/run_aspirin_fp64_width.sh --channels 32 --full --seed 43 --workers 6
```

要检验学习场本身是否有帮助，可从已锁定的 16 通道、10 倍力权重检查点开始，固定截断、读出形式和训练划分。下面的命令做一次全训练集 Adam 场参数更新，随后从同一批 950 个构型重新拟合全部读出系数。保留步骤零作为对照，两者用相同的联合验证指标选择，默认学习率 0.003。已验证单帧场参数梯度及小样本的更新、重新拟合和续跑。尚无该配置完成一次正式场更新后的验证指标。

```bash
./freecg_study/run_aspirin_fp64_learn.sh --workers 6 --steps 1
```

## 单精度场在正式训练规模的验证

950 个构型拟合权重，另 50 个构型选择岭系数和比较候选。中心化参数、训练标签尺度、列范数和 SVD 都通过训练数据计算。表中预测经过部署模型直接求导。

| 截断 | 相对力损失权重 | 验证力 MAE | 验证能量 MAE |
|---|---:|---:|---:|
| 3 Å | 1 | 0.102120 | 0.036796 |
| 4 Å | 1 | 0.089990 | 0.029742 |
| 4 Å | 10 | 0.073725 | 0.031801 |
| 4 Å | 仅力 | 0.084871 | 0.064078 |

4 Å、10 倍力权重改善验证力误差，原始权重的能量误差较低。仅力候选仍用训练能量均值校准分子截距，三种权重共用原岭系数网格及验证选择指标。此表属于验证结果。固定模型后可单独评估余下 99,000 个构型。

[3 Å 权重与指标](full_3A.json) · [4 Å 原始权重与指标](full_4A.json) · [4 Å 损失权重对照及各组系数](full_4A_weight_scan.json)

## 冻结特征的表征上限诊断

直接拟合 50 个验证构型的 3,150 个参考力分量，通过线性规划求冻结特征的最低力 MAE。再把相同的权重传回部署模型计算梯度。两个截断的特征矩阵均有 1,368 个独立列。验证标签只用于该项诊断，独立锁定的预测模型使用训练拟合的系数。

| 截断 | 特征矩阵的最低力 MAE | 相同系数在部署模型中的力 MAE |
|---|---:|---:|
| 3 Å | 0.040453 | 0.056508 |
| 4 Å | 0.036367 | 0.046907 |

力特征由 FP32 场算子产生，拟合与优化采用 FP64。数值条件影响列矩阵乘积与直接求整个加权能量梯度的一致程度。新提取路径通过对坐标方向求导构建力特征，与旧的逐读出特征求导计算同一数学量。3 Å、4 Å 各抽验一个训练构型时，两种计算的矩阵相对 Frobenius 差均小于 4×10⁻⁷；这一差异仍可改变病态矩阵下的拟合结果。3 Å 新通路的实际验证力 MAE 为 0.102120，旧归档为 0.102805。本次截断对照对两档截断使用相同的新提取路径。

[3 Å 诊断与诊断用权重](oracle_3A.json) · [4 Å 诊断与诊断用权重](oracle_4A.json)

## 小样本截断对照

从正式训练索引随机选同一批 64 帧；将原验证集打乱后取 25 帧选岭系数，另 25 帧评估部署预测。源行号与逐帧力误差见原始文件。5 Å 是查看 3 Å、4 Å 结果后增加的探索候选。

| 截断 | 评估集力 MAE | 评估集能量 MAE |
|---|---:|---:|
| 3 Å | 0.173100 | 0.047722 |
| 4 Å | 0.121926 | 0.050885 |
| 5 Å | 0.131187 | 0.052464 |

[试验样本及原始指标](pilot.json)

## 复算

在项目根目录执行下列命令。设置设备后，默认验证回放会核对源数据、划分、检查点和存档 MAE；追加 `--test` 启动 99,000 帧的完整测试。

```bash
cd ~/code/atom_field_gnn
study=results/freecg_paper/rMD17/aspirin/cutoff_study_seed43
py=~/miniconda3/envs/yolov5/bin/python
export CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" "$study/evaluate_locked.py" --cutoff 4 --force-weight 10
"$py" "$study/evaluate_locked.py" --cutoff 4 --force-weight 10 --test
```

如需重新提取特征与拟合系数，可指定另外的输出目录。小样本命令接受 3、4 或 5 Å。

```bash
"$py" "$study/reproduce.py" --cutoff 4 --out /tmp/aspirin_refit4.json --cache /tmp/aspirin_features4.npz
"$py" "$study/weight_scan.py" /tmp/aspirin_features4.npz --out /tmp/aspirin_readout_weights.json
"$py" "$study/reproduce.py" --pilot --cutoff 5 --out /tmp/aspirin_pilot5.json
```
