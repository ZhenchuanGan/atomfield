# 1000 轮训练预算对照

固定新上限 1000 轮。复用原三键图 AtomField 网络、每个原子四通道、两层场交互与线性原子能量读出，并分别使用共享固定输入宽度 0.6 Å 或固定异宽 0.36、0.50、0.72、1.00 Å。沿用原固定划分、种子 43/44/45、批大小 8、Adam 学习率 0.003 和训练集归一化的相对能量、全笛卡尔力分量以及扭矩损失。每次从与原实验相同的随机初始化开始，使用新建的一个 Adam 连续跑满 1000 轮。复核前 200 轮的批次顺序和验证轨迹，并用原验证选模指标在 1000 轮中选择权重，六个权重全部锁定后进行测试评估。

运行命令（从项目根目录执行）。共享模型用 CPU，异宽模型的种子 43 和 45 用 cuda:0，44 用 cuda:1。评估前检查全部六组的训练日志、批次序列、原 200 轮最优轮次及逐轮验证指标；逐角重放使用 CPU 双精度。

```bash
for seed in 43 44 45; do
    python long_torsion_training.py --width shared --seed "$seed" --device cpu
done
python long_torsion_training.py --width distinct --seed 43 --device cuda:0
python long_torsion_training.py --width distinct --seed 44 --device cuda:1
python long_torsion_training.py --width distinct --seed 45 --device cuda:0
python long_torsion_training.py --evaluate
```
