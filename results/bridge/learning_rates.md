# 共同学习率的敏感性检查

三个学习率取自前一轮扫描。在种子 43 下分别匹配初始参数、批次顺序和 200 轮预算，以下是各次运行在 16 个验证分子上的最低 MAE（eV/分子）。本表只评价验证集。

| Adam 学习率 | 完整场（最佳轮数） | 中心重建（最佳轮数） |
|---:|---:|---:|
| 0.0003 | [0.8318（198）](lr_check/full_lr0.0003/history.json) | [0.8953（200）](lr_check/center_gaussian_lr0.0003/history.json) |
| 0.001 | [0.7716（200）](lr_check/full_lr0.001/history.json) | [0.8613（198）](lr_check/center_gaussian_lr0.001/history.json) |
| 0.003 | [0.2643（193）](full_seed43/history.json) | [0.3111（200）](center_gaussian_seed43/history.json) |

在这三档中，完整版的最佳学习率是 0.003，中心重建版的是 0.003。该检查只覆盖种子 43。

从项目根目录复现另外四次训练：

```bash
for lr in 0.0003 0.001; do
  for mode in full center_gaussian; do
    python tuning.py --model field --interlayer "$mode" --seed 43 --lr "$lr" \
      --epochs 200 --patience 0 --output-dir results/bridge/lr_check --name "${mode}_lr${lr}"
  done
done
```
