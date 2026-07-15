# FoG 分类器训练不收敛 —— 排查与修复报告

- **日期**: 2026-06-11
- **复现命令**: `python train_classifier.py --name fog_s01 --config_file Config/fog.yaml --milestone 10 --test_subject 01`
- **环境**: conda env `diffusion-ts`
- **涉及文件**: [engine/solver.py](../engine/solver.py)、[Config/fog.yaml](../Config/fog.yaml)
- **数据**: Daphnet FoG，留一被试（LOSO），窗口 `(N, 256, 9)` + 标注列，二分类 `0=正常 / 1=冻结(FoG)`

---

## 1. 现象

分类器训练 loss 长时间停在 `≈0.69 (= ln 2)` 附近不下降，留出被试上无法识别冻结事件，表现为"不收敛"。

## 2. 排查方法

通过一系列插桩诊断脚本（已删除）逐步隔离原因，关键观测如下。

### 2.1 类别分布（留出 01 后的训练池）

| 类别 | 数量 |
|---|---|
| 0 正常 | 13562 |
| 1 冻结 | 2267 |

不均衡比约 **6:1**。

### 2.2 原始训练行为（无权重交叉熵，全 `t` 范围）

```
step   50 loss 0.4055 acc 0.859 pred_pos 0.000 true_pos 0.141
step  300 loss 0.3738 acc 0.875 pred_pos 0.000 true_pos 0.125
step  600 loss 0.3487 acc 0.891 pred_pos 0.000 true_pos 0.109
```

- `pred_pos = 0.000` 全程不变 —— 分类器对**每个**样本都预测"正常"。
- 准确率 `≈0.86` 恰好等于"永远预测多数类"的分数。
- 按噪声档位拆分 loss 完全持平（`t∈[0,50)`→0.4646，`t∈[500,1000)`→0.4715），说明输出与输入**无关**，是常数预测器。

→ 不是优化没收敛，而是**立刻收敛到退化解**。

### 2.3 架构本身没问题（单 batch 过拟合测试）

干净输入（`t=0`）、`lr=5e-4`、单一固定 batch：

```
step 200 loss 0.1992 acc 0.938
step 700 loss 0.0011 acc 1.000
```

模型能在 200 步内过拟合到 100%，证明**梯度通路与网络结构无缺陷**。

### 2.4 噪声范围是关键（全数据 + 类别加权）

| 噪声范围 `t` | 结果（冻结召回率） |
|---|---|
| `t=0`（干净） | **能学**，→ 0.88 |
| `t∈[0,200)` | 能学，较慢 → 0.72 |
| `t∈[0,1000)`（原代码） | **坍缩**，→ 0，loss 回到 ln 2 |

高 `t` 时前向加噪后的输入≈纯高斯噪声，标签不可恢复；在整个 `[0,1000)` 上均匀采样，等于强迫模型学习"噪声→标签"的不可能映射，矛盾梯度淹没了有效信号。

### 2.5 学习率过高

全 `t` 范围、加权 + 梯度裁剪：

- `lr=5e-4`：仍坍缩，召回 → 0。
- `lr=1e-4`：召回回升到 ~0.63 并持续上升（虽慢且有抖动）。

注：扩散主训练循环本就有 `clip_grad_norm_(…, 1.0)`，而分类器循环原先**没有**。

## 3. 根因

三个叠加因素：

1. **类别不均衡（~6:1）** —— 无权重交叉熵让模型直接坍缩到多数类。
2. **在全噪声范围 `t∈[0,1000)` 上训练** —— 高噪声样本无标签信息，矛盾梯度阻止收敛。
3. **分类器学习率 5e-4 偏高 + 无梯度裁剪** —— 即便加了权重也会反复坍缩。

## 4. 修复

全部在 [engine/solver.py](../engine/solver.py) 的 `train_classfier` / `forward_sample` / 新增 `eval_classifier`，参数在 [Config/fog.yaml](../Config/fog.yaml) `solver` 段。

| # | 修复 | 说明 |
|---|---|---|
| 1 | **类别反频率加权交叉熵** | 从 `dataset.labels` 计算权重（本例 `[0.58, 3.49]`）传入 `F.cross_entropy` |
| 2 | **学习率 5e-4 → 1e-4** | 可配置 `solver.classifier_lr` |
| 3 | **加入 `clip_grad_norm_(…, 1.0)`** | 与扩散循环一致 |
| 4 | **可配置噪声上限 `classifier_t_max`（默认 500）** | `forward_sample(x, t_max=...)`，避免纯噪声样本干扰；设为 `null` 恢复全范围 |
| 5 | **留出被试上的验证监控 `eval_classifier`** | 每 `classifier_eval_cycle`（默认 500）步评估，报告**冻结召回率 / 特异度 / 平衡准确率**而非会被多数类误导的整体准确率；无正样本的折（如被试 04、10）自动跳过 |
| 6 | **分类器独立步数 `classifier_max_epochs`** | 分类器不再与扩散共用 `max_epochs`；未设时回退到 `max_epochs` |

### 新增配置（`Config/fog.yaml` → `solver`）

```yaml
classifier_lr: 1.0e-4         # 5e-4 collapses the classifier to the majority class
classifier_t_max: 500         # sample diffusion t in [0, t_max); null = full range
classifier_eval_cycle: 500    # eval held-out FoG recall / balanced acc every N steps
classifier_max_epochs: 10000  # classifier-only step budget; null = reuse max_epochs
```

## 5. 验证

短程烟雾测试（`max_epochs=1100`，留出 01）：

```
classifier eval @ step 500:  fog_recall 0.710 specificity 0.467 bal_acc 0.589 (pos 176, neg 1715)
classifier eval @ step 1000: fog_recall 0.466 specificity 0.711 bal_acc 0.589 (pos 176, neg 1715)
```

平衡准确率 ~0.59（>0.5 随机基线），且能真正预测冻结类 —— 与修复前固定 0.5 的坍缩状态形成对比。完整 15000 步训练下应进一步提升。

## 6. 重新训练

```bash
conda activate diffusion-ts
python train_classifier.py --name fog_s01 --config_file Config/fog.yaml --milestone 10 --test_subject 01
```

日志会打印类别权重、每 500 步的留出被试冻结召回率 / 平衡准确率（启用 `--tensorboard` 时同时写入 `val/fog_recall`、`val/bal_acc`）。

## 7. Checkpoint 保存路径

**问题**：原路径为 `<results_folder>_<seq_length>`（如 `Checkpoints_fog_256`），所有实验共享。
- 相同数据集不同 `--name`（如不同 LOSO 折）的扩散模型都写 `checkpoint-N.pt`，**相互覆盖** —— 留下的只是最后一次训练的被试。

**修复**（[engine/solver.py](../engine/solver.py) `__init__`）：把实验名折进路径 ——
`<results_folder>_<seq_length>/<name>/`。

| 场景 | 路径 | 是否冲突 |
|---|---|---|
| 同数据集，name=`fog_s01` 扩散 | `Checkpoints_fog_256/fog_s01/checkpoint-N.pt` | — |
| 同数据集，name=`fog_s02` 扩散 | `Checkpoints_fog_256/fog_s02/checkpoint-N.pt` | 不覆盖 ✓（需求 1）|
| name=`fog_s01` 分类器 | `Checkpoints_fog_256/fog_s01/ckpt_classfier-N.pt` | 不覆盖扩散 ✓（需求 2，前缀区分）|

> **迁移提示**：旧 checkpoint 在 `Checkpoints_fog_256/checkpoint-*.pt`（无 name 子目录）。改动后 `train_classifier.py --name fog_s01 --milestone 10` 会到 `Checkpoints_fog_256/fog_s01/` 查找。需按被试重新训练扩散模型，或把旧 checkpoint 手动移入对应 `<name>/` 子目录。

## 8. 后续可选项

- 若分类器引导在采样时也作用于高噪声步，可把 `classifier_t_max` 调大或设 `null`，并相应延长训练步数。
- 可考虑改用 `WeightedRandomSampler` 做均衡采样替代/叠加损失加权。
- 可加入早停：以留出被试**平衡准确率**为准则选择最佳 milestone。

