# FoG 条件采样无法分离类别 —— 排查与修复报告

- **日期**: 2026-06-11
- **复现命令**:
  ```bash
  python conditional_sample.py --name fog_s01 --milestone 15 \
      --classifier_milestone 10 --target_class 1 --num 256 --scale 1.0
  ```
- **环境**: conda env `diffusion-ts`
- **涉及文件**: [conditional_sample.py](../conditional_sample.py)、[Models/interpretable_diffusion/gaussian_diffusion.py](../Models/interpretable_diffusion/gaussian_diffusion.py)、[Config/fog.yaml](../Config/fog.yaml)
- **前置**: 见 [fog_classifier_convergence_report.md](fog_classifier_convergence_report.md)（分类器训练，含 `classifier_t_max` 的引入）
- **数据/模型**: Daphnet FoG，LOSO 折 `fog_s01`，扩散 milestone 15 + 噪声条件分类器 milestone 10，二分类 `0=正常 / 1=冻结(FoG)`

---

## 1. 现象

用 classifier-guided 采样分别请求类别 0 和类别 1，**两个类别生成出来的样本几乎一样，且都被分类器判为类别 0**。即条件采样跑通、文件正常保存，但引导完全没有起到分离类别的作用。

`main.py` 本身没有 classifier-guided 类别条件采样入口（`--sample 1` 只做 infill/forecast），所以采样通过独立脚本 [conditional_sample.py](../conditional_sample.py) 调用 `trainer.sample(..., cond_fn=...)` 完成。

## 2. 排查方法

用训练好的分类器对生成样本回测（在干净档 `t=0` 及加噪档 `t=100/300` 评估），并与真实数据、无条件生成对比。诊断脚本均为临时文件，已删除。

### 2.1 分类器本身有判别力（真实留出数据）

| 噪声档 `t` | 判为类1比例 | 冻结召回 | 特异度 |
|---|---|---|---|
| 0 | 0.740 | 0.989 | 0.285 |
| 100 | 0.597 | 0.835 | 0.427 |
| 300 | 0.566 | 0.733 | 0.451 |

→ 分类器在真实数据上能区分两类，**不是分类器失效**。

### 2.2 条件采样结果（坏）

| 请求类别 | scale | 判为类1比例（t=0） |
|---|---|---|
| 0 | 1.0 | 0.000 |
| 1 | 1.0 | 0.000 |
| 1 | 30.0 | 0.000（t=300 仅 0.078）|

→ 无论请求哪个类别、scale 拉到多大，几乎全部坍缩到类别 0；加大 scale 基本无杠杆。

### 2.3 无条件生成质量没问题（关键转折）

去掉 `cond_fn`，纯无条件采样 256 条，与真实训练池对比（均在模型空间 `[-1,1]`）：

| 指标 | 无条件生成 | 真实数据 |
|---|---|---|
| 全局 mean / std | -0.083 / 0.282 | -0.084 / 0.282 |
| 逐通道 mean/std | 与真实几乎一致 | — |
| 饱和值 \|x\|>0.99 占比 | 0.000 | 0.000 |
| 分类器判为类1比例 (t=0) | **0.527** | 0.491 |

→ 扩散模型生成分布与真实高度吻合、无塌缩，分类器对无条件样本给出**均衡的 ~53%** 类1。**问题不在扩散模型，也不是分类器在生成数据上饱和。**

### 2.4 矛盾点定位

对比 2.2 与 2.3：无条件 → 53% 类1；一旦加上"朝类1"的引导反而 → 0% 类1。**加入任意引导都把样本推向类别 0**。检查条件样本分布显示其 mean/std 正常（未塌缩），但分类器对它们的平均 softmax 高达 `[1.00, 0.00]` —— 被推到了分类器极度自信为类0的区域。

## 3. 根因

采样走 DDIM 条件路径（`Config/fog.yaml` 中 `sampling_timesteps=200 < 1000` → `generate_mts` 选 `fast_sample_cond` / `condition_score`），引导时间步覆盖整个 `[0, 999]`。

而分类器**只在 `t ∈ [0, classifier_t_max=500)` 上训练过**（见前置报告）。在 `t ≥ 500` 处分类器是未训练状态，回传的是无意义梯度；这些垃圾梯度沿采样轨迹累积，把所有目标类别都推到了同一个（类0）吸引子。

> 这正是前置报告 §8 预留的隐患：*"若分类器引导在采样时也作用于高噪声步，可把 `classifier_t_max` 调大或设 null"*。当前分类器是按 `t_max=500` 训练的，因此引导也必须限制在该范围内。

## 4. 修复

在 [conditional_sample.py](../conditional_sample.py) 的 `cond_fn` 中对引导做 **t-gate**：仅在 `t < t_max` 时施加梯度，其余置零。`t_max` 默认读取 `config.solver.classifier_t_max`（500），可用 `--t_max` 覆盖。

```python
t_max = args.t_max if args.t_max is not None else config['solver'].get('classifier_t_max', 500)

def cond_fn(x, t, **kwargs):
    # scale * grad_x log p(y=target_class | x_t, t)，t >= t_max 处置零
    gate = (t < t_max).float().view(-1, *([1] * (x.dim() - 1)))
    with torch.enable_grad():
        x_in = x.detach().requires_grad_(True)
        log_p = F.log_softmax(classifier(x_in, t), dim=-1)
        grad = torch.autograd.grad(log_p[:, target_class].sum(), x_in)[0]
    return scale * gate * grad
```

同时把默认 `--scale` 由 1.0 改为 **5.0**（1.0 分离偏弱），并新增 `--t_max` 参数。

## 5. 验证

t-gate 后引导恢复正确且单调（无条件基线 = 0.53 判为类1）：

| 请求类别 | scale 1.0 | scale 5.0 |
|---|---|---|
| 0 | 0.438 | **0.188** |
| 1 | 0.750 | **0.781** |

经修复脚本完整生成各 256 条（`--scale 5.0`）后回测（`t=0`）：

| 请求类别 | 判为类1比例 | 含义 |
|---|---|---|
| 0 | 0.172 | 82.8% 生成为类0 ✓ |
| 1 | 0.891 | 89.1% 生成为类1 ✓ |

生成分布的 mean/std 仍与真实一致，未偏离流形。

## 6. 使用方式

```bash
conda activate diffusion-ts
# 类别 0 = 正常行走
python conditional_sample.py --name fog_s01 --milestone 15 \
    --classifier_milestone 10 --target_class 0 --num 256 --scale 5.0
# 类别 1 = 冻结(FoG)
python conditional_sample.py --name fog_s01 --milestone 15 \
    --classifier_milestone 10 --target_class 1 --num 256 --scale 5.0
```

输出（已反归一化到传感器量纲）：
`OUTPUT/fog_s01/cond_class{0,1}_fog_s01_m15.npy`，形状 `(256, 256, 9)`。

## 7. 注意事项与后续可选项

- **`conda run ... python -c` 不支持参数含换行**（本机报 `NotImplementedError`）；诊断脚本须写成 `.py` 文件再运行。`python conditional_sample.py ...` 不受影响。
- **`model_kwargs` 不能为 `None`**：条件路径内部 `cond_fn(x=x, t=t, **model_kwargs)`，脚本里传 `model_kwargs={}`。
- 分离度可通过加大 `--scale`（如 8~10）进一步提升，但过大可能偏离真实分布，建议同时回测生成样本的 mean/std。
- 若希望在高噪声步也能引导，需用覆盖全 `t` 范围重训的分类器（`classifier_t_max=null`），再相应放开 `--t_max`。
- 备选更强引导路径：把 `sampling_timesteps` 设为 `timesteps`（关闭 DDIM）走 1000 步 `sample_cond` / `condition_mean`，引导更强但更慢。
- 其他 LOSO 折（`fog_s02` …）同理，替换 `--name` 与对应 milestone 即可。
> **2026-07-15 审计说明：** 本文记录的是修复前的探索性结果。旧版
> `conditional_sample.py` 未将 `--name` 对应的 LOSO 被试写入数据配置，
> 因而 `fog_s02`–`fog_s10` 采样可能误用 S01 的缩放器；这些旧生成数组不得
> 用作确认性 TSTR/TATR 结论。修复版要求显式/可校验的 `test_subject`，并为
> 每个数组写出 checkpoint、配置、seed、guidance 和哈希元数据。

