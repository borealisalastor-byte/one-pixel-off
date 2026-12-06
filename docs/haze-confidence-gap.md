# Why a standard CNN is 85.6% confident and 20.2% correct under haze

A EuroSAT tile of forest, washed toward white, comes back labelled *SeaLake* at 85.6% confidence. The model is not uncertain and wrong; it is certain and wrong, and the same happens to four out of five tiles it used to classify correctly. This post takes that single number apart: what creates the gap, which parts of it replicate, and what a practitioner should change because of it.

All numbers below come from the code in this repository and can be regenerated with the commands in the last section.

## 1. The observation

The demo trains two identical CNNs on 8,000 EuroSAT tiles: one sees clean images, the other sees each image with a 50% chance of synthetic haze or blur. Both are then evaluated on 1,200 held-out tiles under the same corruptions, which neither saw at evaluation time in the haze case.

The committed single-seed run (`metrics.csv`) records:

| Condition | Accuracy | Mean confidence | ECE (10 bins) |
| --- | ---: | ---: | ---: |
| Clean | 82.1% | 77.6% | 0.056 |
| Strong haze (level 3) | **20.2%** | **85.6%** | **0.654** |

Accuracy falls by 62 points; confidence **rises** by 8. The calibration error of the haze run (0.654) is an order of magnitude worse than on clean data. Of the tiles the model originally classified correctly, 77.4% flip to a wrong label — it does not abstain, it substitutes.

## 2. What haze actually does to the input

Haze here is a linear interpolation toward white:

```python
torch.lerp(images, torch.ones_like(images), 0.6)   # level 3
```

This is a global affine shift in pixel space: `x → 0.4x + 0.6`. Three consequences matter.

**The signal does not disappear, only compresses.** Spatial structure — edges, field boundaries, road patterns — survives; the dynamic range does not. The model still receives a coherent image, so its intermediate features still fire. What changes is which class prototype those features are closest to: low-contrast, desaturated texture is over-represented in classes like *SeaLake*, *River* and *Highway* in the training set. The prediction moves to a neighbouring prototype rather than to noise.

**Batch-normalisation statistics are stale.** Running means and variances were estimated on clean inputs. Shifting every channel by `+0.6` pushes activations off those statistics; the network does not saturate, but its logits are computed in a regime it was never fitted to.

**Nothing in the loss penalises overconfidence off-distribution.** Cross-entropy on clean data pushes apart the logit of the correct class and the rest. It never constrains the *scale* of those logits under a shifted input. Softmax confidence is a monotone function of the logit gap, and that gap is a learned statistic of the training distribution — it has no reason to shrink when the input changes.

That is the whole mechanism: the model is answering a different question ("which training prototype does this washed-out texture resemble?") with the same sharpness it learned for the original question.

## 3. Does it replicate, or is it one seed?

The single run above used one seed. The benchmark re-runs the same protocol on three seeds (27, 28, 29) and adds a second, non-satellite domain: Fashion-MNIST, upsampled to 32 px and stacked to RGB so the corruption code applies unchanged.

Accuracy is the mean over seeds; intervals are 95% percentile bootstrap over the 1,200 test tiles, computed from the same per-image outcomes as the audit table.

| Domain | Training | Clean | Strong haze | Lost under haze |
| --- | --- | ---: | ---: | ---: |
| EuroSAT | Standard | 81.5% ± 1.5<br>[80.2, 82.7] | **17.7%** ± 6.4<br>[16.5, 19.0] | 80.1% [78.2, 82.0] |
| EuroSAT | Augmented | 75.4% ± 1.0<br>[74.0, 76.9] | 65.2% ± 4.1<br>[63.6, 66.8] | 19.7% [18.0, 21.2] |
| Fashion-MNIST | Standard | 82.5% ± 0.4<br>[81.3, 83.7] | **10.1%** ± 0.0<br>[9.1, 11.1] | 88.4% [86.6, 90.1] |
| Fashion-MNIST | Augmented | 80.2% ± 0.7<br>[78.9, 81.5] | 75.8% ± 1.0<br>[74.4, 77.1] | 9.7% [8.7, 10.8] |

![Accuracy across corruption severities, three seeds, bootstrap intervals](figures/robustness.png)

Three things the single number hid:

1. **The effect is larger in the second domain, not smaller.** Fashion-MNIST falls from 82.5% to 10.1% under the same haze, with ECE 0.771. The phenomenon is not a quirk of satellite statistics.
2. **The seeds disagree badly at strong haze.** EuroSAT lands on 10.4%, 20.6% and 22.2% (mean 17.7%, sd 6.4%). A single-seed claim about the size of this collapse can be off by seven points, which is why the table reports both seed spread and intervals.
3. **Calibration collapses, not just accuracy.** ECE goes 0.041 → 0.664 for the standard model on EuroSAT, and 0.028 → 0.771 on Fashion-MNIST. Mean confidence stays in the mid-80s (84.1% on EuroSAT, 87.1% on Fashion-MNIST) while accuracy sits at 17.7% and 10.1%.

## 4. What augmentation buys and what it costs

Augmented training covers exactly the transformation family used at test time: the same `lerp` function at levels 1–3, applied with probability 0.5. Under that mismatch-free condition it is close to a cure — 17.7% → 65.2% on EuroSAT, 10.1% → 75.8% on Fashion-MNIST — and calibration recovers to ECE 0.117 and 0.117.

It is not free, and this is where a benchmark table earns its keep:

- **Clean accuracy drops.** 81.5% → 75.4% on EuroSAT (−6.1 points) and 82.5% → 80.2% on Fashion-MNIST (−2.3). The model spends capacity on a transformation it may never see in deployment.
- **It only transfers inside the family it was trained on.** Occlusion was unseen by both models. At EuroSAT's mid level the augmented model is **5.1 points worse** than the standard one (48.0% vs 53.1%); at the strongest level it gains only 7.9 points (43.4% vs 35.5%), versus 47.5 points under strong haze. Training on one corruption buys robustness to that corruption, not robustness as such.

## 5. What to do differently

1. **Stop reading max softmax as a confidence signal under shift.** A model at 87% mean confidence and 17.7% accuracy is not "fairly sure"; it is miscalibrated by 0.66 ECE. Report ECE per condition, not once on clean data.
2. **Evaluate in pairs.** A corruption average hides the mechanism. Pairing each stressed prediction with its clean counterpart (the `lost` column: 80.1% of clean-correct tiles break) says whether a model is degrading gracefully or swapping labels confidently.
3. **Report seed and sampling uncertainty.** The 95% interval on strong-haze accuracy is [16.5, 19.0] while seed spread is ±6.4 — both are larger than most claims people make from a single run.
4. **Match augmentation to the deployment corruption family, and measure its clean-side cost.** If the target is occlusion, haze augmentation is close to irrelevant, and can even hurt at intermediate severity.
5. **If you need an uncertainty estimate, calibrate it.** Temperature scaling on a held-out set, then measure ECE under each corruption; the raw softmax is measuring in-distribution logit gaps, not evidence.

## 6. Reproduce

```sh
python -m pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu

# single seed, regenerates metrics.csv, report.html and the browser weights
python train_demo.py --epochs 12

# three seeds, two domains, 2,000-resample bootstrap intervals
python benchmark.py --datasets eurosat,fashion --seeds 3 --epochs 12

# the figure above
python scripts/plot_benchmark.py
```

Data: EuroSAT RGB (27,000 tiles, the archive published with the dataset) and Fashion-MNIST via `torchvision`. This repository's copy of EuroSAT comes from the public dataset archive; the archive layout is detected automatically and the split is drawn per class with the demo's seed.

## 7. Limitations

Written down because they bound every claim above.

- **32 px inputs and a 19,546-parameter CNN.** The effect is reported in the literature on much larger models, but the magnitudes here belong to this small setup.
- **One corruption parameterisation.** `lerp`-to-white is a crude haze model; real atmospheric scattering is depth-dependent and chromatic. Results may not transfer to physical haze.
- **A single split, no geographic holdout.** EuroSAT tiles are geographically clustered; a spatial holdout would give a fairer clean baseline.
- **The archive is not byte-identical to the committed run.** Seed 27 on the current archive reproduces `metrics.csv` within 1.7 points on every condition tested (clean 0.821 → 0.819, strong haze 0.202 → 0.206), so the protocol is unchanged — but the tiles are not provably the same set.

## 8. Related work

The two ideas this post leans on are well established: that modern networks are badly calibrated (Guo et al., *On Calibration of Modern Neural Networks*, 2017) and that corruption robustness has to be measured under controlled perturbations rather than assumed from clean accuracy (Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, 2019; see also Ovadia et al., *Can You Trust Your Model's Uncertainty?*, 2019). Datasets: EuroSAT (Helber et al., 2019), Fashion-MNIST (Xiao et al., 2017).

## 中文摘要

标准 CNN 在强雾霾扰动下把 82.1% 的干净准确率掉到 20.2%，同时平均置信度从 77.6% **升到** 85.6%，校准误差 ECE 从 0.056 恶化到 0.654。原因不是模型"看不清"，而是：雾霾在这里是把像素向白色的线性插值（`x → 0.4x + 0.6`），空间结构还在，动态范围被压缩，特征因此偏向了训练集中低对比度的类别原型；BatchNorm 统计量在分布偏移下失效；交叉熵只约束训练分布上的 logit 间隔，从不惩罚偏移输入下的过度自信。

三个种子的复现给出同一结论：EuroSAT 17.7% [16.5, 19.0]，Fashion-MNIST 10.1% [9.1, 11.1]，ECE 分别为 0.664 和 0.771。用同一变换族做数据增强可以把强雾霾下的准确率拉回 65.2% / 75.8%，代价是干净集掉 6.1 / 2.3 个百分点；而对没训练过的遮挡，中档强度反而比标准模型差 5.1 个百分点——增强买到的只是它训练过的那一族扰动。