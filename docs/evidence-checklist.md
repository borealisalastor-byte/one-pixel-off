# Evidence checklist

Every number this project states in a README, a page or an article, where it lives, and how to regenerate it. If a claim is not in this table, it is not a claim we make.

## Where each artifact comes from

| Artifact | Produced by | Path |
| --- | --- | --- |
| Single-seed audit table | `python train_demo.py --epochs 12` | `metrics.csv`, `report.html`, `training.csv` |
| Browser weights + PyTorch reference logits | same run | `trained.js`, `reference.json` |
| Multi-seed / multi-domain table | `python benchmark.py --datasets eurosat,fashion --seeds 3 --epochs 12` | `benchmark/results.md`, `benchmark/summary.csv`, `benchmark/results.csv` |
| Figure used by the article and the page | `python scripts/plot_benchmark.py` | `docs/figures/robustness.png` |
| Browser inference parity | `node check_browser.mjs` | asserts max logit drift < 2e-4 across 80 predictions |

## Claims, and the row that backs them

| Claim | Value | Source | Regenerate |
| --- | --- | --- | --- |
| Single-seed clean accuracy (EuroSAT) | 82.1% | `metrics.csv` row `Standard,clean,0` | `train_demo.py` |
| Single-seed strong-haze accuracy | 20.2% | `metrics.csv` row `Standard,haze,3` | `train_demo.py` |
| Single-seed strong-haze mean confidence | 85.6% | same row, `confidence` | `train_demo.py` |
| Single-seed strong-haze ECE | 0.654 | same row, `ece` | `train_demo.py` |
| Share of clean-correct tiles lost at strong haze | 77.4% | same row, `loss_rate` | `train_demo.py` |
| Multi-seed clean accuracy, 3 seeds | 81.5% ± 1.5 [80.2, 82.7] | `benchmark/summary.csv` `eurosat,Standard,clean,0` | `benchmark.py` |
| Multi-seed strong-haze accuracy | 17.7% ± 6.4 [16.5, 19.0] | `benchmark/summary.csv` `eurosat,Standard,haze,3` | `benchmark.py` |
| Per-seed strong-haze accuracy | 10.4 / 20.6 / 22.2% | `benchmark/results.csv`, seeds 29 / 27 / 28 | `benchmark.py` |
| Multi-seed strong-haze ECE | 0.664 | `benchmark/summary.csv` `ece_mean` | `benchmark.py` |
| Mean confidence at strong haze | 84.1% (EuroSAT), 87.1% (Fashion-MNIST) | mean of `confidence` over seeds in `benchmark/results.csv` | `benchmark.py` |
| Augmented clean accuracy | 75.4% (EuroSAT), 80.2% (Fashion) | `benchmark/summary.csv` `Augmented,clean,0` | `benchmark.py` |
| Augmented strong-haze accuracy | 65.2% (EuroSAT), 75.8% (Fashion) | `benchmark/summary.csv` `Augmented,haze,3` | `benchmark.py` |
| Clean-image cost of augmentation | −6.1 / −2.3 points | difference of the two rows above | `benchmark.py` |
| Haze gain of augmentation | +47.5 / +65.7 points | difference of the two rows above | `benchmark.py` |
| Occlusion mid-level, standard vs augmented | 53.1% vs 48.0% (−5.1) | `benchmark/summary.csv` `occlusion,2` | `benchmark.py` |
| Occlusion strong, standard vs augmented | 35.5% vs 43.4% (+7.9) | `benchmark/summary.csv` `occlusion,3` | `benchmark.py` |
| Model size | 19,546 parameters | `sum(p.numel() for p in TileCNN(10).parameters())` | `python -c` one-liner |
| Split per class | 800 / 100 / 120 | `DEFAULT_SPLIT` in `benchmark.py` | reads from code |
| Browser/PyTorch agreement | max logit error 1.5e-5 (threshold 2e-4) | `node check_browser.mjs` output | `node check_browser.mjs` |

## Numbers quoted on the demo page

The table under "Across seeds and domains" in `index.html` restates four rows of `benchmark/summary.csv`: clean and strong haze for both models on both domains. If the benchmark is re-run, that table has to be updated from the CSV by hand — it is static markup, not generated.

## Hard limits worth restating next to any citation

- Haze is `torch.lerp(image, 1, 0.2/0.4/0.6)`, not a physical scattering model.
- Segments are 32 px; the classifier is small; results are not a claim about large pretrained models.
- One split, no geographic holdout for EuroSAT.
- The current EuroSAT archive reproduces the committed single-seed numbers within 1.7 points per condition, not exactly.