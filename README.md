# One Pixel Off

Find the images your PyTorch classifier gets right until the input changes. Pass in a model and a labeled test loader to get a CSV and an offline HTML report with the original image next to each new mistake.

[**Try the satellite demo →**](https://borealisalastor-byte.github.io/one-pixel-off/) · [Open the example report](https://borealisalastor-byte.github.io/one-pixel-off/report.html)

![A EuroSAT forest tile with and without haze, and held-out accuracy for standard and augmented training](benchmark.png)

On the tile above, adding haze makes the standard CNN relabel a forest as a sea or lake. In the demo you can change the haze strength, compare two models’ class activation maps, or drop in a satellite image of your own. All predictions run in your browser.

## Use it on your model

Install into the environment where you already run PyTorch.

```sh
python -m pip install git+https://github.com/borealisalastor-byte/one-pixel-off.git
```

```python
from one_pixel_off import audit, save_report

result = audit({"baseline": model}, test_loader)
save_report(result, "audit-output", class_names=class_names)
```

Your loader should yield batches of RGB tensors in `[0, 1]` and integer labels. Each model should return a `[batch, classes]` tensor of logits. If your network expects normalized inputs, pass your normalization function as `preprocess` and keep it out of the loader. To compare checkpoints, add the second model to the dictionary. Models stay on their original devices.

Calibration uses ten equal-width confidence bins by default; pass `ece_bins` to `audit()` to change that, and a non-positive or non-integer value is refused instead of silently producing a different number. Inputs are validated up front: `perturb()` wants a floating-point `(N, 3, H, W)` tensor and an integer level from 0 to 3, and `audit()` rejects empty batches, empty loaders and a non-integer `examples_per_case`.

Open `audit-output/report.html` to inspect paired failures. The CSV includes accuracy, mean confidence, ten-bin expected calibration error (ECE), and the fraction of originally correct predictions lost under each condition. By default the report keeps two clean-to-wrong examples per model and condition. Set `examples_per_case=0` to save metrics only.

## The satellite experiment

Two CNNs saw the same 8,000 training tiles in the same order. For each presentation of an image, the augmented model had a 50% chance of seeing synthetic haze or blur. Both networks saw occlusion for the first time at evaluation.

| Test on 1,200 held-out tiles | Standard CNN | Augmented CNN |
| --- | ---: | ---: |
| Clean | 82.1% | 75.9% |
| Strong haze | 20.2% | 69.1% |
| Strong blur | 37.8% | 61.5% |
| Strong central occlusion | 35.4% | 44.0% |

Under strong haze, the standard model averaged **85.6% confidence at 20.2% accuracy**. Augmentation helped with haze and blur, but cost 6.2 percentage points on clean images. For mild occlusion, the standard model was more accurate (77.5% versus 67.5%). [All severity levels and counts](metrics.csv)

## Beyond one seed

The table above is one training seed and one split. `benchmark.py` repeats the same protocol on three seeds and a second domain (Fashion-MNIST lifted to RGB), with 2,000-resample bootstrap intervals; `benchmark/results.md` holds the full table and `scripts/plot_benchmark.py` draws it.

Three things the single run cannot show: strong-haze accuracy on EuroSAT lands anywhere between 10.4% and 22.2% depending on the seed; Fashion-MNIST falls from 82.5% to 10.1% under the same haze; and augmentation, which recovers 47.5 points under haze, is 5.1 points *worse* than the standard model under mid-level occlusion it never saw.

The analysis is written up in [docs/haze-confidence-gap.md](docs/haze-confidence-gap.md), and every number quoted anywhere in this repository is listed with its source in [docs/evidence-checklist.md](docs/evidence-checklist.md).

Each model has three convolutional blocks, global average pooling, and a linear head. That last layer lets the browser show where the predicted class gets positive evidence. The map is 8 × 8 cells and is scaled separately for each model. It does not locate objects or establish causality.

### Reproduce the run

```sh
git clone https://github.com/borealisalastor-byte/one-pixel-off.git
cd one-pixel-off
python -m pip install .
python train_demo.py
python -m unittest test_audit
node check_browser.mjs
```

The first run downloads the pinned EuroSAT RGB archive and verifies its checksum. The script samples 800 training, 100 validation, and 120 test tiles **per class**, with split seed 27. It downsamples tiles to 32 × 32, trains for 12 epochs and retains the epoch with the best clean validation accuracy for each model. The browser check compares all ten logits against PyTorch on 80 example/condition/model combinations.

Results in the table match one image-level split and one training seed; the multi-seed benchmark in `benchmark/results.md` reports the spread over seeds. Nearby landscapes can occur in multiple splits. The haze, blur and gray-square occlusion are synthetic stress tests. The table measures performance on these conditions, with no geographic holdout or real-weather evaluation.

### Data and attribution

EuroSAT, Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth. Contains modified Copernicus Sentinel data. Example tiles were resampled, and the demo applies synthetic corruptions. [Dataset and papers](https://github.com/phelber/EuroSAT) · [EuroSAT license](EUROSAT-LICENSE.txt) · [Code license](LICENSE)
