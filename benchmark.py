"""Multi-dataset, multi-seed robustness benchmark built on the audit primitives.

The single-seed EuroSAT run in train_demo.py answers "does augmentation survive
haze". This script answers the harder question a reader should ask: does that
conclusion hold across seeds, across bootstrap resamples of the test tiles, and
on a second image domain. Every interval here is computed from the same
per-image outcomes the audit table reports, so the numbers stay tied to one
definition of accuracy and loss rate.

Two datasets ship here:
  * eurosat  - 27,000 RGB satellite tiles, resized to 32 px (the demo's domain);
  * fashion  - 70,000 grayscale garment photos stacked to RGB at 32 px, used as
               an out-of-domain check where haze, blur and occlusion are still
               applied by the same code path.

The EuroSAT archive used by train_demo.py lives on a host that is unreachable
from some networks, so this script accepts either layout: the published
`2750/<class>/<file>.jpg` tree or the `EuroSAT_RGB/<class>/<file>.jpg` tree.
Splits are drawn per class with the demo's seed, so the protocol matches even
when the exact tiles differ.

Examples:
    python benchmark.py --smoke
    python benchmark.py --datasets eurosat,fashion --seeds 3 --epochs 12
"""
import argparse
import csv
import io
import json
import zlib
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

import train_demo
from one_pixel_off import STRESSES, audit, audit_samples

CONDITIONS = [("clean", 0)] + [(kind, level) for kind in STRESSES for level in (1, 2, 3)]
DEFAULT_SPLIT = (800, 100, 120)  # per class: train / validation / test
DATASETS = ("eurosat", "fashion")
SIZE = train_demo.SIZE


def stack_grayscale(images, size):
    """Lift an (N, H, W) uint8 stack to RGB at `size` px so perturb() applies unchanged."""
    grid = torch.from_numpy(images).float().unsqueeze(1)/255
    grid = F.interpolate(grid, size=(size, size), mode="bilinear", align_corners=False)
    return grid.repeat(1, 3, 1, 1)


def eurosat_parts(archive, split):
    """Read either published EuroSAT layout and draw a per-class split."""
    groups = defaultdict(list)
    with ZipFile(archive) as handle:
        for name in handle.namelist():
            if name.lower().endswith(".jpg"):
                groups[Path(name).parent.name].append(name)
        if len(groups) < 10:
            raise ValueError(f"Expected at least 10 EuroSAT classes in {archive}, found {len(groups)}")
        classes = sorted(groups)[:10]
        rng = np.random.default_rng(train_demo.SEED)
        buckets = [[] for _ in range(3)]
        for label, name in enumerate(classes):
            files = sorted(groups[name])
            order = rng.permutation(len(files))
            start = 0
            for bucket, want in zip(buckets, split):
                for index in order[start:start+want]:
                    with Image.open(io.BytesIO(handle.read(files[index]))) as image:
                        pixels = np.array(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BOX))
                    bucket.append((pixels, label, Path(files[index]).name))
                start += want
    parts = []
    for label, bucket in enumerate(buckets):
        # zip(*[]) is empty, so a class with no tiles in one split used to fail
        # with "not enough values to unpack" instead of naming the class.
        if not bucket:
            raise ValueError(f"{classes[label]} has no tiles in this split; lower --split")
        images, labels, filenames = zip(*bucket)
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float()/255
        parts.append((x, torch.tensor(labels), filenames))
    return classes, parts


def fashion_parts(root, split):
    """Fashion-MNIST lifted to RGB; the split mirrors the EuroSAT protocol."""
    from torchvision.datasets import FashionMNIST

    rng = np.random.default_rng(train_demo.SEED)
    buckets = [[], [], []]
    for is_train, wanted in ((True, split[:2]), (False, split[2:])):
        dataset = FashionMNIST(root=str(root), train=is_train, download=True)
        labels = dataset.targets.numpy()
        for bucket, want in zip(buckets[:2] if is_train else buckets[2:], wanted):
            for label in range(10):
                ids = np.flatnonzero(labels == label)
                picked = ids[rng.permutation(len(ids))[:want]]
                bucket.extend((dataset.data[i].numpy(), label, f"{int(i):05d}.png") for i in picked)
    parts = []
    for bucket in buckets:
        _, labels, filenames = zip(*bucket)
        pixels = np.stack([item[0] for item in bucket]).astype(np.uint8)
        parts.append((stack_grayscale(pixels, SIZE), torch.tensor(labels), filenames))
    return list(FashionMNIST.classes), parts


def cap_per_class(parts, split):
    """Trim a split to a smaller per-class budget (smoke runs)."""
    trimmed = []
    for (x, y, files), want in zip(parts, split):
        keep = []
        for label in torch.unique(y).tolist():
            keep.extend((y == label).nonzero().flatten()[:want].tolist())
        # torch.tensor([]) defaults to a float dtype, which cannot index a
        # tensor; an empty bucket (a class with no tiles) used to raise
        # IndexError instead of staying empty.
        order = torch.tensor(sorted(keep), dtype=torch.long)
        trimmed.append((x[order], y[order], [files[i] for i in order.tolist()]))
    return trimmed


def load_dataset(name, cache, split):
    if name == "eurosat":
        archive = cache/"EuroSAT.zip"
        if not archive.exists():
            raise FileNotFoundError(f"Missing {archive}; pass --cache pointing at a EuroSAT archive")
        return eurosat_parts(archive, split)
    if name == "fashion":
        return fashion_parts(cache/"fashion", split)
    raise ValueError(f"Unknown dataset {name!r}; choose from {DATASETS}")


def score(models, loader):
    """Audit a batch of models, returning aggregate rows and per-image outcomes."""
    # Materialise once: audit() and audit_samples() each walk the loader, so a
    # generator or any single-use iterator silently produced empty samples and
    # the parity assertions below compared against nothing.
    batches = list(loader)
    rows, _ = audit(models, batches)
    samples = audit_samples(models, batches)
    for row in rows:
        key = (row["model"], row["stress"], row["level"])
        hits = samples[key]["hits"]
        clean = samples[row["model"], "clean", 0]["hits"]
        accuracy = float(hits.double().mean())
        lost, base = int((clean & ~hits).sum()), int(clean.sum())
        if abs(accuracy - row["accuracy"]) > 1e-9:
            raise AssertionError(f"accuracy drift on {row['model']} {row['stress']}{row['level']}")
        if row["loss_rate"] is not None and abs(lost/base - row["loss_rate"]) > 1e-9:
            raise AssertionError(f"loss_rate drift on {row['model']} {row['stress']}{row['level']}")
    return rows, samples


def bootstrap(hits, clean, iterations, seed):
    """Percentile intervals for accuracy and loss rate, resampling test images.

    The same resampled index is applied to the clean and stressed predictions of
    an image, so an interval on "predictions lost" stays paired rather than
    mixing two independent draws.
    """
    if iterations < 1 or len(hits) == 0:
        # An empty sample has no interval to report; resampling zero rows would
        # raise inside numpy instead of producing the "no data" answer.
        return np.array([np.nan, np.nan]), np.array([np.nan, np.nan])
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(hits), size=(iterations, len(hits)))
    accuracy = hits[index].mean(axis=1)
    lost = clean & ~hits
    base = int(clean.sum())
    rate = lost[index].sum(axis=1)/base if base else np.full(iterations, np.nan)
    return np.percentile(accuracy, [2.5, 97.5]), np.percentile(rate, [2.5, 97.5])


def run_dataset(name, cache, split, seeds, epochs, iterations, threads):
    if not seeds:
        raise ValueError("Supply at least one training seed")
    torch.set_num_threads(threads)
    classes, (train, val, test) = load_dataset(name, cache, split)
    loader = DataLoader(TensorDataset(test[0], test[1]), batch_size=128)
    records, pooled = [], defaultdict(dict)
    for seed in seeds:
        models = {}
        for mode in ("Standard", "Augmented"):
            models[mode], _ = train_demo.fit(mode, train, val, classes, epochs, seed=seed)
        rows, samples = score(models, loader)
        for row in rows:
            key = (row["model"], row["stress"], row["level"])
            pooled[row["model"]].setdefault((row["stress"], row["level"]), []).append(
                (samples[key]["hits"].numpy(), samples[row["model"], "clean", 0]["hits"].numpy()))
            records.append(dict(dataset=name, seed=seed, model=row["model"], stress=row["stress"],
                                level=row["level"], n=row["n"], accuracy=row["accuracy"],
                                loss_rate=row["loss_rate"], confidence=row["confidence"], ece=row["ece"]))
        print(f"[{name}] seed {seed} done", flush=True)
    summary = []
    for model, by_condition in pooled.items():
        for (stress, level), runs in by_condition.items():
            hits = np.concatenate([item[0] for item in runs])
            clean = np.concatenate([item[1] for item in runs])
            accuracy = np.array([item[0].mean() for item in runs])
            losses = np.array([(item[1] & ~item[0]).sum()/item[1].sum() if item[1].sum() else np.nan
                               for item in runs])
            accuracy_ci, rate_ci = bootstrap(hits, clean, iterations,
                                             zlib.crc32(f"{name}|{model}|{stress}|{level}".encode()))
            ece = [row["ece"] for row in records
                   if row["dataset"] == name and row["model"] == model
                   and row["stress"] == stress and row["level"] == level]
            summary.append(dict(dataset=name, model=model, stress=stress, level=level,
                                seeds=len(runs), n=int(hits.size),
                                accuracy_mean=float(accuracy.mean()),
                                accuracy_sd=float(accuracy.std(ddof=1)) if len(runs) > 1 else 0.0,
                                accuracy_lo=float(accuracy_ci[0]), accuracy_hi=float(accuracy_ci[1]),
                                loss_mean=float(np.nanmean(losses)), loss_lo=float(rate_ci[0]),
                                loss_hi=float(rate_ci[1]), ece_mean=float(np.mean(ece))))
    return records, summary


def pct(value):
    """Render a share, or an em dash when there is no sample behind it.

    A non-numeric value has no share to render either, and `np.isnan` raises a
    TypeError on one instead of producing the dash.
    """
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return "—"
    return "—" if np.isnan(value) else f"{value:.1%}"


def write_markdown(path, summaries, meta):
    lines = ["# Robustness benchmark: multi-seed, multi-dataset, bootstrap intervals", ""]
    lines += [f"- {key}: {value}" for key, value in meta.items()]
    lines += ["", "`Lost` is the share of clean-correct predictions that turn wrong under the listed "
              "condition. Intervals are percentile bootstrap over test images (2.5th-97.5th), pairing each "
              "stressed prediction with its clean counterpart. `±` is the spread of accuracy across training "
              "seeds, not across images.", ""]
    for name in dict.fromkeys(row["dataset"] for row in summaries):
        rows = [row for row in summaries if row["dataset"] == name]
        lines += [f"## {name}", "",
                  "| Model | Condition | Accuracy (mean ± sd over seeds) | Accuracy 95% CI | Lost | Lost 95% CI | ECE |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for row in rows:
            condition = row["stress"] if row["level"] == 0 else f"{row['stress']} {row['level']}"
            lines.append(
                f"| {row['model']} | {condition} | {row['accuracy_mean']:.3f} ± {row['accuracy_sd']:.3f} "
                f"| [{row['accuracy_lo']:.3f}, {row['accuracy_hi']:.3f}] "
                f"| {pct(row['loss_mean'])} | [{pct(row['loss_lo'])}, {pct(row['loss_hi'])}] "
                f"| {row['ece_mean']:.3f} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--split", default=",".join(str(n) for n in DEFAULT_SPLIT))
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache/one-pixel-off")
    parser.add_argument("--out", type=Path, default=Path("benchmark"))
    parser.add_argument("--smoke", action="store_true", help="tiny split, one epoch, one seed")
    args = parser.parse_args()

    # train_demo.main() already refuses a non-positive thread count; without the
    # same guard benchmark.py let torch raise "set_num_threads expects a
    # positive integer" from the middle of a run.
    if args.threads < 1:
        parser.error("--threads needs a positive count")

    # bootstrap() returns NaN intervals for iterations < 1, so a non-positive
    # --bootstrap used to produce a table of dashes instead of an error.
    if args.bootstrap < 1:
        parser.error("--bootstrap needs a positive count")

    # A non-integer --split used to escape as a raw ValueError traceback from
    # inside the generator; report it as the usage error it is.
    try:
        split = tuple(int(n) for n in args.split.split(","))
    except ValueError:
        parser.error("--split needs three comma-separated integers: train,val,test per class")
    if len(split) != 3 or min(split) < 1:
        parser.error("--split needs three positive counts: train,val,test per class")
    seeds = [train_demo.SEED + i for i in range(args.seeds)]
    if args.smoke:
        split, seeds, args.epochs, args.bootstrap = (40, 10, 12), seeds[:1], 1, 50

    if not [item.strip() for item in args.datasets.split(",") if item.strip()]:
        parser.error("--datasets needs at least one of " + ", ".join(DATASETS))

    # An unknown name used to reach load_dataset() and raise a bare ValueError
    # naming a path the user never typed; report the flag value instead.
    unknown = [name for name in (item.strip() for item in args.datasets.split(","))
               if name and name not in DATASETS]
    if unknown:
        parser.error("--datasets needs one of " + ", ".join(DATASETS)
                     + " (got " + ", ".join(unknown) + ")")

    args.out.mkdir(parents=True, exist_ok=True)
    records, summaries = [], []
    for name in [item.strip() for item in args.datasets.split(",") if item.strip()]:
        dataset_records, dataset_summary = run_dataset(name, args.cache, split, seeds,
                                                       args.epochs, args.bootstrap, args.threads)
        records += dataset_records
        summaries += dataset_summary
        (args.out/f"{name}.json").write_text(json.dumps(dataset_summary, indent=1), encoding="utf8")

    if not records:
        parser.error("no dataset produced a record; check --datasets and --cache")

    with (args.out/"results.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (args.out/"summary.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    meta = {"datasets": args.datasets, "splits per class": split, "seeds": seeds,
            "epochs": args.epochs, "bootstrap resamples": args.bootstrap,
            "torch": torch.__version__, "input size": SIZE}
    write_markdown(args.out/"results.md", summaries, meta)
    print(f"wrote {args.out/'results.md'}")


if __name__ == "__main__":
    main()