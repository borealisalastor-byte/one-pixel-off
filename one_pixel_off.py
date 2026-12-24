"""Paired corruption tests for ordinary PyTorch RGB classifiers."""
import base64
import csv
import html
import io
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

STRESSES = ("haze", "blur", "occlusion")


def perturb(images, kind, level):
    """Accept NCHW RGB tensors in [0, 1]. Strengths are integers from 0 to 3."""
    if images.ndim != 4 or images.size(1) != 3 or not images.is_floating_point():
        raise ValueError("Expected floating-point images shaped (N, 3, H, W)")
    if not isinstance(kind, str) or kind not in (*STRESSES, "clean"):
        raise ValueError("Use haze, blur or occlusion at level 0–3, or clean at level 0")
    if isinstance(level, bool) or not isinstance(level, int) or level not in range(4):
        raise ValueError("Level must be an integer from 0 to 3")
    if kind == "clean" and level:
        raise ValueError("Use haze, blur or occlusion at level 0–3, or clean at level 0")
    if level == 0:
        return images
    if kind == "haze":
        return torch.lerp(images, torch.ones_like(images), (0.2, 0.4, 0.6)[level-1])
    if kind == "blur":
        r = level
        return F.avg_pool2d(F.pad(images, (r, r, r, r), mode="replicate"), 2*r+1, stride=1)
    h, w = images.shape[-2:]
    side = max(1, min(h, w) * level // 5)
    y, x = (h-side)//2, (w-side)//2
    result = images.clone()
    result[:, :, y:y+side, x:x+side] = 0.5
    return result


@contextmanager
def evaluating(model):
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for m, mode in modes:
            m.training = mode


def thumbnail(image):
    pixels = (image.detach().cpu().permute(1, 2, 0).clamp(0, 1)*255).round().byte().numpy()
    img = Image.fromarray(pixels)
    img.thumbnail((112, 112))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


@torch.inference_mode()
def audit(models, loader, *, preprocess=None, examples_per_case=2, ece_bins=10):
    """Evaluate named classifiers on identical batches. Each model returns N×C logits.

    loader yields (RGB tensor, integer class index) batches. Apply normalization
    in preprocess or inside the model. Models retain their devices and training flags.
    """
    if not models:
        raise ValueError("Supply at least one model")
    if isinstance(examples_per_case, bool) or not isinstance(examples_per_case, int) or examples_per_case < 0:
        raise ValueError("examples_per_case must be a nonnegative integer")
    if isinstance(ece_bins, bool) or not isinstance(ece_bins, int) or ece_bins < 1:
        raise ValueError("ece_bins must be a positive integer")
    if preprocess is not None and not callable(preprocess):
        raise ValueError("preprocess must be callable")
    conditions = [("clean", 0)] + [(k, s) for k in STRESSES for s in (1, 2, 3)]
    totals, bins, failures = {}, {}, defaultdict(list)
    for key in ((name, k, s) for name in models for k, s in conditions):
        totals[key] = [0, 0, 0, 0, 0.]  # examples, correct, clean correct, lost, confidence sum
        bins[key] = torch.zeros(3, ece_bins, dtype=torch.float64)
    devices = {}
    with ExitStack() as stack:
        for name, model in models.items():
            stack.enter_context(evaluating(model))
            ref = next(model.parameters(), None)
            if ref is None:
                ref = next(model.buffers(), None)
            devices[name] = ref.device if ref is not None else torch.device("cpu")
        for images, labels in loader:
            if images.numel() == 0:
                raise ValueError("The evaluation loader yielded an empty batch")
            if images.ndim != 4 or images.size(1) != 3 or not images.is_floating_point():
                raise ValueError("Expected floating-point images shaped (N, 3, H, W)")
            if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
                raise ValueError("Pass RGB pixels in [0, 1]; use preprocess for normalization")
            labels = torch.as_tensor(labels).cpu()
            if labels.numel() == 0:
                raise ValueError("The evaluation loader yielded an empty batch")
            if labels.shape != (len(images),) or labels.dtype.is_floating_point:
                raise ValueError("Expected one integer class index per image")
            clean_hits, clean_preds = {}, {}
            for kind, level in conditions:
                view = perturb(images, kind, level)
                for name, model in models.items():
                    x = view.to(devices[name])
                    logits = model(preprocess(x) if preprocess else x)
                    if logits.ndim != 2 or logits.size(0) != len(images) or logits.size(1) < 2:
                        raise ValueError("The model must return logits shaped (batch, classes)")
                    if labels.min() < 0 or labels.max() >= logits.size(1) or not torch.isfinite(logits).all():
                        raise ValueError("Check class indices and finite model outputs")
                    confidence, pred = logits.float().softmax(1).max(1)
                    confidence, pred = confidence.cpu().double(), pred.cpu()
                    hits = pred == labels
                    if kind == "clean":
                        clean_hits[name], clean_preds[name] = hits, pred
                    lost = clean_hits[name] & ~hits
                    key = (name, kind, level)
                    count = totals[key]
                    count[0] += len(labels)
                    count[1] += int(hits.sum())
                    count[2] += int(clean_hits[name].sum())
                    count[3] += int(lost.sum())
                    count[4] += float(confidence.sum())
                    idx = (confidence*ece_bins).long().clamp(max=ece_bins-1)
                    for row, values in zip(bins[key], (torch.ones_like(confidence), hits.double(), confidence)):
                        row.scatter_add_(0, idx, values)
                    group = failures[key]
                    for i in lost.nonzero().flatten().tolist()[:examples_per_case-len(group)]:
                        group.append(dict(before=thumbnail(images[i]), after=thumbnail(view[i]),
                                          label=int(labels[i]), clean=int(clean_preds[name][i]),
                                          predicted=int(pred[i]), confidence=float(confidence[i])))
    rows = []
    for (model, stress, level), (n, correct, base, lost, conf) in totals.items():
        if not n:
            raise ValueError("The evaluation loader was empty")
        _, bin_hits, bin_conf = bins[model, stress, level]
        rows.append(dict(model=model, stress=stress, level=level, n=n, correct=correct,
                         clean_correct=base, lost=lost, accuracy=correct/n,
                         loss_rate=lost/base if base else None, confidence=conf/n,
                         ece=float((bin_hits-bin_conf).abs().sum())/n, ece_bins=ece_bins))
    return rows, failures


@torch.inference_mode()
def audit_samples(models, loader, *, preprocess=None):
    """Return the per-image outcomes behind audit()'s aggregates.

    Keys are (model, stress, level). Each value is a dict with a boolean hit
    vector and the top-1 confidence, both in loader order. Aggregate accuracy
    and loss_rate recomputed from these vectors equal what audit() reports,
    which is what makes bootstrap intervals trustworthy rather than decorative.
    """
    if not models:
        raise ValueError("Supply at least one model")
    conditions = [("clean", 0)] + [(k, s) for k in STRESSES for s in (1, 2, 3)]
    out = {(name, k, s): {"hits": [], "confidence": []}
           for name in models for k, s in conditions}
    devices = {}
    with ExitStack() as stack:
        for name, model in models.items():
            stack.enter_context(evaluating(model))
            ref = next(model.parameters(), None)
            if ref is None:
                ref = next(model.buffers(), None)
            devices[name] = ref.device if ref is not None else torch.device("cpu")
        for images, labels in loader:
            # audit() refuses an empty batch up front; without the same guard
            # `images.min()` below raises a RuntimeError from inside torch
            # instead of the ValueError a caller can catch.
            if images.numel() == 0:
                raise ValueError("The evaluation loader yielded an empty batch")
            if images.ndim != 4 or images.size(1) != 3 or not images.is_floating_point():
                raise ValueError("Expected floating-point images shaped (N, 3, H, W)")
            if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
                raise ValueError("Pass RGB pixels in [0, 1]; use preprocess for normalization")
            labels = torch.as_tensor(labels).cpu()
            if labels.shape != (len(images),) or labels.dtype.is_floating_point:
                raise ValueError("Expected one integer class index per image")
            for kind, level in conditions:
                view = perturb(images, kind, level)
                for name, model in models.items():
                    logits = model((preprocess(view) if preprocess else view).to(devices[name]))
                    if logits.ndim != 2 or logits.size(0) != len(labels) or logits.size(1) < 2:
                        raise ValueError("The model must return logits shaped (batch, classes)")
                    confidence, pred = logits.float().softmax(1).max(1)
                    key = (name, kind, level)
                    out[key]["hits"].append(pred.cpu() == labels)
                    out[key]["confidence"].append(confidence.cpu())
    for key, value in out.items():
        if not value["hits"]:
            raise ValueError("The evaluation loader was empty")
        value["hits"] = torch.cat(value["hits"])
        value["confidence"] = torch.cat(value["confidence"]).double()
    return out


def save_report(result, folder, class_names=None):
    """Write a CSV and a standalone HTML report with paired failure examples."""
    rows, failures = result
    if not rows:
        raise ValueError("Nothing to report: the audit produced no rows")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"metrics.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    def esc(s):
        return html.escape(str(s))
    def label(i):
        # A model may predict a class the caller did not name; falling back to
        # the index keeps the report readable instead of raising mid-write.
        if class_names is None or i < 0 or i >= len(class_names):
            return esc(i)
        return esc(class_names[i])
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
             'content="width=device-width,initial-scale=1"><title>Image robustness report</title>'
             '<style>body{font:16px/1.55 system-ui;color:#193434;background:#faf9f4;margin:3vw auto;'
             'max-width:900px;padding:18px}table{width:100%;border-collapse:collapse}td,th{text-align:left;'
             'padding:6px;border-bottom:1px solid #c9d4d1}figure{display:inline-block;margin:8px}img{width:80px;'
             'image-rendering:pixelated}small{display:block}.scroll{overflow:auto}summary{cursor:pointer}'
             'h1{font:42px Georgia,serif}</style><h1>Image robustness report</h1>'
             '<p>Lost measures how many originally correct predictions became wrong. ECE is the ten-bin '
             'expected calibration error. Smaller values indicate better calibration on this sample.</p>'
             '<div class="scroll"><table><tr><th>Model<th>Condition<th>Level<th>Accuracy<th>Lost<th>ECE']
    for r in rows:
        rate = "—" if r["loss_rate"] is None else f'{r["loss_rate"]:.1%}'
        parts.append(f'<tr><td>{esc(r["model"])}<td>{esc(r["stress"])}<td>{r["level"]}'
                     f'<td>{r["correct"]}/{r["n"]} ({r["accuracy"]:.1%})<td>{rate}<td>{r["ece"]:.3f}')
    parts.append('</table></div><h2>Paired mistakes</h2><p>Original image on the left, altered image on the right. '
                 'Examples are the first clean-to-wrong flips encountered in each condition.</p>')
    for (model, kind, level), examples in failures.items():
        if not examples:
            continue
        parts.append(f'<details><summary>{esc(model)} · {esc(kind)} {level}</summary>')
        for ex in examples:
            parts.append(f'<figure><img alt="Original" src="data:image/png;base64,{ex["before"]}"> '
                         f'<img alt="Altered" src="data:image/png;base64,{ex["after"]}">'
                         f'<figcaption>{label(ex["label"])} → {label(ex["predicted"])}'
                         f'<small>Confidence {ex["confidence"]:.1%}</small></figcaption></figure>')
        parts.append('</details>')
    (folder/"report.html").write_text("".join(parts)+"</html>", encoding="utf8")
