"""Train the two EuroSAT models, then regenerate the browser weights and reports."""
import argparse
import base64
import csv
import hashlib
import io
import json
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.utils.data import DataLoader, TensorDataset

from one_pixel_off import audit, perturb, save_report

URL = "https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip"
MD5 = "c8fa014336c82ac7804f0398fcb19387"
SEED = 27
SIZE = 32


def get_archive(path):
    def verify(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "md5").hexdigest() == MD5
    if path.exists():
        if not verify(path):
            raise ValueError(f"Checksum mismatch for {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        urllib.request.urlretrieve(URL, tmp)
        if not verify(tmp):
            raise ValueError("EuroSAT download did not match its published checksum")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def datasets(path):
    groups = defaultdict(list)
    splits = [[] for _ in range(3)]
    rng = np.random.default_rng(SEED)
    with ZipFile(path) as z:
        for name in z.namelist():
            if name.startswith("2750/") and name.lower().endswith(".jpg"):
                groups[Path(name).parent.name].append(name)
        classes = sorted(groups)
        for label, name in enumerate(classes):
            files = sorted(groups[name])
            order = rng.permutation(len(files))
            for bucket, indices in zip(splits, (order[:800], order[800:900], order[900:1020])):
                for i in indices:
                    with Image.open(io.BytesIO(z.read(files[i]))) as img:
                        pixels = np.array(img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BOX))
                    bucket.append((pixels, label, Path(files[i]).name))
    parts = []
    for bucket in splits:
        images, labels, filenames = zip(*bucket)
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float()/255
        parts.append((x, torch.tensor(labels), filenames))
    return classes, parts


class TileCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        channels = [3, 16, 32, 48]
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, b, 3, stride=s, padding=1, bias=False),
                          nn.BatchNorm2d(b), nn.ReLU())
            for a, b, s in zip(channels, channels[1:], (2, 2, 1)))
        self.head = nn.Linear(48, classes)

    def features(self, x):
        x = (x - 0.4)/0.25
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


def augment(x, rng):
    # Keep half the images untouched. The other half get haze or blur.
    choices = torch.randint(4, (len(x),), generator=rng)
    levels = torch.randint(1, 4, (len(x),), generator=rng)
    result = x.clone()
    for n, kind in enumerate(("haze", "blur"), start=2):
        for level in (1, 2, 3):
            take = (choices == n) & (levels == level)
            if take.any():
                result[take] = perturb(x[take], kind, level)
    return result


def fit(mode, train, val, classes, epochs, seed=SEED):
    torch.manual_seed(seed)
    model = TileCNN(len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0003)
    order = torch.Generator().manual_seed(seed)
    changes = torch.Generator().manual_seed(seed + 1)
    x, y, _ = train
    vx, vy, _ = val
    best, best_state, history = -1, None, []
    for epoch in range(1, epochs+1):
        model.train()
        for ids in torch.randperm(len(y), generator=order).split(96):
            batch = augment(x[ids], changes) if mode == "Augmented" else x[ids]
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(batch), y[ids]).backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            score = (torch.cat([model(b).argmax(1) for b in vx.split(128)]) == vy).float().mean().item()
        if score > best:
            best = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        history.append(dict(model=mode, epoch=epoch, validation_accuracy=score))
        print(f"{mode:10} epoch {epoch:2}: validation {score:.1%}", flush=True)
    if best_state is None:
        # epochs < 1 never scores a validation batch, so there is no best
        # checkpoint to restore; failing here beats a confusing load error.
        raise ValueError("fit needs at least one epoch")
    model.load_state_dict(best_state)
    return model.eval(), history


def encoded(t):
    return base64.b64encode(t.detach().contiguous().numpy().astype("<f4").tobytes()).decode()


def export_models(models):
    result = {}
    for name, model in models.items():
        blocks = []
        for conv, bn, _ in model.blocks:
            fused = fuse_conv_bn_eval(conv, bn)
            blocks.append(dict(stride=conv.stride[0], channels=conv.out_channels,
                               weights=encoded(fused.weight), bias=encoded(fused.bias)))
        result[name] = dict(blocks=blocks, head=encoded(model.head.weight), bias=encoded(model.head.bias))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/".cache/one-pixel-off/EuroSAT.zip")
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    torch.set_num_threads(args.threads)
    get_archive(args.data)
    classes, (train, val, test) = datasets(args.data)
    models, history = {}, []
    for name in ("Standard", "Augmented"):
        models[name], log = fit(name, train, val, classes, args.epochs)
        history.extend(log)
    x, y, files = test
    result = audit(models, DataLoader(TensorDataset(x, y), batch_size=96))
    save_report(result, args.out, classes)
    with (args.out/"training.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    # First held-out tile in each class, chosen independently of predictions.
    examples = []
    for label, name in enumerate(classes):
        i = int((y == label).nonzero()[0, 0])
        rgb = (x[i].permute(1, 2, 0)*255).round().byte().numpy()
        examples.append(dict(label=name, filename=files[i], rgb=base64.b64encode(rgb.tobytes()).decode()))
    data = dict(classes=classes, examples=examples, models=export_models(models), metrics=result[0])
    (args.out/"trained.js").write_text("const BENCH = "+json.dumps(data, separators=(",", ":"))+";\n")
    # Reference logits verify that browser inference matches the trained checkpoint.
    with torch.no_grad():
        ids = torch.stack([(y == n).nonzero()[0, 0] for n in range(len(classes))])
        reference = {name: {f"{kind}:{level}": model(perturb(x[ids], kind, level)).tolist()
                            for kind, level in [("clean", 0), ("haze", 2), ("blur", 3), ("occlusion", 1)]}
                     for name, model in models.items()}
    (args.out/"reference.json").write_text(json.dumps(reference, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
