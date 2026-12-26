"""Train a surface-defect model from folders of good (OK) and bad (NG) photos.

    python -m surface.train --data data/m2_screw/images/HEAD --crop 252 302 96 96 --keep-radius 68 \
        --out outputs/surface/m2_head

Expects Train/OK and Train/NG. Trains five networks, each on four fifths of the photos.
Every photo is scored by the one network that never saw it, and the limits come from those
scores. The saved model averages all five. This script never opens the Test folder: use
surface.evaluate for that, once, after every choice is made.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
import torch
from torch import nn

from surface.model import build, device, keep_centre, load_crop, scores, to_tensor

IMAGE_SUFFIXES = {".png", ".bmp", ".jpg", ".jpeg"}


def load_split(folder: Path, crop) -> tuple[np.ndarray, np.ndarray, list[str]]:
    files, labels = [], []
    for label, name in enumerate(("OK", "NG")):
        found = [p for p in (folder / name).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        if not found:
            raise ValueError(f"No images in {folder / name}")
        found.sort(key=lambda p: [int(n) for n in re.findall(r"\d+", p.stem)])
        files += found
        labels += [label] * len(found)
    with ThreadPoolExecutor(4) as pool:
        crops = np.stack(list(pool.map(lambda p: load_crop(p, crop), files)))
    return crops, np.array(labels), [f"{p.parent.name}/{p.name}" for p in files]


def assign_folds(labels: np.ndarray, folds: int = 5, blocks_per_fold: int = 4) -> np.ndarray:
    """Give every photo a fold. Runs of neighbouring files stay together, since neighbours
    may show the same screw."""
    result = np.empty(len(labels), int)
    for label in np.unique(labels):
        blocks = np.array_split(np.flatnonzero(labels == label), folds * blocks_per_fold)
        for i, block in enumerate(blocks):
            result[block] = i % folds
    return result


def review_band(score: np.ndarray, label: np.ndarray, miss: float, false_fail: float):
    """Pass below low, fail above high. At most `miss` of bad parts lie under low and
    `false_fail` of good parts over high, on the held-out photos."""
    low = float(np.quantile(score[label == 1], miss, method="lower"))
    high = float(np.quantile(score[label == 0], 1 - false_fail, method="higher"))
    return (low, high) if low <= high else ((low + high) / 2,) * 2


def report(score: np.ndarray, label: np.ndarray, low: float, high: float) -> dict:
    good, bad = score[label == 0], score[label == 1]
    order = (bad[:, None] > good).mean() + 0.5 * (bad[:, None] == good).mean()
    return {"good": len(good), "bad": len(bad), "auroc": round(float(order), 4),
            "bad_passed": int((bad < low).sum()), "bad_failed": int((bad > high).sum()),
            "bad_to_review": int(((bad >= low) & (bad <= high)).sum()),
            "good_passed": int((good < low).sum()), "good_failed": int((good > high).sum()),
            "good_to_review": int(((good >= low) & (good <= high)).sum())}


def augment(images: torch.Tensor, generator: np.random.Generator) -> torch.Tensor:
    """Turn each image by any angle, maybe mirror it, and vary position, size and brightness."""
    n = len(images)
    angle, size = generator.uniform(0, 2 * np.pi, n), generator.uniform(0.95, 1.05, n)
    mirror, shift = generator.choice([-1.0, 1.0], n), generator.uniform(-0.05, 0.05, (n, 2))
    cos, sin = np.cos(angle) * size, np.sin(angle) * size
    matrix = np.stack([np.stack([cos * mirror, -sin, shift[:, 0]], 1),
                       np.stack([sin * mirror, cos, shift[:, 1]], 1)], 1)
    grid = nn.functional.affine_grid(torch.as_tensor(matrix, dtype=torch.float32),
                                     (n, 1, *images.shape[1:]), align_corners=False)
    turned = nn.functional.grid_sample(images[:, None].float(), grid.to(images.device),
                                       align_corners=False)
    gain = torch.as_tensor(generator.uniform(0.85, 1.15, (n, 1, 1)), dtype=torch.float32)
    return turned[:, 0] * gain.to(images.device)


def train(crops, labels, epochs: int, seed: int, where: str) -> nn.Module:
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    network = build(pretrained=True).to(where)
    optimiser = torch.optim.AdamW(network.parameters(), lr=3e-4, weight_decay=0.01)
    batches = len(crops) // 32
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-4, total_steps=epochs * batches)
    loss_function = nn.BCEWithLogitsLoss()
    images = torch.as_tensor(crops).to(where)
    targets = torch.as_tensor(labels, dtype=torch.float32).to(where)
    network.train()
    for _ in range(epochs):
        order = torch.as_tensor(generator.permutation(len(crops))).to(where)
        for i in range(batches):
            pick = order[32 * i:32 * (i + 1)]
            batch = to_tensor(augment(images[pick], generator)).contiguous()
            loss = loss_function(network(batch)[:, 0], targets[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return network


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--crop", type=int, nargs=4, required=True, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-miss", type=float, default=0.01, help="Bad parts allowed to pass")
    parser.add_argument("--max-false-fail", type=float, default=0.01, help="Good parts allowed to fail")
    parser.add_argument("--keep-radius", type=int, default=0, metavar="PIXELS",
                        help="Black out everything outside this radius (of the 160 px input)")
    parser.add_argument("--hide-centre", type=int, default=0, metavar="PIXELS",
                        help="Control test: black out a disc of this radius so only background is left")
    args = parser.parse_args()
    where = device()
    crops, labels, names = load_split(args.data / "Train", args.crop)
    crops = keep_centre(crops, args.keep_radius)
    if args.hide_centre:
        for image in crops:
            cv2.circle(image, (image.shape[1] // 2, image.shape[0] // 2), args.hide_centre, 0, -1)
    fold, unseen, states = assign_folds(labels, args.folds), np.empty(len(labels)), []
    for k in range(args.folds):
        started, out = time.monotonic(), fold == k
        network = train(crops[~out], labels[~out], args.epochs, args.seed + k, where)
        unseen[out] = scores(network, crops[out], where)
        states.append({name: value.cpu() for name, value in network.state_dict().items()})
        print(f"model {k + 1}/{args.folds}: AUROC {report(unseen[out], labels[out], 0, 1)['auroc']} "
              f"on unseen photos, {time.monotonic() - started:.0f} s", flush=True)
    low, high = review_band(unseen, labels, args.max_miss, args.max_false_fail)
    result = {"low": low, "high": high, "crop": args.crop, "keep_radius": args.keep_radius,
              "unseen_training_photos": report(unseen, labels, low, high)}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"states": states, "crop": list(args.crop), "keep_radius": args.keep_radius,
                "low": low, "high": high}, args.out / "model.pt")
    np.savez(args.out / "unseen_scores.npz", score=unseen, label=labels, name=names, fold=fold)
    (args.out / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
