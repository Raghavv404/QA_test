"""Train a surface-defect model from folders of good (OK) and bad (NG) photos.

    python -m surface.train --data data/m2_screw/images/HEAD --crop 252 302 96 96 --keep-radius 68 \
        --out outputs/surface/m2_head

Expects Train/OK, Train/NG, Test/OK and Test/NG. Thresholds come from a fifth of Train
that the network never learns from. Test is scored once, at the end.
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


def holdout(labels: np.ndarray, blocks: int = 20, every: int = 5) -> np.ndarray:
    """Hold out whole runs of neighbouring files, since neighbours may show the same screw."""
    mask = np.zeros(len(labels), bool)
    for label in np.unique(labels):
        for i, block in enumerate(np.array_split(np.flatnonzero(labels == label), blocks)):
            mask[block] = i % every == every - 1
    return mask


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


def augment(batch: torch.Tensor, generator: np.random.Generator) -> torch.Tensor:
    batch = torch.rot90(batch, int(generator.integers(4)), (2, 3))
    if generator.random() < 0.5:
        batch = batch.flip(3)
    shift = tuple(int(s) for s in generator.integers(-8, 9, 2))
    gain = torch.as_tensor(generator.uniform(0.85, 1.15, (len(batch), 1, 1, 1)), dtype=torch.float32)
    return torch.roll(batch, shift, (2, 3)) * gain.to(batch.device)


def train(crops, labels, epochs: int, seed: int, where: str) -> nn.Module:
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    network = build(pretrained=True).to(where)
    optimiser = torch.optim.AdamW(network.parameters(), lr=3e-4, weight_decay=0.01)
    batches = len(crops) // 32
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-4, total_steps=epochs * batches)
    loss_function = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        network.train()
        order, total = generator.permutation(len(crops)), 0.0
        for i in range(batches):
            pick = order[32 * i:32 * (i + 1)]
            target = torch.as_tensor(labels[pick], dtype=torch.float32).to(where)
            batch = augment(to_tensor(crops[pick]).to(where), generator)
            loss = loss_function(network(batch)[:, 0], target)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{epochs} loss {total / batches:.4f}", flush=True)
    return network


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--crop", type=int, nargs=4, required=True, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-miss", type=float, default=0.01, help="Bad parts allowed to pass")
    parser.add_argument("--max-false-fail", type=float, default=0.01, help="Good parts allowed to fail")
    parser.add_argument("--skip-test", action="store_true",
                        help="Report held-out training photos only, for comparing settings")
    parser.add_argument("--keep-radius", type=int, default=0, metavar="PIXELS",
                        help="Black out everything outside this radius (of the 160 px input)")
    parser.add_argument("--hide-centre", type=int, default=0, metavar="PIXELS",
                        help="Control test: black out a disc of this radius so only background is left")
    args = parser.parse_args()
    started, where = time.monotonic(), device()
    crops, labels, _ = load_split(args.data / "Train", args.crop)
    crops = keep_centre(crops, args.keep_radius)
    if args.hide_centre:
        for image in crops:
            cv2.circle(image, (image.shape[1] // 2, image.shape[0] // 2), args.hide_centre, 0, -1)
    held = holdout(labels)
    network = train(crops[~held], labels[~held], args.epochs, args.seed, where)
    held_scores = scores(network, crops[held], where)
    low, high = review_band(held_scores, labels[held], args.max_miss, args.max_false_fail)
    result = {"low": low, "high": high, "seed": args.seed, "crop": args.crop,
              "validation": report(held_scores, labels[held], low, high)}
    saved = {"held": held_scores, "held_label": labels[held]}
    if not args.skip_test and not args.hide_centre:
        test_crops, test_labels, names = load_split(args.data / "Test", args.crop)
        test_scores = scores(network, keep_centre(test_crops, args.keep_radius), where)
        result["test"] = report(test_scores, test_labels, low, high)
        result["missed"] = [n for n, s, l in zip(names, test_scores, test_labels) if l == 1 and s < low]
        result["false_fails"] = [n for n, s, l in zip(names, test_scores, test_labels) if l == 0 and s > high]
        saved.update(test=test_scores, test_label=test_labels, names=names)
    result["seconds"] = round(time.monotonic() - started)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in network.state_dict().items()},
                "crop": list(args.crop), "keep_radius": args.keep_radius, "low": low, "high": high}, args.out / "model.pt")
    np.savez(args.out / "scores.npz", **saved)
    (args.out / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
