"""Surface-defect model: is this close-up good (OK) or bad (NG)?

    python -m surface.model --model outputs/surface/m2_head/model.pt --image photo.png

A model is only valid for the part, camera and lighting it was trained on.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

INPUT_SIZE = 160


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def build(pretrained: bool) -> nn.Module:
    network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    network.fc = nn.Linear(network.fc.in_features, 1)
    return network


def load_crop(path: Path, crop: tuple[int, int, int, int]) -> np.ndarray:
    """Read a photo as greyscale and cut out (x, y, width, height)."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image {path}")
    x, y, w, h = crop
    if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError(f"{path} is {image.shape[1]}x{image.shape[0]}, too small for the crop {crop}")
    return cv2.resize(image[y:y + h, x:x + w], (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)


def keep_centre(crops: np.ndarray, radius: int) -> np.ndarray:
    """Black out everything outside a centred disc, so the background cannot influence the score."""
    middle = INPUT_SIZE // 2
    disc = cv2.circle(np.zeros((INPUT_SIZE, INPUT_SIZE), np.uint8), (middle, middle), radius, 1, -1)
    return crops * disc if radius else crops


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    batch = torch.as_tensor(crops, dtype=torch.float32)[:, None] / 255
    return ((batch - 0.45) / 0.225).expand(-1, 3, -1, -1)


@torch.inference_mode()
def scores(network: nn.Module, crops: np.ndarray, where: str, batch: int = 64) -> np.ndarray:
    """Defect score from 0 (good) to 1 (bad), averaged over the eight turns and flips of
    each crop, because a round head can lie at any angle."""
    network.eval()
    parts = []
    for i in range(0, len(crops), batch):
        images = to_tensor(crops[i:i + batch]).to(where)
        views = [torch.rot90(view, turn, (2, 3)) for view in (images, images.flip(3)) for turn in range(4)]
        parts.append(torch.sigmoid(sum(network(view)[:, 0] for view in views) / 8).cpu())
    return torch.cat(parts).numpy()


def decide(score: float, low: float, high: float) -> str:
    """Clear cases are decided; anything from low to high goes to a person."""
    return "pass" if score < low else "fail" if score > high else "review"


class SurfaceModel:
    def __init__(self, path: Path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.crop, self.low, self.high = tuple(saved["crop"]), saved["low"], saved["high"]
        self.keep_radius = saved["keep_radius"]
        self.where = device()
        self.networks = []
        for state in saved["states"]:
            network = build(pretrained=False)
            network.load_state_dict(state)
            self.networks.append(network.to(self.where))

    def score(self, crops: np.ndarray) -> np.ndarray:
        """Mean score of the networks for crops from load_crop."""
        crops = keep_centre(crops, self.keep_radius)
        return np.mean([scores(network, crops, self.where) for network in self.networks], axis=0)

    def inspect(self, path: Path) -> dict:
        score = float(self.score(load_crop(path, self.crop)[None])[0])
        return {"decision": decide(score, self.low, self.high), "defect_score": round(score, 4),
                "review_band": [round(self.low, 4), round(self.high, 4)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(SurfaceModel(args.model).inspect(args.image), indent=2))


if __name__ == "__main__":
    main()
