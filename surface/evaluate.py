"""Score a finished model on photos it has never seen (Test/OK and Test/NG).

    python -m surface.evaluate --model outputs/surface/m2_head/model.pt --data data/m2_screw/images/HEAD

Do not change the model because of this result and then score the same photos again:
the score would no longer describe new parts.
"""

import argparse
import json
from pathlib import Path

from surface.model import SurfaceModel
from surface.train import load_split, report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    model = SurfaceModel(args.model)
    crops, labels, names = load_split(args.data / "Test", model.crop)
    score = model.score(crops)
    result = report(score, labels, model.low, model.high)
    result["missed"] = [n for n, s, l in zip(names, score, labels) if l == 1 and s < model.low]
    result["false_fails"] = [n for n, s, l in zip(names, score, labels) if l == 0 and s > model.high]
    args.model.with_name("test_report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
