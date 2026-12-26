"""Decision logic of the surface-defect model. Accuracy is measured by surface.train."""

import cv2
import numpy as np
import pytest

from surface.model import INPUT_SIZE, decide, keep_centre, load_crop
from surface.train import assign_folds, report, review_band


def test_unclear_scores_go_to_a_person():
    assert [decide(s, 0.2, 0.8) for s in (0.1, 0.2, 0.5, 0.8, 0.9)] == [
        "pass", "review", "review", "review", "fail"]


def test_review_band_covers_the_overlap_between_good_and_bad():
    score = np.array([0.1, 0.2, 0.6, 0.4, 0.8, 0.9])
    label = np.array([0, 0, 0, 1, 1, 1])
    low, high = review_band(score, label, 0.0, 0.0)
    assert (low, high) == (0.4, 0.6)
    result = report(score, label, low, high)
    assert (result["bad_passed"], result["good_failed"]) == (0, 0)
    assert result["bad_to_review"] == result["good_to_review"] == 1


def test_cleanly_separated_scores_need_no_review_band():
    low, high = review_band(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]), 0.0, 0.0)
    assert low == high == pytest.approx(0.5)


def test_folds_are_balanced_and_keep_neighbours_together():
    labels = np.array([0] * 100 + [1] * 100)
    fold = assign_folds(labels)
    for k in range(5):
        assert (fold[labels == 0] == k).sum() == (fold[labels == 1] == k).sum() == 20
    assert (np.diff(fold[:100]) != 0).sum() == 19


def test_crop_must_fit_inside_the_photo(tmp_path):
    path = tmp_path / "photo.png"
    cv2.imwrite(str(path), np.zeros((100, 100), np.uint8))
    assert load_crop(path, (10, 10, 50, 50)).shape == (INPUT_SIZE, INPUT_SIZE)
    with pytest.raises(ValueError, match="too small"):
        load_crop(path, (60, 60, 50, 50))


def test_background_is_removed_but_the_head_is_kept():
    crops = np.full((1, INPUT_SIZE, INPUT_SIZE), 200, np.uint8)
    kept = keep_centre(crops, 50)
    assert kept[0, 0, 0] == 0 and kept[0, INPUT_SIZE // 2, INPUT_SIZE // 2] == 200
    assert (keep_centre(crops, 0) == crops).all()
