from pathlib import Path

from kaggle_train import combined_labels, split_negatives


def test_negative_splits_never_share_an_image():
    found = [Path(f"{i}.jpg") for i in range(20)]
    parts = split_negatives(found, {"train": 10, "val": 4, "test": 6}, seed=1)
    assert [len(v) for v in parts.values()] == [10, 4, 6]
    assert len({p for v in parts.values() for p in v}) == 20
    assert parts == split_negatives(found[::-1], {"train": 10, "val": 4, "test": 6}, seed=1)


def test_own_labels_are_renumbered_and_other_class_is_added():
    out = combined_labels("0 0.5 0.5 0.2 0.2\n", own_class=1, pseudo=[(0, [0.5, 0.5, 0.9, 0.9])])
    assert out.splitlines() == ["1 0.5 0.5 0.2 0.2", "0 0.500000 0.500000 0.900000 0.900000"]


def test_model_cannot_add_boxes_of_the_human_labelled_class():
    assert combined_labels("", own_class=0, pseudo=[(0, [0.1, 0.1, 0.1, 0.1])]) == ""
