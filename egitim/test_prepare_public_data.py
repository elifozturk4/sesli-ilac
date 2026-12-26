from prepare_public_data import product_key, safe_stem, split_groups, to_yolo


def test_polygon_becomes_clipped_yolo_box():
    assert to_yolo([-10, 50, 50, -10], [20, 20, 60, 60], 100, 100) == "0 0.250000 0.400000 0.500000 0.400000"
    assert to_yolo([120, 130], [10, 20], 100, 100) is None  # tamamen dışarıda


def test_group_never_crosses_splits():
    groups = {f"g{i}": [f"g{i}_a", f"g{i}_b"] for i in range(100)}
    split = split_groups(groups, seed=1)
    assert all(split[a] == split[b] for a, b in groups.values())
    assert [list(split.values()).count(s) for s in ("train", "val", "test")] == [140, 30, 30]


def test_forbidden_characters_removed_without_collisions():
    used: set[str] = set()
    assert safe_stem("[P]ISBN 1", used) == "_P_ISBN_1"
    assert safe_stem("(P)ISBN_1", used) == "_P_ISBN_1_1"


def test_same_medicine_gets_one_group_across_doses_and_filenames():
    assert product_key(["oxycontin5mg", "box"], "frame_1") == product_key(["oxynorm10mg"], "mix2") == "oxy"
    assert product_key(["hametanKrem"], "x") == product_key(["hametanMerhem"], "y") == "hametan"
    assert product_key(["box", "box"], "IMG_2023") == "img"
