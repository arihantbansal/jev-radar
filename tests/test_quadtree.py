import random

import pytest

from jev_radar.quadtree import Rect, SearchTree, seam_band, split, split_counts


@pytest.mark.parametrize("rect", [Rect(0, 0, 1671, 941), Rect(0, 0, 696, 553), Rect(10, 20, 419, 345), Rect(0, 0, 400, 900)])
def test_children_tile_the_parent_exactly(rect):
    kids = split(rect)
    nx, ny = split_counts(rect)
    assert len(kids) == nx * ny
    assert all(rect.contains(k) for k in kids)
    assert min(k.x0 for k in kids) == rect.x0 and max(k.x1 for k in kids) == rect.x1
    assert min(k.y0 for k in kids) == rect.y0 and max(k.y1 for k in kids) == rect.y1


def test_split_shape_follows_aspect_ratio():
    assert split_counts(Rect(0, 0, 1671, 941)) == (3, 2)
    assert split_counts(Rect(0, 0, 400, 900)) == (2, 3)
    assert split_counts(Rect(0, 0, 696, 553)) == (2, 2)


@pytest.mark.parametrize("rect", [Rect(0, 0, 1671, 941), Rect(0, 0, 696, 553), Rect(0, 0, 409, 325)])
def test_any_target_within_seam_band_fits_wholly_in_one_child(rect):
    bx, by = seam_band(rect)
    assert bx >= 0.29 * split(rect)[0].w and by >= 0.29 * split(rect)[0].h
    rng = random.Random(0)
    kids = split(rect)
    for _ in range(3000):
        w, h = rng.randint(1, bx), rng.randint(1, by)
        x0, y0 = rng.randint(rect.x0, rect.x1 - w), rng.randint(rect.y0, rect.y1 - h)
        box = Rect(x0, y0, x0 + w, y0 + h)
        assert any(k.contains(box) for k in kids), box


def test_challenge_target_on_a_seam_is_never_sliced():
    # The challenge logo straddles the root seam at x~1184; an overlapping child holds it whole.
    logo = Rect(1176, 599, 1198, 629)
    kids = split(Rect(0, 0, 1671, 941))
    assert not all(k.contains(logo) for k in kids if k.x0 < 1184 < k.x1)
    assert any(k.contains(logo) for k in kids)


def _tree_with_root_expanded(beliefs):
    t = SearchTree(Rect(0, 0, 1600, 900))
    t.expand(t.root, beliefs)
    t.backprop([t.root], max(beliefs))
    return t


def test_ucb_prefers_high_belief_then_unvisited_bonus():
    t = _tree_with_root_expanded([0.2, 0.8, 0.2, 0.2, 0.2, 0.2])
    path, tables = t.select()
    assert path[-1].id == "n0.1"
    rows = {r.node: r for r in tables[0]}
    assert rows["n0.1"].bonus == rows["n0.0"].bonus  # equal visits, equal bonus
    # Visiting a node shrinks its bonus relative to unvisited siblings.
    t.backprop([t.root, t.nodes["n0.1"]], 0.8)
    rows = {r.node: r for r in t.ucb_rows(t.root)}
    assert rows["n0.1"].bonus < rows["n0.0"].bonus


def test_low_reward_backtracks_to_sibling_branch():
    t = _tree_with_root_expanded([0.3, 0.7, 0.6, 0.1, 0.1, 0.1])
    path, _ = t.select()
    assert path[-1].id == "n0.1"
    t.last_evaluated = "n0.1"
    t.expand(path[-1], [0.05] * 4)  # zooming in found nothing
    t.backprop(path, 0.05)
    path, _ = t.select()
    assert path[-1].id == "n0.2"
    assert t.is_backtrack(path[-1]) == (True, "n0")


def test_descending_into_own_subtree_is_not_a_backtrack():
    t = _tree_with_root_expanded([0.9, 0.1, 0.1, 0.1, 0.1, 0.1])
    t.last_evaluated = "n0.0"
    t.expand(t.nodes["n0.0"], [0.9, 0.1, 0.1, 0.1])
    assert t.is_backtrack(t.nodes["n0.0.0"]) == (False, None)


def test_rejected_leaves_exhaust_their_parent_and_drop_out_of_selection():
    t = _tree_with_root_expanded([0.9, 0.5, 0.1, 0.1, 0.1, 0.1])
    kids = t.expand(t.nodes["n0.0"], [0.9, 0.8, 0.7, 0.6])
    for k in kids:
        k.status = "rejected"
    assert t.exhausted(t.nodes["n0.0"])
    assert all(r.node != "n0.0" for r in t.ucb_rows(t.root))
    path, _ = t.select()
    assert path[-1].id == "n0.1"


def test_select_returns_none_when_everything_is_rejected():
    t = _tree_with_root_expanded([0.5] * 6)
    for cid in t.root.children:
        t.nodes[cid].status = "rejected"
    assert t.select() is None


def test_expand_rejects_wrong_belief_count():
    t = SearchTree(Rect(0, 0, 1600, 900))
    with pytest.raises(ValueError, match="expected 6 beliefs"):
        t.expand(t.root, [0.5] * 4)
