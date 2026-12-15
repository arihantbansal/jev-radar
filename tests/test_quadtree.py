from itertools import product

from jev_radar.quadtree import Rect, SearchTree, seam_band, split


def test_overlapping_tiles_hold_whole_targets_at_seam_intersections():
    for parent in (Rect(0, 0, 1671, 941), Rect(10, 20, 419, 345), Rect(0, 0, 400, 900)):
        tiles = split(parent)
        w, h = seam_band(parent)
        assert w >= 0.29 * tiles[0].w and h >= 0.29 * tiles[0].h
        assert all(parent.contains(t) for t in tiles)
        # A target starting one pixel before a tile starts must fit in its neighbor.
        xs = {parent.x0, parent.x1 - w} | {t.x0 - 1 for t in tiles if t.x0 > parent.x0}
        ys = {parent.y0, parent.y1 - h} | {t.y0 - 1 for t in tiles if t.y0 > parent.y0}
        for x, y in product(xs, ys):
            target = Rect(x, y, x + w, y + h)
            assert any(t.contains(target) for t in tiles), target


def test_exploration_bonus_drives_backtrack_after_disappointing_zoom():
    tree = SearchTree(Rect(0, 0, 800, 800))
    first, sibling, *_ = tree.expand(tree.root, [0.8, 0.65, 0.1, 0.1])
    tree.backprop([tree.root], 0.8)
    path, _ = tree.select()
    assert path[-1] is first
    tree.last_evaluated = first.id
    tree.expand(first, [0.6, 0.1, 0.1, 0.1])
    tree.backprop(path, 0.6)
    path, _ = tree.select()
    assert first.q > sibling.q and path[-1] is sibling
    assert tree.is_backtrack(sibling) == (True, tree.root.id)


def test_below_floor_branch_cannot_win_on_exploration_bonus():
    tree = SearchTree(Rect(0, 0, 500, 500), c=2, q_floor=0.15)
    _, viable, *_ = tree.expand(tree.root, [0.1, 0.5, 0.05, 0.05])
    tree.backprop([tree.root, viable], 0.5)
    path, _ = tree.select()
    assert path[-1] is viable
    viable.status = "rejected"
    assert tree.select() is None
