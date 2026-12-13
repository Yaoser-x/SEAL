import numpy as np
import shapely

from .online import corners


def targets(boxes):
    polygons = shapely.polygons(corners(np.asarray(boxes, dtype=float).reshape(-1, 8)))
    return polygons, shapely.STRtree(polygons), shapely.area(polygons)


def assign(boxes, labels):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 8)
    boxes = boxes[np.argsort(-boxes[:, 7], kind="stable")]
    truth, tree, truth_area = labels
    h = [np.full(len(boxes), -1, dtype=int) for _ in range(2)]
    if not len(boxes) or not len(truth):
        return boxes[:, 7], h
    length, width, yaw = boxes[:, 5] / 2, boxes[:, 4] / 2, boxes[:, 6]
    along = np.column_stack((np.cos(yaw), np.sin(yaw))) * length[:, None]
    across = np.column_stack((-np.sin(yaw), np.cos(yaw))) * width[:, None]
    center = boxes[:, :2]
    polygons = shapely.polygons(
        np.stack(
            (
                center + along + across,
                center - along + across,
                center - along - across,
                center + along - across,
            ),
            axis=1,
        )
    )
    a, b = tree.query(polygons, predicate="intersects")
    if not len(a):
        return boxes[:, 7], h
    common = shapely.area(shapely.intersection(polygons[a], truth[b]))
    iou = common / np.maximum(1e-12, shapely.area(polygons)[a] + truth_area[b] - common)
    eligible = iou >= 0.5
    if not np.any(eligible):
        return boxes[:, 7], h
    # Descending overlap and ascending label index preserve the scorer's deterministic tie-break.
    a, b, iou = a[eligible], b[eligible], iou[eligible]
    order = np.lexsort((b, -iou, a))
    for result, threshold in zip(h, (0.5, 0.7)):
        used = np.zeros(len(truth), dtype=bool)
        for index in order:
            i, j = a[index], b[index]
            if iou[index] >= threshold and result[i] < 0 and not used[j]:
                result[i], used[j] = j, True
    return boxes[:, 7], h


def average_precision(tp, fp, positives):
    if not positives or not len(tp):
        return 0.0
    recall = np.r_[0.0, tp / positives, 1.0]
    precision = np.r_[0.0, tp / np.maximum(tp + fp, 1e-15), 0.0]
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * envelope[1:]))


def exclusive_mask(returns, unaffected):
    """Columns are sensors, with the ego first. Rows follow annotation order."""
    counts = np.asarray(returns)
    peers = np.array(unaffected, dtype=bool, copy=True)
    peers[0] = False
    return (np.count_nonzero(counts, axis=1) == 1) & (
        (counts[:, peers] >= 5).any(axis=1)
    )


def exclusive_recall(frames, budget=1.0):
    """One sequence of (scores, AP70 match indices, eligible-target mask)."""
    if budget < 0:
        raise ValueError("Use a nonnegative false-positive budget")
    rows = []
    n = 0
    for scores, indices, eligible in frames:
        n += np.count_nonzero(eligible)
        rows.extend(
            (score, i < 0, i >= 0 and eligible[i])
            for score, i in zip(scores, indices, strict=True)
        )
    if not n:
        return None
    fps = hits = 0
    for _, fp, hit in sorted(rows, key=lambda t: -t[0]):
        fps += int(fp)
        if fps > int(len(frames) * budget):
            break
        hits += int(hit)
    return hits / n
