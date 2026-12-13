"""Development-only supervision for the online M2 action models."""

from collections import Counter

import numpy as np
import shapely
from scipy.optimize import minimize
from scipy.special import expit

from .m2 import FEATURES, HEADS, MODEL_VERSION, Decision, proposals
from .metrics import assign
from .online import corners, fuse, project

AP_IOU = 0.70
REFINE_IOU = 0.50
PENALTY = 0.002


def _region(boxes, evaluation_mask):
    points = corners(boxes)
    inside = np.all((points >= [-140, -40]) & (points <= [140, 40]), axis=(1, 2))
    inside &= (boxes[:, 2] - boxes[:, 3] / 2 >= -3) & (
        boxes[:, 2] + boxes[:, 3] / 2 <= 1
    )
    if evaluation_mask is not None:
        inside &= np.asarray(evaluation_mask(boxes), dtype=bool)
    return inside


def _pairs(box_polygons, gt_polygons, tree, gt_area):
    i, j = tree.query(box_polygons, predicate="intersects")
    overlap = shapely.area(shapely.intersection(box_polygons[i], gt_polygons[j]))
    iou = overlap / np.maximum(
        1e-12, shapely.area(box_polygons)[i] + gt_area[j] - overlap
    )
    return i, j, iou


def _local_outcomes(boxes, truth, ego, nms):
    polygons = shapely.polygons(corners(boxes))
    truths, tree, truth_area = truth
    proposal, target, iou = _pairs(polygons, truths, tree, truth_area)
    select = iou >= AP_IOU
    proposal, target, iou = proposal[select], target[select], iou[select]
    order = np.lexsort((target, -iou, proposal))
    _, first = np.unique(proposal[order], return_index=True)
    best = order[first]
    target70 = np.full(len(boxes), -1, dtype=int)
    target70[proposal[best]] = target[best]

    ego = ego[np.argsort(-ego[:, 7], kind="stable")]
    scores, (ego50, ego70) = assign(ego, truth)
    matched = target70 >= 0
    novel = matched & ~np.isin(target70, ego70[ego70 >= 0])
    rank_fp = ~matched | (matched & ~novel)
    harm = np.zeros(len(boxes), dtype=bool)
    compatible = harm.copy()
    if len(ego):
        ego_polygons = shapely.polygons(corners(ego))
        i, j, overlaps = _pairs(
            polygons,
            ego_polygons,
            shapely.STRtree(ego_polygons),
            shapely.area(ego_polygons),
        )
        same70 = np.zeros(len(i), dtype=bool)
        # A proposal can replace a TP at AP70 if it reaches that specific target.
        if len(proposal):
            links = proposal * len(truths) + target
            same70 = (ego70[j] >= 0) & np.isin(i * len(truths) + ego70[j], links)
        outranks = boxes[i, 7] > ego[j, 7]
        contests = overlaps > nms
        wrong = outranks & contests & (ego70[j] >= 0) & ~same70
        harm[i[wrong]] = True
        # A same-ID replacement creates no additional ranked FP against this ego reference.
        replaces_or_suppressed = contests & same70
        rank_fp[i[replaces_or_suppressed]] = False
        same50 = matched[i] & (target70[i] == ego50[j])
        compatible[i[(overlaps >= REFINE_IOU) & same50]] = True

    true_scores = scores[ego70 >= 0]
    if len(true_scores):
        above_fraction = np.mean(boxes[:, 7, None] > true_scores[None, :], axis=1)
        rank_weight = 0.25 + 0.75 * above_fraction
    else:
        rank_weight = np.ones(len(boxes))
    return np.column_stack((matched, novel, rank_fp * rank_weight, harm, compatible))


def collect(ctx, truth, group, *, ego_boxes=None, evaluation_mask=None):
    """Use one group's offline labels on the same causal hypotheses seen online.

    truth is a targets() tuple. ego_boxes, if passed, are ego-local after ego-only NMS.
    evaluation_mask optionally supplies the domain's extra scoring region.
    """
    rows = proposals(ctx)
    active = [row for row in rows if len(row.retain)]
    if not active:
        return {
            "group": group,
            "features": np.empty((0, len(FEATURES))),
            "labels": np.empty((0, len(HEADS))),
        }
    geometries = [box for row in active for box in (row.retain, row.repair[row.legal])]
    features = np.concatenate(
        [
            x
            for row in active
            for x in (row.retain_features, row.repair_features[row.legal])
        ]
    )
    boxes = project(np.concatenate(geometries), ctx.pose, inverse=True)
    inside = _region(boxes, evaluation_mask)
    ego_reference = (
        fuse(ctx.pose, (ctx.ego,), ctx.nms)
        if ego_boxes is None
        else np.asarray(ego_boxes).reshape(-1, 8)
    )
    # A later evaluation crop may remove a source box that participates in NMS.
    # These proxy labels use scored arrivals and scoreable ego-only survivors.
    ego_reference = ego_reference[_region(ego_reference, evaluation_mask)]
    return {
        "group": group,
        "features": features[inside],
        "labels": _local_outcomes(boxes[inside], truth, ego_reference, ctx.nms),
    }


def _stack(blocks, groups):
    blocks = [row for row in blocks if len(row["features"])]
    if not blocks:
        raise ValueError("M2 needs nonempty labeled development observations")
    counts = Counter()
    for row in blocks:
        counts[row["group"]] += len(row["features"])
    if groups is not None and not counts.keys() <= set(groups):
        raise ValueError(
            f"Unexpected physical groups in M2 input: {sorted(counts.keys() - set(groups))}"
        )
    weights = np.concatenate(
        [
            np.full(len(row["features"]), 1 / (len(counts) * counts[row["group"]]))
            for row in blocks
        ]
    )
    return (
        np.concatenate([row["features"] for row in blocks]),
        np.concatenate([row["labels"] for row in blocks]),
        weights,
        counts,
    )


def fit(blocks, *, groups=None, penalty=PENALTY):
    """Fit weighted logistic means on declared development physical groups only."""
    x, labels, weights, counts = _stack(blocks, groups)
    if (
        not np.isfinite(x).all()
        or not np.all((labels >= 0.0) & (labels <= 1.0))
        or not penalty > 0
    ):
        raise ValueError(
            "Expected finite features, labels in [0, 1], and positive regularization"
        )
    center = weights @ x
    scale = np.sqrt(weights @ (x - center) ** 2)
    scale[scale < 1e-8] = 1.0
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))

    def fit_one(target):
        def objective(theta):
            logits = design @ theta
            loss = weights @ (
                np.logaddexp(0, logits) - target * logits
            ) + 0.5 * penalty * (theta @ theta)
            grad = design.T @ (weights * (expit(logits) - target)) + penalty * theta
            return loss, grad

        result = minimize(
            objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B"
        )
        if not result.success:
            raise RuntimeError(f"M2 fit failed: {result.message}")
        return result.x

    theta = np.column_stack([fit_one(target) for target in labels.T])
    beta = theta[1:] / scale[:, None]
    return dict(
        schema=MODEL_VERSION,
        features=list(FEATURES),
        heads=list(HEADS),
        fitted=True,
        coefficients=beta.tolist(),
        intercepts=(theta[0] - center @ beta).tolist(),
        penalty=penalty,
        physical_groups=dict(sorted(counts.items())),
        training_rows=len(x),
        train_means=dict(zip(HEADS, (weights @ labels).tolist(), strict=True)),
    )


def diagnostics(blocks, model, *, groups=None):
    """Report group-weighted squared loss with frozen coefficients and group support."""
    x, labels, weights, counts = _stack(blocks, groups)
    predicted = Decision(model).probabilities(x)
    losses = weights @ (predicted - labels) ** 2
    return dict(
        physical_groups=dict(sorted(counts.items())),
        rows=len(x),
        squared_loss=dict(zip(HEADS, losses.tolist(), strict=True)),
        means=dict(zip(HEADS, (weights @ labels).tolist(), strict=True)),
    )
