"""Bounding-box geometry and non-max suppression helpers."""


def iou(box_a, box_b):
    """Compute intersection-over-union between two boxes.

    Args:
        box_a: (x, y, w, h) tuple.
        box_b: (x, y, w, h) tuple.

    Returns:
        float IoU in [0, 1].
    """
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax + aw, bx + bw)
    inter_y2 = min(ay + ah, by + bh)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = aw * ah + bw * bh - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def non_max_suppression(boxes, scores, iou_threshold=0.3):
    """Greedily suppress overlapping boxes, keeping the highest-scoring one.

    Args:
        boxes: List of (x, y, w, h) tuples.
        scores: List of confidence scores, one per box.
        iou_threshold: Boxes with IoU above this are suppressed.

    Returns:
        List of kept indices into boxes/scores, highest score first.
    """
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []

    while order:
        current = order.pop(0)
        keep.append(current)
        order = [i for i in order if iou(boxes[current], boxes[i]) < iou_threshold]

    return keep


def class_aware_non_max_suppression(boxes, scores, classes, iou_threshold=0.3):
    """Run non_max_suppression independently within each predicted class.

    Only suppresses overlapping boxes that share the same predicted class,
    so two distinct, closely-spaced digits of different identities are not
    wrongly merged.

    Args:
        boxes: List of (x, y, w, h) tuples.
        scores: List of confidence scores, one per box.
        classes: List of predicted class ids, one per box.
        iou_threshold: Boxes with IoU above this are suppressed.

    Returns:
        List of kept indices into boxes/scores/classes.
    """
    keep = []
    for cls in set(classes):
        indices = [i for i, c in enumerate(classes) if c == cls]
        cls_keep = non_max_suppression([boxes[i] for i in indices], [scores[i] for i in indices],
                                        iou_threshold=iou_threshold)
        keep.extend(indices[i] for i in cls_keep)
    return keep
