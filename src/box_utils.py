def iou(box_a, box_b):
    """IoU between two (x, y, w, h) boxes."""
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
    """Greedy NMS over (x, y, w, h) boxes. Returns the kept indices, highest score first."""
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []

    while order:
        current = order.pop(0)
        keep.append(current)
        order = [i for i in order if iou(boxes[current], boxes[i]) < iou_threshold]

    return keep


def class_aware_non_max_suppression(boxes, scores, classes, iou_threshold=0.3):
    """Like non_max_suppression, but only suppresses overlapping boxes that
    predict the SAME class. Plain IoU-based NMS suppresses any sufficiently
    overlapping box regardless of predicted class, which can wrongly merge
    two distinct, closely-spaced real digits of different identities (a
    plausible contributor to under-detecting sequences) while still
    correctly merging same-digit duplicates (MSER's nested/partial boxes
    around one physical digit usually predict the same class anyway). Runs
    NMS independently within each predicted class, then returns the union
    of kept indices."""
    keep = []
    for cls in set(classes):
        indices = [i for i, c in enumerate(classes) if c == cls]
        cls_keep = non_max_suppression([boxes[i] for i in indices], [scores[i] for i in indices],
                                        iou_threshold=iou_threshold)
        keep.extend(indices[i] for i in cls_keep)
    return keep
