"""
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/util/box_ops.py
"""

import torch
from torch import Tensor
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [
        (x_c - 0.5 * w.clamp(min=0.0)),
        (y_c - 0.5 * h.clamp(min=0.0)),
        (x_c + 0.5 * w.clamp(min=0.0)),
        (y_c + 0.5 * h.clamp(min=0.0)),
    ]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x: Tensor) -> Tensor:
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# modified from torchvision to also return the union
def box_iou(boxes1: Tensor, boxes2: Tensor):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / union
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    Returns a [N, M] pairwise matrix, where N = len(boxes1)
    and M = len(boxes2)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    return iou - (area - union) / area


def shape_iou(boxes1_cxcywh: Tensor, boxes2_cxcywh: Tensor, eps: float = 1e-7) -> Tensor:
    """Approximate Shape-IoU for axis-aligned boxes in cxcywh format.

    This approximation keeps the IoU term and introduces a multiplicative
    shape similarity factor based on width/height agreement.
    """
    assert boxes1_cxcywh.shape[-1] == 4 and boxes2_cxcywh.shape[-1] == 4, ""

    iou = box_iou(box_cxcywh_to_xyxy(boxes1_cxcywh), box_cxcywh_to_xyxy(boxes2_cxcywh))[0]

    boxes1 = boxes1_cxcywh[:, None, :]
    boxes2 = boxes2_cxcywh[None, :, :]
    w1 = boxes1[..., 2].clamp(min=eps)
    h1 = boxes1[..., 3].clamp(min=eps)
    w2 = boxes2[..., 2].clamp(min=eps)
    h2 = boxes2[..., 3].clamp(min=eps)

    width_gap = (w1 - w2).abs() / torch.maximum(w1, w2)
    height_gap = (h1 - h2).abs() / torch.maximum(h1, h2)
    shape_factor = torch.exp(-(width_gap + height_gap))

    return iou * shape_factor


def nwd_similarity(boxes1_cxcywh: Tensor, boxes2_cxcywh: Tensor, C: float = 12.8, eps: float = 1e-7) -> Tensor:
    """Approximate NWD similarity for cxcywh boxes.

    The boxes are interpreted as axis-aligned Gaussian-like regions. The returned
    value is a similarity in [0, 1], where higher is better.
    """
    assert boxes1_cxcywh.shape[-1] == 4 and boxes2_cxcywh.shape[-1] == 4, ""
    c = max(float(C), eps)

    boxes1 = boxes1_cxcywh[:, None, :]
    boxes2 = boxes2_cxcywh[None, :, :]

    center_delta = (boxes1[..., :2] - boxes2[..., :2]).pow(2).sum(-1)
    size_delta = ((boxes1[..., 2:] - boxes2[..., 2:]).pow(2).sum(-1)) * 0.25
    wasserstein = torch.sqrt((center_delta + size_delta).clamp(min=eps))
    return torch.exp(-wasserstein / c)


def make_aux_boxes(boxes_cxcywh: Tensor, ratio: float) -> Tensor:
    """Expand or shrink boxes in cxcywh format while keeping the center fixed."""
    aux_boxes = boxes_cxcywh.clone()
    aux_boxes[..., 2:] = aux_boxes[..., 2:] * float(ratio)
    return aux_boxes


def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    x_mask = masks * x.unsqueeze(0)
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    y_mask = masks * y.unsqueeze(0)
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)
