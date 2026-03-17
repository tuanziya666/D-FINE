import pathlib
import sys

import torch
import torch.nn as nn


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.zoo.dfine.dfine_criterion import DFINECriterion
from src.zoo.dfine.hybrid_encoder import SOEHybridEncoder


def test_soe_encoder_shapes():
    encoder = SOEHybridEncoder(
        in_channels=[384, 768, 1536],
        feat_strides=[8, 16, 32],
        hidden_dim=256,
        depth_mult=0.67,
        soe_use_multiscale=True,
        soe_use_cross_scale_fusion=True,
        soe_use_attention=True,
    )
    encoder.eval()

    feats = [
        torch.randn(2, 384, 80, 80),
        torch.randn(2, 768, 40, 40),
        torch.randn(2, 1536, 20, 20),
    ]
    outputs = encoder(feats)
    assert len(outputs) == 3
    assert outputs[0].shape == (2, 256, 80, 80)
    assert outputs[1].shape == (2, 256, 40, 40)
    assert outputs[2].shape == (2, 256, 20, 20)


def test_small_cls_reweight_loss():
    criterion = DFINECriterion(
        matcher=nn.Identity(),
        weight_dict={},
        losses=["vfl"],
        num_classes=3,
        small_cls_reweight=True,
        small_cls_reweight_thr_px2=1024.0,
        small_cls_reweight_gamma=0.5,
        small_cls_reweight_max_scale=2.0,
    )

    outputs = {
        "pred_logits": torch.randn(1, 4, 3),
        "pred_boxes": torch.tensor(
            [
                [
                    [0.25, 0.25, 0.08, 0.08],
                    [0.50, 0.50, 0.20, 0.20],
                    [0.65, 0.65, 0.12, 0.12],
                    [0.80, 0.80, 0.30, 0.30],
                ]
            ],
            dtype=torch.float32,
        ),
    }
    targets = [
        {
            "labels": torch.tensor([0, 1], dtype=torch.int64),
            "boxes": torch.tensor(
                [[0.26, 0.26, 0.06, 0.06], [0.51, 0.51, 0.24, 0.24]],
                dtype=torch.float32,
            ),
            "size": torch.tensor([640, 640], dtype=torch.int64),
        }
    ]
    indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]

    losses = criterion.loss_labels_vfl(outputs, targets, indices, num_boxes=2.0)
    assert "loss_vfl" in losses
    assert torch.isfinite(losses["loss_vfl"])


if __name__ == "__main__":
    test_soe_encoder_shapes()
    test_small_cls_reweight_loss()
    print("SOE smoke test passed.")
