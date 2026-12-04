"""The network: three camera frames -> one shared ResNet-50 each -> concatenated features -> MLP -> one logit.

Same module layout and parameter names as class MIL in training/train_mil.py, so the released
weights load with strict=True. Batch norm is frozen (FrozenBatchNorm2d), so a time step's logit
does not depend on the other time steps in the batch.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision.ops.misc import FrozenBatchNorm2d

CAMS = ("front", "top", "wrist")
H, W = 240, 416  # every frame is resized to 416 x 240 (width x height); the aspect ratio is not kept
MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics, applied to pixels in 0..255 after scaling by 255
STD = (0.229, 0.224, 0.225)


class MIL(nn.Module):
    def __init__(self, hidden=512, dropout=0.1):
        super().__init__()
        bb = torchvision.models.resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
        bb.fc = nn.Identity()
        self.bb = bb
        self.head = nn.Sequential(nn.LayerNorm(3 * 2048), nn.Linear(3 * 2048, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):  # x: [N, 3 views, 3, H, W], normalized -> [N] logits
        n, v = x.shape[:2]
        f = self.bb(x.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        return self.head(f.float().view(n, v * 2048)).squeeze(-1)
