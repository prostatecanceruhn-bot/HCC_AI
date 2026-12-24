"""Inference models. Preserve the parameter names in the study checkpoints."""
import timm
import torch
from torch import nn
from torch.nn import functional as F

from .unet import DualUNetGated


class UNI(nn.Module):
    """Patch classifier with a 1024-dimensional UNI encoder."""

    def __init__(self, num_classes=8):
        super().__init__()
        # The full checkpoint supplies the backbone as well as the classifier.
        self.vit = timm.create_model(
            "hf-hub:MahmoodLab/uni", pretrained=False, init_values=1e-5,
            img_size=224, num_classes=0,
        )
        self.flatten = nn.Flatten()
        self.batch_norm1 = nn.BatchNorm1d(1024)
        self.fc1 = nn.Linear(1024, 128)
        self.batch_norm2 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.output_m = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.batch_norm1(self.flatten(self.vit(x)))
        x = self.batch_norm2(F.gelu(self.fc1(x)))
        x = F.gelu(self.fc2(x))
        return self.output_m(F.gelu(self.fc3(x)))


def load_model(path, device, auxiliary=False):
    """Require a complete state dictionary and fail on incompatible layers."""
    model = UNI() if auxiliary else DualUNetGated(
        in_ch1=5, in_ch2=4, num_classes=1, base_ch=64, bilinear=True
    )
    return restore(model, path, device)


def restore(model, path, device):
    """Load all parameters, including the task-specific classification head."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()},
                          strict=True)
    return model.eval().to(device)
