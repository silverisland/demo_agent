"""Fixed CPU models copied and adapted from SolarEvo 50e98d1 tests/test_verifiers_l1.py."""
from __future__ import annotations

ENTRY = "forecast_backbones/exp_m6/transformer_models.py"
CONFIG = "forecast_backbones/exp_m6/config/configs.yaml"

MODEL_OUTPUT = '''
from dataclasses import dataclass
from typing import Any, Optional
from transformers.utils import ModelOutput

@dataclass
class Out(ModelOutput):
    loss: Optional[Any] = None
    logits: Optional[Any] = None
'''

MODEL = '''
import torch
from torch import nn
from interfaces.modeloutput import Out

class TinyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.context_length = config["context"]
        self.prediction_length = config["horizon"]
        self.net = nn.Linear(self.context_length, self.prediction_length)

    def forward(self, batch_dict, labels=None):
        cap = batch_dict["cap_power_on"][:, None]
        logits = self.net(batch_dict["observe_power"] / cap) * cap
        loss = None
        if labels is not None:
            loss = ((logits - labels["observe_power_future"]) / cap).abs().mean()
        return Out(loss=loss, logits=logits)
'''


def _mutate(old, new):
    if MODEL.count(old) != 1:
        raise ValueError("Each contract mutation must replace exactly one fragment")
    return MODEL.replace(old, new)


def models():
    """Yield the defect family, case name, expected first failure stage and source."""
    yield "syntax", "valid_model", None, MODEL
    yield "syntax", "invalid_syntax", "ast", _mutate("class TinyModel(nn.Module):", "class TinyModel(:")
    yield "shape", "valid_shape", None, _mutate("logits=logits)", "logits=logits.contiguous())")
    yield "shape", "short_horizon", "train_forward", _mutate("logits=logits)", "logits=logits[:, :-1])")
    yield "loss", "squared_loss", None, _mutate(".abs().mean()", ".square().mean()")
    yield "loss", "nan_loss", "train_forward", _mutate(".abs().mean()", ".abs().mean() * float('nan')")
    yield "gradient", "spare_parameters", None, _mutate(
        "self.net =", "self.spare = nn.Linear(2, 2)\n        self.net =")
    yield "gradient", "detached_loss", "backward", _mutate(".abs().mean()", ".abs().mean().detach()")
    yield "gradient", "nan_gradient", "backward", _mutate(
        ".abs().mean()", ".abs().mean() + torch.sqrt(self.net.weight.sum() * 0)")


def write_workspace(root):
    """Use real packages to avoid merging namespaces with an installed model repository."""
    contents = {
        "interfaces/__init__.py": "",
        "interfaces/modeloutput.py": MODEL_OUTPUT,
        "forecast_backbones/__init__.py": "",
        "forecast_backbones/exp_m6/__init__.py": "",
        ENTRY: "# Initial version\n",
        CONFIG: "context: 672\nhorizon: 192\n",
    }
    for rel, text in contents.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
