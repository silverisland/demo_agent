"""In-memory fixtures adapted from SolarEvo 50e98d1.

Sources: tests/test_pv_diagnose.py (clear_sky, cloudy_sky, make_frame)
and tests/test_sensitivity_probe.py (TestCore). No Parquet files or checkpoints.
"""
from __future__ import annotations


def prediction_table(*, bias=0.0, lag=None):
    """72 hourly forecasts of 192 quarter-hours, at a 50 kW station."""
    import numpy as np
    import pandas as pd

    weather = np.random.default_rng(0).permutation(np.tile([1.0, 0.25, 0.7, 0.1, 0.9, 0.4], 200))

    def power(minutes):
        clear = 0.8 * np.clip(np.sin((minutes % 1440 - 360) / 720 * np.pi), 0, None)
        return clear if lag is None else clear * weather[minutes // 90]

    rows = []
    for hour, issued in enumerate(pd.date_range("2026-06-01", periods=72, freq="60min")):
        minutes = hour * 60 + 15 * np.arange(1, 193)
        rows.append(dict(station="A", timestamp_win=issued, cap=50.0,
                         observe_power_future=50 * power(minutes),
                         observe_power_predict=50 * (power(minutes - (lag or 0) * 15) + bias)))
    return pd.DataFrame(rows)


def probe_scenarios():
    """Controlled signals, independent labels and the sign expected after a perturbation."""
    import numpy as np
    import torch

    days = 24
    rng = np.random.default_rng(0)
    start = np.datetime64("2026-05-01T00:00")
    issued = start + np.arange(4 * days) * np.timedelta64(6, "h")
    weather = np.repeat(rng.uniform(0.2, 1.0, days + 2), 96)
    hours = np.arange(len(weather)) / 4
    clear = np.clip(np.sin((hours % 24 - 6) / 12 * np.pi), 0, None)
    first = ((issued - start) / np.timedelta64(15, "m")).astype(int)
    index = first[:, None] + 1 + np.arange(96)
    ghi = (clear * weather)[index]
    batch = {
        "ghi": torch.tensor(1000 * ghi, dtype=torch.float32),
        "temp": torch.tensor(rng.normal(20, 5, ghi.shape), dtype=torch.float32),
        "wind": torch.tensor(rng.normal(5, 1, ghi.shape), dtype=torch.float32),
        "cap": torch.full((len(issued),), 50.0),
    }
    truth = 50 * ghi

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([0.05, 0.0]))
            self.dropout = torch.nn.Dropout(0.5)

        def forward(self, batch_dict, labels=None):
            return self.dropout(self.weight[0] * batch_dict["ghi"] + self.weight[1] * batch_dict["temp"])

    class Backwards(torch.nn.Module):
        def forward(self, batch_dict, labels=None):
            sunny = batch_dict["ghi"].amax(dim=1, keepdim=True) / 1000
            return 50 * batch_dict["clock"] * (1.2 - sunny)

    yield "linear", Linear(), batch, truth, issued, {"ghi": "used", "temp": "unused", "wind": "not_read"}
    clock = torch.tensor(clear[index], dtype=torch.float32)
    yield "backwards", Backwards(), dict(batch, clock=clock), truth, issued, {"ghi": "harmful"}
    # One day of distinct issue times gives the same-time probe no eligible partners.
    isolated = start + np.arange(len(issued)) * np.timedelta64(15, "m")
    yield "no_partner", Linear(), batch, truth, isolated, {"ghi": "not_measurable"}
