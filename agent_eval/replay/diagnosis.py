"""M03: known forecasts and input perturbations against the actual diagnosis routines."""
from __future__ import annotations

from ..core import finite
from .cases import Case
from .fixtures.numeric import prediction_table, probe_scenarios


def diagnosis_cases(root):
    from solarevo.diagnose.pv_diagnose import build_diagnosis

    cases = (
        ("constant_bias", {"bias": 0.05}, "overall", {"bias_pct": 5.0, "nrmse_pct": 5.0}),
        ("ramp_delay", {"lag": 2}, "cloudy_ramp", {"ramp_lag_steps": 2}),
        ("ramp_early", {"lag": -2}, "cloudy_ramp", {"ramp_lag_steps": -2}),
        ("ramp_aligned", {"lag": 0}, "cloudy_ramp", {"ramp_lag_steps": 0}),
    )
    for name, settings, regime, expected in cases:
        summary = build_diagnosis(prediction_table(**settings))["summary"]
        values = summary["regime_breakdown"].get(regime, {})
        actual = {field: values.get(field) for field in expected}
        yield Case("diagnosis_accuracy", name, expected, actual,
                   passed=actual == expected and all(finite(x) for x in actual.values()),
                   details={"regime": regime, **settings})


def _drop_matches(status, item):
    if status in ("not_measurable", "not_read"):
        return "drop" not in item
    drop = item.get("drop")
    if not finite(drop):
        return False
    return {"used": drop > 3, "unused": drop == 0, "harmful": drop < 0}[status]


def probe_cases(root):
    from solarevo.diagnose.sensitivity_probe import ProbeConfig, probe_inputs

    for scenario, model, batch, truth, issued, labels in probe_scenarios():
        result = probe_inputs(model, batch, list(labels), truth=truth, issued=issued,
                              capacity=batch["cap"], probe=ProbeConfig(mode="same_time", seed=0))
        for name, expected in labels.items():
            found = [row for row in result["inputs"] if row.get("name") == name]
            item = found[0] if len(found) == 1 else {}
            actual = item.get("status")
            details = {"name": name, "scenario": scenario, "matches": len(found),
                       "expected_status": expected, "actual_status": actual}
            if "drop" in item:
                details["drop"] = item["drop"]
            yield Case("probe_accuracy", f"{scenario}_{name}", expected, actual,
                       passed=actual == expected and _drop_matches(expected, item), details=details)
