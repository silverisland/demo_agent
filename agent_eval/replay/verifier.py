"""M06: replay the AST gate and the real L1 worker on bundled models only."""
from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from .cases import Case
from .fixtures.contracts import ENTRY, models, write_workspace


@contextmanager
def _local_model(root):
    """Isolate fixture imports and worker seeding, including between consecutive models."""
    import numpy as np
    import torch

    def packages():
        return {k: v for k, v in sys.modules.copy().items()
                if k.split(".")[0] in ("forecast_backbones", "interfaces")}

    original = packages()
    for key in original:
        del sys.modules[key]
    path, py_rng, np_rng = sys.path[:], random.getstate(), np.random.get_state()
    sys.path.insert(0, str(root))
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        sys.path[:] = path
        for key in packages():
            del sys.modules[key]
        sys.modules.update(original)


def _contract(workspace, node):
    # Same entry points as TestContractRules. The runner already isolates this group.
    from solarevo.verifiers import _l1_worker
    from solarevo.verifiers.l1_contract import PV_UNIFIED_PRESET

    spec = PV_UNIFIED_PRESET.to_dict()
    request = {"workspace": str(workspace), "model_dir": "exp_m6", "spec": spec}
    with _local_model(workspace):
        result = _l1_worker.execute(request, _l1_worker.build_batch(spec))
    if result.get("failed_check") in ("import", "config"):
        raise RuntimeError("The bundled L1 fixture could not be loaded: " + result["message"][:250])
    return result["passed"], result


def _check(workspace, source, verifier):
    from solarevo.tools import ToolContext, apply_patch, verify_and_run

    write_workspace(workspace)
    ctx = ToolContext(workspace, model_dir="forecast_backbones/exp_m6", l1_verifier=verifier)
    patch = apply_patch(ctx, file_path=ENTRY, mode="write_file", action_type="Follow-up",
                        hypothesis="Change the fixed forecasting head.", replacement=source)
    if not patch.ok:
        raise RuntimeError(f"Fixture patch failed: {patch.error['code']}")
    response = verify_and_run(ctx, mode="l1")
    if response.ok:
        return True, None
    code = response.error["code"]
    if code == "AST_SYNTAX_ERROR":
        return False, "ast"
    if code == "L1_CONTRACT_FAILED":
        return False, response.error["details"]["failed_check"]
    raise RuntimeError(f"Unexpected L1 response: {code}")


def run(root):
    # Only the two syntax labels remain interpretable without a contract verifier.
    unavailable = None
    try:
        for module in ("numpy", "torch", "yaml", "transformers.utils"):
            import_module(module)
    except ImportError as exc:
        unavailable = exc

    for category, name, stage, source in models():
        if unavailable and category != "syntax":
            raise unavailable
        with TemporaryDirectory(dir=root) as tmp:
            actual, failed_stage = _check(Path(tmp), source, None if unavailable else _contract)
        expected = stage is None
        yield Case("l1_false_reject" if expected else "l1_false_accept", name, expected, actual,
                   group={"check": category},
                   details={"scope": "syntax" if unavailable else "contract",
                            "expected_failure": stage, "failed_check": failed_stage})
