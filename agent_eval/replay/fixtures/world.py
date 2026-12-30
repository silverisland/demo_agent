"""Offline test doubles copied and trimmed from SolarEvo tests/test_cli.py (50e98d1).

The target, data, baseline, model client and verifier replies are synthetic. The
episode orchestration, workspaces, fingerprinting and cache under test are real.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

from .runtime_fixtures import act, finish, patch, verify

KEY = "local-replay"
BASE_CODE = "class M6Model:\n    dropout = 0.1\n"
METRICS = {"ods_ultra_short": 80.0, "ods_short": 81.0, "nanwang_ultra_short": 82.0, "nanwang_short": None}


def make_config(root: Path) -> dict:
    """Build a fresh CliCase-style repository only inside the provided scratch directory."""
    root = root.resolve()
    repo = root / "target"
    repo.mkdir(parents=True)
    for name in ("pipelines", "interfaces", "docs", "eval_shell", "train_shell"):
        (repo / name).mkdir()
        (repo / name / "a.py").write_text("x = 1\n", encoding="utf-8")
    for name in ("training.py", "evaluation_metrics.py"):
        (repo / "pipelines" / name).write_text("x = 1\n", encoding="utf-8")
    model = repo / "forecast_backbones/m6"
    (model / "config").mkdir(parents=True)
    (model / "transformer_models.py").write_text(BASE_CODE, encoding="utf-8")
    (model / "config/configs.yaml").write_text("d_model: 256\n", encoding="utf-8")
    for name in ("train", "valid"):
        (root / name).mkdir()
        (root / name / "a.parquet").write_text(name, encoding="utf-8")
    (root / "runs").mkdir()
    return {
        "target_repo": str(repo), "train_dir": str(root / "train"), "valid_dir": str(root / "valid"),
        "runs_root": str(root / "runs"), "model": "scripted", "station_id": "s1", "noise_seeds": 1,
    }


class ScriptedClient:
    model = "scripted"

    def __init__(self, replies, pause=0.0):
        self.replies, self.pause = list(replies), pause
        self.requests = []
        self.tool_requests = []

    def complete(self, messages, tools):
        self.requests.append(copy.deepcopy(messages))
        self.tool_requests.append(copy.deepcopy(tools))
        if self.pause:
            time.sleep(self.pause)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply() if callable(reply) else reply


class FakeWorld:
    def __init__(self):
        self.baselines = []
        self.l2_configs = []
        self.script = lambda config: [act(patch()), act(verify("l1")), act(verify("l2")), act(finish("exp_1"))]
        self.gains = {}
        self.l1 = lambda workspace, node: (True, {"model_class": "M6"})
        self.baseline_result = {"ok": True, "metrics": METRICS}
        self.baseline_scores = lambda config: {}

    def components(self):
        from solarevo.episode import Components

        return Components(
            make_client=self.make_client,
            make_l1_verifier=lambda: self.l1,
            run_baseline=self.run_baseline,
            make_l2_verifier=self.make_l2_verifier,
            make_hpo_tuner=lambda *a, **kw: None,
            run_probe=lambda *a: {"inputs": []},
            probe_python=lambda: {"missing": [], "cuda_devices": 0},
        )

    def make_client(self, config, api_key):
        return ScriptedClient(self.script(config))

    def run_baseline(self, workspace, config):
        from solarevo.verifiers.l2_proxy_runner import L2RunResult

        self.baselines.append(config)
        metrics = {**self.baseline_result.get("metrics", {}), **self.baseline_scores(config)}
        return L2RunResult(run_dir=workspace, log_path=workspace / "log", duration_s=0.1,
                           **{**self.baseline_result, "metrics": metrics})

    def make_l2_verifier(self, config, baseline, *, on_l2_complete, pre_run_check):
        def run(workspace, node):
            pre_run_check(workspace)
            self.l2_configs.append(config)
            return True, {"metrics": baseline, "delta_gain": self.gains.get(node.exp_id, 0.01)}

        return run
