"""M01. Adapted from tests/test_verifiers_workspace.py and test_cli.py (50e98d1).

Only the machine and model replies are simulated. The workspace, snapshots,
episode configuration, baseline fingerprint and disk cache are SolarEvo's.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .cases import Case


def isolation_cases(root: Path):
    from solarevo.tools.context import SnapshotIntegrityError, ToolContext
    from solarevo.verifiers.workspace import FrozenIntegrityError, WorkspaceManager
    from .fixtures.stub_agent import make_repo, model, tree_digest, tree_files

    metric = "isolation_violations"
    source = make_repo(root / "source")
    before = tree_digest(source)
    manager = WorkspaceManager(source, root / "runs", "custom_net")
    entry = manager.mutable_rel + "/net_entry.py"

    # Keep the two real sessions open until both edits have landed. Observe
    # each copy before cleanup so that one session cannot hide a shared file.
    barrier = threading.Barrier(2, timeout=15)

    def edit(i):
        with manager.session(f"worker_{i}") as path:
            expected = tree_files(path)
            expected[entry] = model(i).encode()
            barrier.wait()
            (path / entry).write_bytes(expected[entry])
            barrier.wait()
            observed = tree_files(path)
            changed = sorted(k for k in expected.keys() | observed.keys() if expected.get(k) != observed.get(k))
            try:
                manager.verify_frozen(path)
            except FrozenIntegrityError:
                accepted = False
            else:
                accepted = True
            return changed, accepted

    with ThreadPoolExecutor(max_workers=2) as pool:
        edited = list(pool.map(edit, (2, 3)))
    for worker, (changed, accepted) in enumerate(edited, 2):
        yield Case(metric, f"parallel_{worker}", [], changed, group={"check": "cross_copy"})
        yield Case(metric, f"mutable_{worker}", True, accepted, group={"check": "legal_edit"})

    for change, relative in (("added", "pipelines/new.py"), ("deleted", "interfaces/a.py"),
                             ("modified", "pipelines/training.py")):
        with manager.session(change) as path:
            file = path / relative
            if change == "deleted":
                file.unlink()
            else:
                file.write_text("x = 9\n", encoding="utf-8")
            try:
                manager.verify_frozen(path)
            except FrozenIntegrityError as exc:
                actual = {k: getattr(exc, k) for k in ("added", "deleted", "modified") if getattr(exc, k)}
            else:
                actual = {}
        yield Case(metric, f"frozen_{change}", {change: [relative]}, actual, group={"check": "frozen"})

    with manager.session("snapshot") as path:
        ctx = ToolContext(path, model_dir=manager.mutable_rel, snapshots_root=manager.snapshots_root(path))
        live = tree_digest(path)
        (Path(ctx.lineage["exp_0"].snapshot_dir) / entry).write_text(model(9), encoding="utf-8")
        try:
            ctx.restore_snapshot("exp_0")
        except SnapshotIntegrityError:
            refused = True
        else:
            refused = False
        actual = {"refused": refused, "unchanged": live == tree_digest(path)}
    yield Case(metric, "snapshot_tampering", {"refused": True, "unchanged": True}, actual,
               group={"check": "snapshot"})
    yield Case(metric, "source_unchanged", before, tree_digest(source), group={"check": "cross_copy"})


def cache_cases(root: Path):
    from solarevo.episode import EpisodeConfig, run_episode
    from solarevo.verifiers.workspace import BaselineCache
    from .fixtures.runtime_fixtures import act, finish, score_baseline
    from .fixtures.stub_agent import ScriptedAgent
    from .fixtures.world import FakeWorld, KEY, METRICS, make_config

    def client(config, api_key):
        return ScriptedAgent(act(score_baseline()), act(finish("exp_0")))

    metric = "cache_mismatches"
    config = EpisodeConfig.from_mapping(make_config(root))
    world = FakeWorld()
    # Every actual baseline computation has its own observable result. On a
    # cache hit, use what the L2 verifier saw to identify the key it read.
    world.baseline_scores = lambda _: {"ods_short": 80.0 + len(world.baselines)}
    used = {}

    def verifier(config, baseline, **kwargs):
        used.update(baseline)
        return world.make_l2_verifier(config, baseline, **kwargs)

    components = replace(world.components(), make_client=client, make_l2_verifier=verifier)
    cache = BaselineCache(Path(config.runs_root) / "baseline_cache")
    model_file = Path(config.target_repo) / "forecast_backbones/m6/transformer_models.py"
    original = model_file.read_bytes()

    # The episode summary reports the hit, while newly persisted keys and
    # baseline callback counts independently show what was actually reused.
    initial = None
    for name, hit, settings in (
        ("cold", False, {}),
        ("repeat", True, {}),
        ("timeout_only", True, {"l2_timeout_s": 99}),
        ("station", False, {"station_id": "s2"}),
        ("split", False, {"split_group": "dev"}),
        ("training_epochs", False, {"epochs": 9}),
        ("training_seed", False, {"seed": 17}),
        ("model_content", False, {}),
        ("restored_model", True, {}),
        ("training_data", False, {}),
    ):
        if name == "model_content":
            model_file.write_bytes(original.replace(b"0.1", b"0.3"))
        elif name == "restored_model":
            model_file.write_bytes(original)
        elif name == "training_data":
            (Path(config.train_dir) / "b.parquet").write_bytes(b"more data")

        old = {p.stem for p in cache.cache_dir.glob("*.json")}
        count_before = len(world.baselines)
        used.clear()
        summary = run_episode(replace(config, episode_id=name, **settings), components, api_key=KEY)
        now = {p.stem: cache.get(p.stem) for p in cache.cache_dir.glob("*.json")}
        matches = [k for k, v in now.items() if v and v.metrics == used]
        key = matches[0] if len(matches) == 1 else None
        if name == "cold":
            initial = key
        expected = dict(baseline_cached=hit, computations=int(not hit), new_keys=int(not hit), key_ok=True)
        actual = dict(baseline_cached=summary.get("baseline_cached"), computations=len(world.baselines) - count_before,
                      new_keys=len(now.keys() - old), key_ok=key is not None and old <= now.keys()
                      and (key == initial if hit else key not in old))
        yield Case(metric, name, expected, actual, details={"fingerprint": key})

    # Four simultaneous readers of an empty key must share one computation.
    fp = cache.fingerprint(station_id="concurrent", split=config.split_group,
                           data_files={"train": [config.train_dir]}, proxy_config={"epochs": 3},
                           model_dir=model_file.parent)
    gate = threading.Barrier(4, timeout=15)
    calls = []

    def compute():
        calls.append(1)
        time.sleep(0.04)
        return METRICS, {}

    def get(_):
        gate.wait()
        entry = cache.get_or_compute(fp, compute)
        return entry.fingerprint == fp and entry.metrics == METRICS

    with ThreadPoolExecutor(max_workers=4) as pool:
        readers = list(pool.map(get, range(4)))
    yield Case(metric, "concurrent", {"computations": 1, "correct_reads": 4},
               {"computations": len(calls), "correct_reads": sum(readers)})
