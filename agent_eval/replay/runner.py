"""Public replay entry point. SolarEvo and fixture models load only in the child."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .report import summarize
from .worker import MODULES

ROOT = Path(__file__).resolve().parents[1]


def replay(batch_id, revision, *, modules=MODULES, tokenizer=None):
    if sys.version_info < (3, 11):
        raise ValueError("SolarEvo 回放需要 Python 3.11 或更新版本")
    if not modules or not set(modules).issubset(MODULES):
        raise ValueError("请指定有效的回放模块")
    modules = [m for m in MODULES if m in modules]
    if tokenizer is not None:
        tokenizer = Path(tokenizer).expanduser().resolve()
        if "M02" not in modules or not tokenizer.is_dir():
            raise ValueError("--tokenizer 需要选中 M02 并提供本地分词器目录")
    request = dict(modules=modules, tokenizer=str(tokenizer) if tokenizer else None)
    with TemporaryDirectory(dir=ROOT, prefix=".replay-") as tmp:
        env = os.environ.copy()
        paths = [str(ROOT.parent)] + [os.path.abspath(p) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1", TMPDIR=tmp,
                   TMP=tmp, TEMP=tmp, XDG_CACHE_HOME=tmp, MPLCONFIGDIR=tmp, TORCH_HOME=tmp,
                   HF_HOME=tmp, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
        for key in ("OPENAI_API_KEY", "HF_TOKEN", "ANTHROPIC_API_KEY"):
            env.pop(key, None)
        try:
            proc = subprocess.run([sys.executable, "-B", "-m", "agent_eval.replay.worker"],
                                  cwd=tmp, env=env, input=json.dumps(request), capture_output=True,
                                  encoding="utf-8", timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("回放进程超过 180 秒，未生成结果") from exc
        if proc.returncode:
            raise ValueError(f"回放进程异常退出 {proc.returncode}，{proc.stderr[-800:]}")
        data = json.loads(proc.stdout)
    return summarize(batch_id, revision, modules, data,
                     tokenizer=tokenizer.name if tokenizer else None)
