import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from .stepping import advance

MAX_CANDIDATES = 256
MAX_TOTAL_STEPS = 500_000


def rollout(model, data, candidates: list[list[np.ndarray]], hold_steps: int, summarize: Callable) -> list[dict]:
    local = threading.local()

    def run(indexed) -> dict:
        index, segments = indexed
        if not hasattr(local, "data"):
            local.data = mujoco.MjData(model)
        d = local.data
        mujoco.mj_copyData(d, model, data)
        executed, reason = 0, None
        for ctrl in segments:
            d.ctrl[:] = ctrl
            steps, reason = advance(model, d, hold_steps)
            executed += steps
            if reason:
                break
        result = {"index": index, "executed_steps": executed, "diverged": reason}
        return result if reason else {**result, **summarize(d)}

    workers = min(len(candidates), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mujoco-rollout") as pool:
        return list(pool.map(run, enumerate(candidates)))
