import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait

import mujoco
import numpy as np

from .cancellation import check_cancelled
from .stepping import advance

MAX_CANDIDATES = 256
MAX_TOTAL_STEPS = 500_000
POLL_SECONDS = 0.05


class _Stopped(Exception):
    pass


def rollout(model, data, candidates: list[list[np.ndarray]], hold_steps: int, summarize: Callable) -> list[dict]:
    local = threading.local()
    stop = threading.Event()

    def poll():
        if stop.is_set():
            raise _Stopped

    def run(index: int, segments: list[np.ndarray]) -> dict:
        poll()
        d = getattr(local, "data", None)
        d = mujoco.MjData(model) if d is None else d
        local.data = None
        mujoco.mj_copyData(d, model, data)
        executed = 0
        for ctrl in segments:
            d.ctrl[:] = ctrl
            failure = advance(model, d, hold_steps, poll)
            if failure:
                return {"index": index, "executed_steps": executed + failure.step,
                        "diverged": failure.reason, "diverged_at": failure.time}
            executed += hold_steps
        summary = summarize(d)
        local.data = d
        return {"index": index, "executed_steps": executed, "diverged": None, **summary}

    workers = min(len(candidates), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mujoco-rollout") as pool:
        futures = [pool.submit(run, i, segments) for i, segments in enumerate(candidates)]
        try:
            pending = futures
            while pending:
                check_cancelled()
                done, pending = wait(pending, timeout=POLL_SECONDS)
                for future in done:
                    future.result()
        except BaseException:
            stop.set()
            raise
        return [future.result() for future in futures]
