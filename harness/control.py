"""Start / Stop / restart for the dashboard buttons.

`RunController` owns ONE run at a time. `run_fn(run_no, stop_event)` does a complete run (open the source, build the
gate and pipeline, replay, close everything) and must return once `stop_event` is set. The controller only runs it
on a background thread and tracks the state shown on the page:

    ready     nothing started yet (press Start)
    running   a run is in progress
    stopping  Stop was pressed; queued frames are discarded, a VLM call already running is allowed to finish
    stopped   the run ended because of Stop            (Start works again)
    finished  the run ended by itself (video file over, --max-duration reached)   (Start works again)
    error     the run could not start or crashed (message in `error`)                (Start works again)

Every Start builds everything fresh (new gate and tracker, new queue, new run folder), so a restart never inherits
state from the run before.
"""
from __future__ import annotations

import threading
import traceback
from typing import Callable, Optional


class RunController:
    def __init__(self, run_fn: Callable[[int, threading.Event, dict], None], on_reset: Optional[Callable[[int], None]] = None,
                 sources: Optional[list] = None):
        """sources: [{"id", "label", ...}] the page offers for the next Start; the first is the default.
        run_fn(run_no, stop_event, chosen_source_dict)."""
        self.run_fn, self.on_reset = run_fn, on_reset
        self.sources = list(sources or [])
        self.source_id = self.sources[0]["id"] if self.sources else None
        self._lock = threading.Lock()
        self.state, self.run_no, self.error = "ready", 0, ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def status(self) -> dict:
        with self._lock:
            return {"state": self.state, "run_no": self.run_no, "error": self.error, "source_id": self.source_id,
                    "sources": [{"id": x["id"], "label": x["label"]} for x in self.sources]}

    def start(self, source_id: Optional[str] = None) -> tuple[bool, str]:
        with self._lock:
            if self.state in ("running", "stopping"):
                return False, f"a run is already {self.state}"
            if source_id is not None:
                if source_id not in [x["id"] for x in self.sources]:
                    return False, f"unknown source {source_id!r}"      # only the listed sources can be started
                self.source_id = source_id
            self.run_no += 1
            self.error = ""
            self._stop = threading.Event()
            if self.on_reset is not None:
                self.on_reset(self.run_no)                 # clear the table, preview and pictures
            self.state = "running"
            chosen = next((x for x in self.sources if x["id"] == self.source_id), {})
            self._thread = threading.Thread(target=self._main, args=(self.run_no, self._stop, chosen), daemon=True)
            self._thread.start()
            return True, "started"

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            if self.state != "running":
                return False, f"nothing to stop (state: {self.state})"
            self.state = "stopping"
            self._stop.set()
            return True, "stopping"

    def join(self, timeout: Optional[float] = None) -> bool:
        t = self._thread
        if t is not None:
            t.join(timeout)
            return not t.is_alive()
        return True

    def _main(self, run_no: int, stop: threading.Event, chosen: dict):
        err = ""
        try:
            self.run_fn(run_no, stop, chosen)
        except Exception as e:                              # a bad camera / missing model / dead server shows on the page
            err = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        with self._lock:
            if err:
                self.state, self.error = "error", err
            else:
                self.state = "stopped" if stop.is_set() else "finished"
