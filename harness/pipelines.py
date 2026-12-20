"""Pipeline contract and reference implementations.

A pipeline is anything with:
    describe() -> dict            settings to log with the run
    start(ctx)                    ctx is a PipelineContext (post records, report queue / VLM state)
    offer(frame) -> bool          NON-BLOCKING. False = refused, the harness drops and logs the frame
    drain(timeout_s) -> bool      finish queued work after the stream ends; True if everything finished
    stop()

QueuedVLMPipeline puts a queue between capture and description (Task 4) with an explicit
drop policy, and an optional gate (Task 5) that decides which frames reach the VLM.
Subclasses only implement describe_frame(frame) -> raw VLM text (+ optional timings).
"""
from __future__ import annotations

import base64
import collections
import http.client
import json
import threading
import time
import urllib.parse
from typing import Callable, Optional

import cv2

from .events import now
from .schema import ATTRS, Frame


class QueuedVLMPipeline:
    """capacity=None : unbounded queue (the baseline: every frame is accepted and waits)
       capacity=0    : no queue: accept a frame only while the VLM is idle
       capacity=k    : bounded queue; when full, drop_policy decides:
                       'reject_new'  -> refuse the new frame (harness logs it as dropped)
                       'drop_oldest' -> evict the oldest queued frame (logged here), accept the new one
       gate(frame) -> bool : frames failing the gate are consumed without calling the VLM."""

    name = "queued_vlm"

    def __init__(self, capacity: Optional[int] = None, drop_policy: str = "reject_new",
                 gate: Optional[Callable[[Frame], object]] = None, crop: bool = False,
                 res: Optional[int] = None, crop_margin: float = 0.15, jpeg_quality: int = 90):
        assert drop_policy in ("reject_new", "drop_oldest")
        self.capacity, self.drop_policy, self.gate = capacity, drop_policy, gate
        self.crop, self.res, self.crop_margin, self.q = crop, res, crop_margin, jpeg_quality
        self._q: collections.deque[Frame] = collections.deque()
        self._cv = threading.Condition()
        self._busy = False
        self._stop = False
        self.preview = None                          # optional PreviewBuffer (dashboard live view), set by run_replay.py
        self.crops = None                            # optional CropStore (picture of what the VLM saw, per call)

    def describe(self) -> dict:
        return {"name": self.name, "capacity": self.capacity, "drop_policy": self.drop_policy,
                "gated": self.gate is not None, "crop": self.crop, "res": self.res}

    def start(self, ctx):
        self.ctx = ctx
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        ctx.queue_len(0)

    def _run_gate(self, frame: Frame) -> bool:
        """Gate contract: gate(frame) -> bool  OR  (bool, info_dict).
        info may hold 'bbox' = [x0, y0, x1, y1] in pixels (used by --crop on), 'score', 'reason'.
        The gate runs on the harness thread inside offer(): keep it fast (it is logged as gate_ms)."""
        t = time.monotonic()
        out = self.gate(frame)
        passed, info = out if isinstance(out, tuple) else (out, {})
        ms = (time.monotonic() - t) * 1000
        frame.meta["gate_ms"] = ms
        if info.get("bbox") is not None:
            frame.meta["bbox"] = [int(v) for v in info["bbox"]]
        if self.preview is not None:
            try:
                self.preview.gate(frame, bool(passed), info)         # one tuple assignment; never raises into the run
            except Exception:
                pass
        self.ctx.event("gate", frame_id=frame.frame_id, media_ts=frame.media_ts, passed=bool(passed),
                       gate_ms=round(ms, 3), **{k: v for k, v in info.items() if k in ("bbox", "score", "reason")})
        return bool(passed)

    def offer(self, frame: Frame) -> bool:
        if self.preview is not None:
            self.preview.offer(frame)                # remember the pointer; encoding happens in the web thread
        if self.gate is not None and not self._run_gate(frame):
            return True                              # consumed by the gate: not a drop
        if self.gate is not None and __import__("os").environ.get("PER_TRACK") == "1":   # PER_TRACK
            trs = list(getattr(self.gate, "last_sent", None) or [])
            if len(trs) > 1:
                area = lambda t: (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1])
                trs.sort(key=area, reverse=True)
                frame.meta["bbox"] = [int(v) for v in trs[0]["box"]]   # describe the largest person only
                for t in trs[1:]:
                    self.ctx.post_output(frame, None, persons=[{k: "unknown" for k in ATTRS}], parse_ok=True,
                                         error=f"stub: logged, not described (extra track {t['tid']})")
        with self._cv:
            if self.capacity == 0:
                if self._busy or self._q:
                    return False
            elif self.capacity is not None and len(self._q) >= self.capacity:
                if self.drop_policy == "reject_new":
                    return False
                evicted = self._q.popleft()
                self.ctx.drop(evicted, "evicted_oldest")
                if __import__("os").environ.get("STUB_RECORDS") == "1":   # STUB_RECORDS: logged, not described
                    self.ctx.post_output(evicted, None, persons=[{k: "unknown" for k in ATTRS}],
                                         parse_ok=True, error="stub: logged, not described")
            frame.meta["t_enqueue"] = now()
            self._q.append(frame)
            n = len(self._q)
            self._cv.notify()
        self.ctx.queue_len(n)
        return True

    def prepare_image(self, frame: Frame):
        """Input reduction: optional crop to the gate's bbox (+margin), then resize the long side to `res`.
        Returns the image to send. Records what was done in frame.meta['prep']."""
        img, applied = frame.image, False
        bbox = frame.meta.get("bbox")
        if self.crop and bbox is not None:
            h, w = img.shape[:2]
            x0, y0, x1, y1 = bbox
            mx, my = (x1 - x0) * self.crop_margin, (y1 - y0) * self.crop_margin
            x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
            x1, y1 = min(w, int(x1 + mx)), min(h, int(y1 + my))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                img, applied = img[y0:y1, x0:x1], True
        if self.res:
            h, w = img.shape[:2]
            s = self.res / max(h, w)
            if s < 1:
                img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        frame.meta["prep"] = {"crop_applied": applied, "full_hw": list(frame.image.shape[:2]), "sent_hw": list(img.shape[:2])}
        if self.crops is not None and frame.meta.get("call_id") is not None:
            try:
                self.crops.put(frame.meta["call_id"], img)       # worker thread, ~1 ms, once per call
            except Exception:
                pass
        return img

    def _worker(self):
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._cv.wait(0.1)
                if self._stop and not self._q:
                    return
                frame = self._q.popleft()
                self._busy = True
                n = len(self._q)
            t_deq = now()
            self.ctx.queue_len(n)
            cid = self.ctx.vlm_start(frame)
            frame.meta["call_id"] = cid
            try:
                out = self.describe_frame(frame)
                raw, timings = out if isinstance(out, tuple) else (out, {})
                err = ""
            except Exception as e:                   # a crashed call is logged, never silently lost
                raw, timings, err = "", {}, f"{type(e).__name__}: {e}"
            t_call_end = now()
            self.ctx.vlm_end(cid, error=err, **timings)
            self.ctx.post_output(frame, raw, call_id=cid)
            t_post = now()
            self._log_stages(frame, cid, t_deq, t_call_end, t_post, timings)
            with self._cv:
                self._busy = False
                self._cv.notify_all()

    def _log_stages(self, frame, cid, t_deq, t_call_end, t_post, tm):
        """Time-to-post breakdown for ONE call (wall seconds; ms where noted):
        capture (entry -> sampled frame; computed in scoring) -> gate_ms -> queue_wait_s -> prep_ms
        -> http_s = [encode+prefill (prompt_ms) + decode (predicted_ms) + server_other] -> post_s.
        encode_ms (if the server/P2 reports it) splits prompt_ms into encoder and prefill; otherwise
        llama-server's prompt_ms is encoder + prefill together."""
        m = frame.meta
        st = {"call_id": cid, "frame_id": frame.frame_id, "media_ts": frame.media_ts,
              "queue_wait_s": round(t_deq - m.get("t_enqueue", t_deq), 4),
              "prep_ms": tm.get("prep_ms"), "http_s": tm.get("http_s"),
              "encode_prefill_ms": tm.get("prompt_ms"), "decode_ms": tm.get("predicted_ms"),
              "post_s": round(t_post - t_call_end, 5),
              "total_s": round(t_post - frame.wall_ts, 4)}      # offer() -> post, includes gate
        if "gate_ms" in m:
            st["gate_ms"] = round(m["gate_ms"], 3)
        if tm.get("encode_ms") is not None:
            st["encode_ms"] = tm["encode_ms"]
            if tm.get("prompt_ms") is not None:
                st["prefill_ms"] = tm["prompt_ms"] - tm["encode_ms"]
        if tm.get("http_s") is not None and tm.get("prompt_ms") is not None and tm.get("predicted_ms") is not None:
            st["server_other_ms"] = round(tm["http_s"] * 1000 - tm["prompt_ms"] - tm["predicted_ms"], 2)
        st["stage_sum_vs_total_note"] = "total_s = gate + queue_wait + call(prep+http) + post"
        self.ctx.event("stages", **st)

    def abort(self):
        """Stop button: forget every queued frame (logged as dropped 'stopped'); a call already running finishes."""
        with self._cv:
            left = list(self._q)
            self._q.clear()
            self._cv.notify_all()
        for f in left:
            self.ctx.drop(f, "stopped")
        self.ctx.queue_len(0)

    def drain(self, timeout_s: float) -> bool:
        deadline = now() + timeout_s
        with self._cv:
            while (self._q or self._busy) and now() < deadline:
                self._cv.wait(0.1)
            left = list(self._q)
            self._q.clear()
        for f in left:
            self.ctx.drop(f, "unfinished_at_end")
        return not left

    def stop(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout=5)

    def describe_frame(self, frame: Frame):
        raise NotImplementedError


class StubVLM(QueuedVLMPipeline):
    """Fake VLM for testing the harness without a model.
    service_s : seconds per call (simulates encoder + prefill + decode)
    oracle    : callable(media_ts) -> list of person dicts actually visible (from ground truth),
                so a perfect describer can be simulated; None -> always reports nobody."""
    name = "stub_vlm"

    def __init__(self, service_s: float = 1.0, oracle=None, **kw):
        super().__init__(**kw)
        self.service_s, self.oracle = service_s, oracle

    def describe(self):
        return {**super().describe(), "service_s": self.service_s}

    def describe_frame(self, frame):
        t = time.monotonic()
        img = self.prepare_image(frame)
        prep_ms = (time.monotonic() - t) * 1000
        time.sleep(self.service_s)
        persons = self.oracle(frame.media_ts) if self.oracle else []
        return json.dumps({"persons": persons}), {"stub": True, "image_hw": list(img.shape[:2]), "prep_ms": round(prep_ms, 3),
                                                  "crop_applied": frame.meta["prep"]["crop_applied"]}


class PersistentClient:
    """One keep-alive HTTP connection to llama-server (no new TCP connection per frame).
    Reconnects once if the server closed the socket. Used from the single worker thread only."""

    def __init__(self, url: str, timeout: float = 3600):
        u = urllib.parse.urlparse(url)
        self.host, self.port, self.timeout = u.hostname, u.port or 80, timeout
        self.base = u.path.rstrip("/")
        self.conn = None
        self.n_connects = 0

    def _connect(self):
        self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        self.n_connects += 1

    def post_json(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        hdr = {"Content-Type": "application/json", "Connection": "keep-alive"}
        for attempt in (0, 1):
            if self.conn is None:
                self._connect()
            try:
                self.conn.request("POST", self.base + path, body=data, headers=hdr)
                r = self.conn.getresponse()
                raw = r.read()                       # always drain, or the connection cannot be reused
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {raw[:300]!r}")
                return json.loads(raw)
            except (http.client.HTTPException, ConnectionError, OSError):
                self.close()
                if attempt == 1:
                    raise

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            finally:
                self.conn = None


class LlamaServerVLM(QueuedVLMPipeline):
    """Calls a running llama.cpp `llama-server` (started with the model and --mmproj) through its
    OpenAI-compatible /v1/chat/completions endpoint over ONE persistent connection.

    layout='system' (default, the layout Manal tests): fixed instructions in the SYSTEM message, the user
        message is just [image, "Return the JSON."]. The system prompt is the stable prefix, so with
        cache_prompt=true llama-server reuses its KV cache and only the image + 4 words are prefilled.
    layout='user' : the old layout (instructions in the same user message as the image; nothing cacheable).
    cache_prompt : sent on every request (default True). thinking: None = server default, False/True sets
        chat_template_kwargs.enable_thinking. `extra` is merged last and can override any field."""
    name = "llama_server"

    INSTRUCTIONS = ("You describe the people visible in one image from a doorway camera. Answer with JSON only, "
                    'in the form {"persons": [{' + ", ".join(f'"{a}": ...' for a in ATTRS) + "}]}. "
                    "Colours: black, white, grey, red, orange, yellow, green, blue, purple, pink, brown. "
                    'outerwear, bag, glasses: "yes" or "no". Use "unknown" if you cannot tell. '
                    'If nobody is visible answer {"persons": []}.')
    DEFAULT_PROMPT = INSTRUCTIONS            # kept for the old single-message layout / backwards compatibility
    USER_TEXT = "Return the JSON."

    def __init__(self, url: str = "http://127.0.0.1:8080", prompt: Optional[str] = None,
                 max_tokens: int = 2048, resize_long_side: Optional[int] = None, jpeg_quality: int = 90,
                 extra: Optional[dict] = None, layout: str = "system", cache_prompt: bool = True,
                 thinking: Optional[bool] = None, timeout_s: float = 3600, **kw):
        assert layout in ("system", "user")
        kw.setdefault("res", resize_long_side)
        super().__init__(jpeg_quality=jpeg_quality, **kw)
        self.url, self.prompt = url.rstrip("/"), prompt or self.INSTRUCTIONS
        self.max_tokens, self.extra = max_tokens, extra or {}
        self.layout, self.cache_prompt, self.thinking = layout, cache_prompt, thinking
        self.client = PersistentClient(self.url, timeout=timeout_s)

    @property
    def resize(self):                         # old name, still read by older scripts
        return self.res

    def describe(self):
        return {**super().describe(), "url": self.url, "max_tokens": self.max_tokens, "layout": self.layout,
                "cache_prompt": self.cache_prompt, "thinking": self.thinking,
                "resize_long_side": self.res, "prompt": self.prompt, "extra": self.extra}

    def build_body(self, b64: str) -> dict:
        img = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        if self.layout == "system":
            messages = [{"role": "system", "content": self.prompt},
                        {"role": "user", "content": [img, {"type": "text", "text": __import__("os").environ.get("USER_TEXT", self.USER_TEXT)}]}]  # USER_TEXT_ENV
        else:
            messages = [{"role": "user", "content": [img, {"type": "text", "text": self.prompt}]}]
        body = {"messages": messages, "max_tokens": self.max_tokens, "temperature": 0,
                "cache_prompt": self.cache_prompt}
        if self.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(self.thinking)}
        body.update(self.extra)
        return body

    def stop(self):
        super().stop()
        self.client.close()

    def describe_frame(self, frame):
        t = time.monotonic()
        img = self.prepare_image(frame)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.q])
        body = self.build_body(base64.b64encode(buf.tobytes()).decode())
        prep_ms = (time.monotonic() - t) * 1000
        t = time.monotonic()
        connects = self.client.n_connects
        resp = self.client.post_json("/v1/chat/completions", body)
        http_s = time.monotonic() - t
        choice = resp["choices"][0]
        msg = choice["message"]
        text = (msg.get("reasoning_content") and f"<think>{msg['reasoning_content']}</think>" or "") + (msg.get("content") or "")
        tm = resp.get("timings", {})
        return text, {"http_s": round(http_s, 3), "prep_ms": round(prep_ms, 2), "image_hw": list(img.shape[:2]),
                      "jpeg_bytes": len(buf), "crop_applied": frame.meta["prep"]["crop_applied"],
                      "new_connection": int(self.client.n_connects > connects),
                      "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                      "cache_n": tm.get("cache_n"),            # prompt tokens served from the KV cache
                      "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"),
                      "encode_ms": tm.get("encode_ms"),         # only if your server build reports it
                      "usage": resp.get("usage"),
                      # "length" = the output hit max_tokens (e.g. thinking ran out of budget before the JSON)
                      "finish_reason": choice.get("finish_reason"),
                      "truncated": choice.get("finish_reason") == "length"}
