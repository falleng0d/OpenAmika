"""OpenAmika vision service — small local VLM describing the camera feed in real time.

Headless port of the Amika_Streaming_VLM program (same pipeline, no Gradio, no Ollama):
it subscribes to the speech gateway's /ws/vlm_feed relay (binary JPEG frames +
{"type":"prompt_update"} JSON), runs a pipelined describe loop, and serves the result:

    GET /api/latest  -> {"description": str, "fps": float, "ok": true, "screen": str}
    GET /api/health  -> {"ok": bool, "model": str, "model_loaded": bool, "running": bool}

The feed carries two kinds of pictures (SOURCES): the camera's, and a screen the person shares.
A frame is the camera's unless the message right before it was {"type":"frame","source":"screen"};
with "first": true in that message the source has just come on: what was seen there before is
forgotten, and this frame is described whatever it shows.
"prompt_update" brings the camera's prompt ("prompt") and the screen's ("prompts": {"screen": ...}), and
"with_her" names the sources whose pictures can show her herself (["screen"]: she stands on the shared desktop).
Each kind has its own newest frame, its own change gate and its own description: "description" is
what the camera shows and "screen" what the shared screen shows. With both on, they take turns on
the GPU. A screen is mostly small things, so its frames stay larger and get a larger pixel budget,
and its change gate looks at small places too (GATES). The service asks the feed for the screen's
frames by name (?sources=camera,screen): a subscriber that does not ask gets the camera's only.

It answers only requests addressed to this PC by a loopback name (Host localhost, 127.0.0.1
or [::1], any port), the way the launcher and the speech gateway call it; any other Host gets
400. A page from another site that points its own name at 127.0.0.1 (DNS rebinding) sends
that name, so it can never read what the camera sees.

Ships with small transformers-native models only (the original defaulted to a 30B via
Ollama; these run on one consumer GPU next to the rest of the stack):

    qwen3-vl-2b     Qwen/Qwen3-VL-2B-Instruct        (~4.3 GB bf16, zh/en/ja — default:
                    newest small Qwen, ~0.7 s/description on an RTX 5090)
    qwen3-vl-4b     Qwen/Qwen3-VL-4B-Instruct        (~9 GB bf16; sharper, but decoded
                    ~6 tok/s on torch 2.10+cu128 here — try on your own stack)
    qwen2.5-vl-3b   Qwen/Qwen2.5-VL-3B-Instruct      (~7.6 GB bf16, the previous default)
    smolvlm2-2.2b   HuggingFaceTB/SmolVLM2-2.2B-Instruct        (~5 GB bf16, EN-centric)
    smolvlm2-500m   HuggingFaceTB/SmolVLM2-500M-Video-Instruct  (~1.2 GB bf16, tiny)

The default, qwen3-vl-2b, is pinned: scripts/default_models.manifest.json names its commit
and the size and SHA-256 of each file it reads, and it loads from exactly that snapshot of the
Hugging Face cache, offline, after scripts/setup_core.py checked it (and downloaded and
checked what was missing, unless HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE is set; a pinned
file whose bytes differ is deleted and downloaded again); it never falls back to the
repository's main branch. A
file or folder there that the commit does not have (a processor_config.json, say, whose chat
template transformers would use) is moved out of it first, into
models--Qwen--Qwen3-VL-2B-Instruct/openamika-set-aside/<commit>/ (moved, not deleted: the
cache is shared); offline, it stops the load instead, and nothing is written (not even the
ledger of the hashes made). The other models are not pinned: they load by name, from main.

Launch (normally done by launch.py from the `vision` block in settings.json):
    python vlm_service.py --port 8014 --feed-url ws://127.0.0.1:53000/ws/vlm_feed
    python vlm_service.py --download --model qwen3-vl-2b     # fetch the weights now (scripts/setup_core.py)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
import urllib.parse
from collections import deque
from pathlib import Path
from typing import Any, Optional

# Heavy imports happen in main()/load() so --check stays fast.

ROOT = Path(__file__).resolve().parent.parent
# The pinned files' hashes already made, remembered by size and modification time in the file the setup keeps for
# this environment (envs/vision), so a start after the setup does not hash 4.3 GB again.
VERIFIED = ROOT / "envs" / "vision" / "openamika-verified.json"
LOCAL_NAMES = ("localhost", "127.0.0.1", "::1")      # the Host names this service answers, with any port


def local_host(value) -> bool:
    """True when a request's Host header names this PC by a loopback name: localhost, 127.0.0.1 or [::1], any port.
    A page from another site that makes its own name resolve to 127.0.0.1 sends that name instead; a request without
    a Host is refused too."""
    if not value:
        return False
    try:
        return urllib.parse.urlsplit("//" + value).hostname in LOCAL_NAMES
    except ValueError:
        return False


class LocalHostOnly:
    """ASGI middleware around the app: a request whose Host is not this PC's loopback name (see local_host) gets 400,
    and a WebSocket handshake with one is refused before it is accepted. Plain ASGI messages, so it works with
    whichever Starlette the vision environment has."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            host = next((v.decode("latin-1") for k, v in scope.get("headers") or () if k == b"host"), None)
            if not local_host(host):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                    return
                body = b"this service answers requests to 127.0.0.1 or localhost only"
                await send({"type": "http.response.start", "status": 400,
                            "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                                        (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def offline() -> bool:
    """The Hugging Face libraries are told to stay offline (HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE, read as they read
    them): then nothing is downloaded here either."""
    return any(os.environ.get(key, "").strip().upper() in ("1", "ON", "YES", "TRUE")
               for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


def pinned_snapshot(repo: str) -> Optional[str]:
    """The snapshot folder of the default model at the commit OpenAmika pins, every file in it checked against its
    pinned size and SHA-256, and nothing else in it that a loader may read (a file or folder the commit does not
    have; unless offline, that is set aside and what is missing or different is downloaded and checked first;
    offline, nothing is written). None for a model without a pin. Raises when a pinned file is missing or different
    and cannot be downloaded, or when something the commit does not have is there and stays (offline, or it cannot be
    moved). scripts/setup_core.py does it, so the setup and this service check the same files the same way."""
    found = setup_core().pinned_snapshot(repo, VERIFIED, fetch=not offline())
    return str(found[0]) if found else None


def setup_core():
    """scripts/setup_core.py (standard library only): the pinned snapshots, and where the Hugging Face cache is."""
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.append(scripts)
    import setup_core as module
    return module


DEFAULT_PROMPT_ZH = (
    "请用一到两句简洁的话描述这张图片中的内容。"
    "请聚焦主要主体、其动作以及环境。只输出描述本身，不要开场白。"
)
DEFAULT_SCREEN_PROMPT_ZH = (
    "这是一张电脑屏幕的截图。请用一到两句简洁的话描述屏幕上的内容："
    "打开的是什么应用或页面，上面正在发生什么。只输出描述本身，不要开场白。"
)

# The pictures the feed carries: the camera's, and a screen the person shares. The camera keeps the small picture
# and the small pixel budget of the original service (a room and a person need no more, and it keeps latency low).
# A screen is mostly small things (windows, text): its frames stay larger and the model reads more pixels of them.
SOURCES = ("camera", "screen")
FRAME_LIMITS = {"camera": (640, 480), "screen": (1280, 1280)}      # (width, height) a frame is shrunk to fit
CAMERA_PIXELS = {"min_pixels": 28 * 28 * 4, "max_pixels": 28 * 28 * 128}
SCREEN_PIXELS = {"min_pixels": 28 * 28 * 4, "max_pixels": 28 * 28 * 768}
# The ways to give ONE processor call the screen's budget, the newer first. transformers 5.22 takes min_pixels and
# max_pixels per call and says it will stop in 5.23 ("pass size=..."); with a processor loaded the way this one is,
# its size= per call changes nothing yet. So no way is trusted: the first screen frame tries them and keeps the one
# that really makes the picture larger (SmallVLM._screen_inputs).
SCREEN_BUDGETS = ({"size": {"shortest_edge": SCREEN_PIXELS["min_pixels"], "longest_edge": SCREEN_PIXELS["max_pixels"]}},
                  dict(SCREEN_PIXELS))
DEFAULT_PROMPTS = {"camera": DEFAULT_PROMPT_ZH, "screen": DEFAULT_SCREEN_PROMPT_ZH}
# When a source's picture counts as changed (InferenceLoop._frame_new). The camera: the original gate, the mean
# difference of a small gray signature against --change-threshold. On a screen the changes that matter are small
# places (a line typed, a message in a chat): they move that mean by 0.1 to 1.5 and would never be described. So the
# screen has a finer signature, read in tiles as well ("tile": the largest tile's mean difference that counts; on
# drawn screens a typed sentence gives 3, a new line of code 4, a new chat message over 60, a blinking caret 0.6 and
# the mouse pointer under 2). A change in "many" tiles or more is a new picture at once (a new chat message moves 13
# of the 144, another window all of them). A change in fewer (a typed line, and on some screens the pointer or a
# block cursor, which reach 3 to 5 in one tile) is a new picture at most every "small_s" seconds, so that a pointer
# that keeps moving does not keep the GPU busy. And a slow second look: after "again_s" seconds any change of
# "again_tile" or more counts, so a single typed word is seen a little later and a still screen costs nothing.
# While she stands on the shared desktop herself (her desktop window; the gateway says so, State.with_her), a part of
# the screen that never rests is no news either: she breathes, blinks and gestures, 5 to 10 tiles, always the same 11,
# which made every second a new picture of a desktop on which nothing happened. So a tile that changed by "step" or
# more in at least half of the last "steps" pictures, from one to the next, is restless (InferenceLoop._step), and
# restless tiles count neither as many nor as a small change: the slow second look sees them. Two cases are left as
# they were: up to "few" of them (a line being typed, a caret, the pointer: small changes, every "small_s"), and more
# than "most" (a film, a game, scrolling: the picture itself). Between "part" and "most" (a player in a page) they
# count as a small change.
GATES = {"camera": {"size": (64, 48)},
         "screen": {"size": (160, 90), "tiles": (16, 9), "tile": 2.5, "many": 6, "small_s": 4.0,
                    "again_s": 10.0, "again_tile": 0.4,
                    "restless": {"steps": 6, "known": 4, "step": 1.2, "few": 4, "part": 24, "most": 57}}}


def image_patches(inputs) -> Optional[int]:
    """How many image patches a processor's output has for its one picture (None when it does not say)."""
    try:
        grid = inputs["image_grid_thw"]
        t, h, w = (grid.tolist() if hasattr(grid, "tolist") else grid)[0]
        return int(t) * int(h) * int(w)
    except Exception:
        return None

MODELS = {
    "qwen3-vl-4b": ("Qwen/Qwen3-VL-4B-Instruct", "qwen"),
    "qwen3-vl-2b": ("Qwen/Qwen3-VL-2B-Instruct", "qwen"),
    "qwen2.5-vl-3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "qwen"),
    "smolvlm2-2.2b": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "smol"),
    "smolvlm2-500m": ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "smol"),
}


# ---------------------------------------------------------------------------
# Model backend (one class covers all three repos via Auto* APIs)
# ---------------------------------------------------------------------------

class SmallVLM:
    def __init__(self, key: str, device: str = "cuda", max_tokens: int = 60):
        self.key = key
        self.repo, self.family = MODELS[key]
        self.device = device
        self.max_tokens = max_tokens
        self._model = None
        self._processor = None
        self._templates: dict = {}              # prompt -> its chat text (the camera's and the screen's take turns)
        self._screen_budget: Optional[dict] = None      # the way that gives a screen its budget; {} = none does

    @staticmethod
    def _cached_snapshot(repo: str) -> bool:
        """Is a snapshot of `repo` in the local Hugging Face cache? A plain filesystem check, made before the
        Hub libraries are imported (their offline switch is read at import time). The cache is where the setup put
        the model: setup_core.hub_cache finds it as huggingface_hub does (HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE,
        HF_HOME, XDG_CACHE_HOME, else ~/.cache/huggingface/hub)."""
        return setup_core().hf_cached(repo) is not None

    def load(self):
        import os
        import torch

        # the default model: its pinned snapshot folder, every file checked (None for the others, loaded by name)
        snapshot = pinned_snapshot(self.repo)
        cached = bool(snapshot) or self._cached_snapshot(self.repo)
        if cached:
            # The model is in the local cache: never ask the Hub. `local_files_only` alone was not enough —
            # transformers still sent a HEAD for processor_config.json, one reset connection closed the Hub
            # client, and the RuntimeError that followed killed the service (2026-10-31, 2026-11-02).
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from transformers import AutoProcessor, AutoModelForImageTextToText

        source = snapshot or self.repo
        kwargs = {}
        if self.family == "qwen":
            # same small pixel budget as the original service — keeps latency low
            kwargs = dict(CAMERA_PIXELS)
        try:
            self._processor = AutoProcessor.from_pretrained(source, local_files_only=cached, **kwargs)
            self._model = AutoModelForImageTextToText.from_pretrained(
                source, dtype=torch.bfloat16, local_files_only=cached
            )
        except Exception as error:
            if not cached or snapshot:
                raise           # the pinned model never goes back to its repository's main branch
            # the cache turned out incomplete: go online once (flip the switch the libraries read at import)
            print(f"[vlm] {self.repo} could not load from the local cache ({type(error).__name__}: {str(error)[:120]}); downloading", flush=True)
            for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
                os.environ.pop(key, None)
            try:
                import huggingface_hub.constants as hub_constants
                hub_constants.HF_HUB_OFFLINE = False
            except Exception:
                pass
            self._processor = AutoProcessor.from_pretrained(self.repo, **kwargs)
            self._model = AutoModelForImageTextToText.from_pretrained(self.repo, dtype=torch.bfloat16)
        self._model = self._model.to(self.device)
        self._model.eval()

    def unload(self):
        import torch
        self._model = self._processor = None
        self._templates = {}
        gc.collect()
        torch.cuda.empty_cache()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _template(self, prompt: str) -> str:
        text = self._templates.get(prompt)
        if text is None:
            messages = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if len(self._templates) >= 8:       # a prompt changes with every sentence she speaks: keep a few
                self._templates.clear()
            self._templates[prompt] = text
        return text

    def preprocess(self, image, prompt: str, source: str = "camera") -> Any:
        text = self._template(prompt)
        if source == "screen" and self.family == "qwen":
            return self._screen_inputs(text, image)
        return self._processor(text=[text], images=[image], return_tensors="pt")

    def _screen_inputs(self, text: str, image) -> Any:
        """A shared screen: more pixels than the processor was loaded with (the camera's budget). Which way of
        asking gives them is found out once (_find_screen_budget)."""
        if self._screen_budget is None:
            self._find_screen_budget(text, image)
        if self._screen_budget is not None:
            return self._processor(text=[text], images=[image], return_tensors="pt", **self._screen_budget)
        for budget in SCREEN_BUDGETS:           # not found out yet: asked for in the first way that is taken
            try:
                return self._processor(text=[text], images=[image], return_tensors="pt", **budget)
            except Exception:
                continue
        return self._processor(text=[text], images=[image], return_tensors="pt")

    def _find_screen_budget(self, text: str, image) -> None:
        """Sets _screen_budget to the first way that gives a large picture more image patches than a plain call,
        or to {} when none does, and says once what it found. A way the installed transformers does not know
        (TypeError) or ignores (no more patches) is not used. It stays None when that cannot be told now: no picture
        large enough to tell (the screen's own, else a blank one from Pillow), or a way that failed for another
        reason."""
        width, height = getattr(image, "size", (0, 0))
        probe = image
        if width * height < 2 * CAMERA_PIXELS["max_pixels"]:
            try:
                from PIL import Image
                probe = Image.new("RGB", (1280, 720))
            except Exception:
                return
        try:
            base = image_patches(self._processor(text=[text], images=[probe], return_tensors="pt"))
        except Exception:
            return
        if base is None:
            return
        unsure = False
        for budget in SCREEN_BUDGETS:
            try:
                patches = image_patches(self._processor(text=[text], images=[probe], return_tensors="pt", **budget))
            except TypeError:
                continue
            except Exception:
                unsure = True
                continue
            if (patches or 0) > base:
                self._screen_budget = budget
                print(f"[vlm] a shared screen is read with up to {patches} image patches "
                      f"(the camera's budget gives {base}), asked for with {', '.join(budget)}", flush=True)
                return
        if not unsure:
            self._screen_budget = {}
            print("[vlm] this transformers gives a call no larger pixel budget: a shared screen is read at the "
                  f"camera's size ({base} image patches)", flush=True)

    def generate(self, inputs: Any) -> str:
        import torch
        inputs = inputs.to(self.device)
        input_len = inputs.input_ids.shape[1]
        with torch.inference_mode():
            out = self._model.generate(
                **inputs, max_new_tokens=self.max_tokens, do_sample=False
            )
        text = self._processor.decode(out[0, input_len:], skip_special_tokens=True).strip()
        if "Assistant:" in text:                       # SmolVLM chat-template artifact
            text = text.split("Assistant:")[-1].strip()
        return text


class ModalVLM:
    """Same local feed contract, with inference on the private Modal voice worker."""

    def __init__(self, key: str):
        if key != "qwen3-vl-2b":
            raise ValueError("Modal vision supports only qwen3-vl-2b")
        self.key = key
        self.repo = MODELS[key][0]
        self.is_loaded = False
        self.worker = None

    def load(self):
        import modal
        self.worker = modal.Cls.from_name("openamika-tts", "Voice")()

    def preprocess(self, image, prompt: str, source: str = "camera"):
        """Both sources use the deployed worker's JPEG and prompt interface."""
        import io
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=85)
        return output.getvalue(), prompt

    def generate(self, inputs) -> str:
        description = self.worker.describe.remote(*inputs)
        self.is_loaded = True
        return description


# ---------------------------------------------------------------------------
# Shared state + feed subscriber + inference loop (ported, trimmed)
# ---------------------------------------------------------------------------

class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.descriptions = {source: "" for source in SOURCES}     # the newest description of each kind of picture
        self.fps = 0.0
        self.running = False
        self._timestamps: deque = deque(maxlen=120)
        self.prompts: dict = {source: None for source in SOURCES}  # live prompts from the gateway
        self.with_her: frozenset = frozenset()  # the sources whose pictures can show her herself, as the gateway says
        self.epochs = {source: 0 for source in SOURCES}            # how often each source came on (restart)
        self.feed_connected = False
        self.frames_seen = 0

    @property
    def description(self) -> str:
        """What the camera shows (GET /api/latest "description")."""
        return self.descriptions["camera"]

    def restart(self, source: str) -> None:
        """The source has just come on again: what was seen there before is forgotten, and a description still on
        its way from before will not be kept (push, epoch)."""
        with self.lock:
            self.descriptions[source] = ""
            self.epochs[source] += 1

    def epoch(self, source: str) -> int:
        with self.lock:
            return self.epochs[source]

    def push(self, description: str, source: str = "camera", epoch: Optional[int] = None):
        now = time.perf_counter()
        with self.lock:
            if epoch is not None and epoch != self.epochs[source]:
                return                          # of a picture from before the source came on again
            self.descriptions[source] = description
            self._timestamps.append(now)
            cutoff = now - 3.0
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()
            elapsed = now - self._timestamps[0] if len(self._timestamps) > 1 else 0.0
            self.fps = (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0

    def get_prompt(self, fallback: str, source: str = "camera") -> str:
        with self.lock:
            return self.prompts[source] if self.prompts[source] else fallback

    def set_prompt(self, prompt: str, source: str = "camera"):
        with self.lock:
            self.prompts[source] = prompt


class FeedSubscriber:
    """JPEG frames from the gateway relay WebSocket; reconnects forever. It keeps the newest frame of each kind
    (SOURCES): a frame is the camera's unless the message right before it named another source."""

    def __init__(self, state: State, ws_url: str, limits: Optional[dict] = None):
        self._state = state
        # asked for by name: the gateway sends a screen's frames only to a subscriber that knows them
        self._ws_url = ws_url + ("&" if "?" in ws_url else "?") + "sources=" + ",".join(SOURCES)
        self._limits = dict(FRAME_LIMITS, **(limits or {}))
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest: dict = {source: None for source in SOURCES}
        self._next_source = "camera"            # whose picture the next binary message is
        self._next_first = False                # ... and whether its source has just come on

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._main, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def get_frame_np(self, source: str = "camera"):
        with self._lock:
            return self._latest[source]

    def on_text(self, raw: str) -> None:
        """A JSON message of the feed: her prompts, or the source of the frame that follows. Anything else is
        skipped."""
        try:
            msg = json.loads(raw)
        except ValueError:
            return
        if not isinstance(msg, dict):
            return
        if msg.get("type") == "prompt_update":
            if msg.get("prompt"):
                self._state.set_prompt(msg["prompt"])
            prompts = msg.get("prompts") if isinstance(msg.get("prompts"), dict) else {}
            for source in SOURCES:
                if source != "camera" and prompts.get(source):
                    self._state.set_prompt(str(prompts[source]), source)
            with_her = msg.get("with_her") if isinstance(msg.get("with_her"), list) else []
            self._state.with_her = frozenset(source for source in SOURCES if source in with_her)
        elif msg.get("type") == "frame":
            self._next_source = msg.get("source") if msg.get("source") in SOURCES else "camera"
            self._next_first = msg.get("first") is True

    def on_frame(self, raw: bytes) -> None:
        """A binary message: one JPEG picture of the source named right before it (the camera's without a name).
        The first picture of a source that has just come on: the picture and the description from before go first
        (the old picture, then the description and the epoch: InferenceLoop.preprocess_once reads them the other
        way round, so it never takes the old picture for the new time)."""
        source, self._next_source = self._next_source, "camera"
        first, self._next_first = self._next_first, False
        if first:
            with self._lock:
                self._latest[source] = None
            self._state.restart(source)
        rgb = self.decode(raw, source) if raw else None
        if rgb is None:
            return
        with self._lock:
            self._latest[source] = rgb
        self._state.frames_seen += 1

    def decode(self, raw: bytes, source: str):
        """JPEG bytes as an RGB array no larger than the source's limit; None when they are no picture."""
        import cv2
        import numpy as np

        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        width, height = self._limits[source]
        if w > width or h > height:
            scale = min(width / w, height / h)
            rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_AREA)
        return rgb

    def _main(self):
        import websocket

        delay = 0.5
        while self._running:
            ws = None
            try:
                ws = websocket.create_connection(self._ws_url, timeout=5)
            except Exception:
                self._state.feed_connected = False
                time.sleep(delay)
                delay = min(delay * 1.5, 5.0)
                continue
            delay = 0.5
            self._state.feed_connected = True
            self._next_source, self._next_first = "camera", False   # a name from the connection before names nothing here
            print(f"[feed] connected to {self._ws_url}", flush=True)
            try:
                ws.settimeout(2.0)
                while self._running:
                    try:
                        raw = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    except Exception:
                        break
                    if isinstance(raw, str):
                        self.on_text(raw)
                    else:
                        self.on_frame(raw)
            finally:
                self._state.feed_connected = False
                try:
                    ws.close()
                except Exception:
                    pass
            if self._running:
                time.sleep(0.5)


class InferenceLoop:
    """Preprocess (CPU) and generate (GPU) run in parallel; stale frames are dropped.
    A small grayscale diff gates inference so a static scene costs nothing.

    Each source (the camera, a shared screen) has its own gate and one waiting place for its newest preprocessed
    frame. Only a newer frame of the SAME source replaces it, so a still screen is described although the camera
    keeps moving, and with both waiting the GPU takes them in turns."""

    def __init__(self, model: SmallVLM, feed: FeedSubscriber, state: State,
                 prompt: str, max_dps: float, change_threshold: float):
        self._model = model
        self._feed = feed
        self._state = state
        self._prompts = dict(DEFAULT_PROMPTS, camera=prompt)    # used until the gateway has sent hers
        self.max_dps = max_dps
        self.change_threshold = change_threshold
        self._waiting: dict = {}                # source -> (its newest preprocessed frame, its epoch), not yet on the GPU
        self._ready = threading.Condition()
        self._turn = 0                          # the source the GPU takes first when more than one waits
        self._last_sig: dict = {}
        self._looked: dict = {}                 # source -> when its last picture went to the model (time.monotonic)
        self._failed: set = set()               # sources whose last description failed on the GPU: looked at again
        self._before: dict = {}                 # source -> (its newest frame, that frame's signature)
        self._steps: dict = {}                  # source -> which tiles changed from one frame to the next, the last few
        self._epochs: dict = {}                 # source -> the epoch its change gate belongs to

    def start(self):
        self._state.running = True
        threading.Thread(target=self._preprocess_loop, daemon=True).start()
        threading.Thread(target=self._generate_loop, daemon=True).start()

    def _signature(self, rgb, source: str = "camera"):
        import cv2
        small = cv2.resize(rgb, GATES[source]["size"], interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    @staticmethod
    def _tiles(sig, other, gate):
        """The mean difference of two signatures in each tile of the gate, or None when it has no tiles that fit."""
        import numpy as np
        if not gate.get("tiles") or sig.shape != other.shape:
            return None
        cols, rows = gate["tiles"]
        height, width = sig.shape
        if height % rows or width % cols:
            return None
        diff = np.abs(sig.astype("int16") - other.astype("int16"))
        return diff.reshape(rows, height // rows, cols, width // cols).mean(axis=(1, 3))

    def _step(self, rgb, source: str):
        """The signature of a source's newest frame. A frame that was not looked at before also says which tiles have
        changed since the one before it (GATES "restless")."""
        before = self._before.get(source)
        if before is not None and before[0] is rgb:
            return before[1]                    # the same frame again: only time has passed
        sig = self._signature(rgb, source)
        self._before[source] = (rgb, sig)
        rule = GATES[source].get("restless")
        if rule and before is not None:
            tiles = self._tiles(sig, before[1], GATES[source])
            if tiles is None:                   # a screen of another shape: nothing of the old one counts
                self._steps.pop(source, None)
            else:
                self._steps.setdefault(source, deque(maxlen=rule["steps"])).append(tiles >= rule["step"])
        return sig

    def _restless(self, source: str):
        """The tiles of a source that never rest, and what a change in them counts as: "small" or "none" (GATES).
        None when no tile is treated apart, and always where she cannot be in the picture."""
        import numpy as np
        rule, steps = GATES[source].get("restless"), self._steps.get(source)
        if not rule or source not in self._state.with_her or steps is None or len(steps) < rule["known"]:
            return None
        restless = np.stack(steps).mean(axis=0) >= 0.5
        count = int(restless.sum())
        if count <= rule["few"] or count > rule["most"]:
            return None
        return restless, "none" if count <= rule["part"] else "small"

    def _frame_new(self, sig, source: str = "camera") -> bool:
        """Is this picture new against the last one of its source that went to the model? (GATES)"""
        import numpy as np
        last = self._last_sig.get(source)
        if last is None or last.shape != sig.shape:
            return True
        gate = GATES[source]
        tiles = self._tiles(sig, last, gate)
        if tiles is None:
            diff = np.abs(sig.astype("int16") - last.astype("int16"))
            return float(diff.mean()) >= self.change_threshold
        apart = self._restless(source)
        calm = tiles if apart is None else np.where(apart[0], 0.0, tiles)
        if float(calm.mean()) >= self.change_threshold:
            return True
        changed = int((calm >= gate["tile"]).sum())
        if changed >= gate["many"]:
            return True
        waited = time.monotonic() - self._looked.get(source, 0.0)
        small = changed or (apart is not None and apart[1] == "small" and bool((tiles >= gate["tile"]).any()))
        if small and waited >= gate["small_s"]:
            return True
        return float(tiles.max()) >= gate["again_tile"] and waited >= gate["again_s"]

    def offer(self, source: str, inputs, epoch: Optional[int] = None) -> None:
        """The newest preprocessed frame of `source` waits for the GPU (in place of an older one of that source)."""
        with self._ready:
            self._waiting[source] = (inputs, epoch)
            self._ready.notify()

    def take(self, timeout: float = 0.05):
        """(source, inputs, epoch) of the next frame for the GPU, or None when nothing waits after `timeout`
        seconds."""
        with self._ready:
            if not self._waiting:
                self._ready.wait(timeout)
            for step in range(len(SOURCES)):
                source = SOURCES[(self._turn + step) % len(SOURCES)]
                if source in self._waiting:
                    self._turn = (SOURCES.index(source) + 1) % len(SOURCES)
                    return (source, *self._waiting.pop(source))
        return None

    def preprocess_once(self) -> bool:
        """One look at the newest frame of every source; True when one was new and now waits for the GPU."""
        from PIL import Image
        worked = False
        for source in SOURCES:
            epoch = self._state.epoch(source)       # read before the frame (FeedSubscriber.on_frame)
            with self._ready:
                failed = source in self._failed
                self._failed.discard(source)
            # the source came on again, or its last description failed: its next frame is new, whatever it shows
            if self._epochs.get(source) != epoch or failed:
                if self._epochs.get(source) != epoch:
                    self._before.pop(source, None)      # another screen: what never rested on the last one is over
                    self._steps.pop(source, None)
                self._epochs[source] = epoch
                self._last_sig.pop(source, None)
            rgb = self._feed.get_frame_np(source)
            if rgb is None:
                continue
            sig = self._step(rgb, source)
            if not self._frame_new(sig, source):
                continue
            prompt = self._state.get_prompt(self._prompts[source], source)
            self._last_sig[source] = sig.copy()     # also when it fails below: that picture is not tried again
            self._looked[source] = time.monotonic()
            try:
                inputs = self._model.preprocess(Image.fromarray(rgb), prompt, source)
            except Exception as error:
                print(f"[vlm] a {source} picture could not be prepared: {type(error).__name__}: {str(error)[:120]}", flush=True)
                continue
            self.offer(source, inputs, epoch)
            worked = True
        return worked

    def _preprocess_loop(self):
        while self._state.running:
            if not self.preprocess_once():
                time.sleep(0.05)

    def _generate_loop(self):
        next_allowed = 0.0
        while self._state.running:
            item = self.take()
            if item is None:
                continue
            source, inputs, epoch = item
            try:
                self._state.push(self._model.generate(inputs), source, epoch)
            except Exception as exc:
                print(f"[vlm] generate failed: {exc}", flush=True)
                with self._ready:               # or a still picture would never be described (preprocess_once)
                    self._failed.add(source)
            if self.max_dps > 0:
                min_interval = 1.0 / self.max_dps
                now = time.perf_counter()
                if next_allowed > now:
                    time.sleep(next_allowed - now)
                    now = time.perf_counter()
                next_allowed = now + min_interval


# ---------------------------------------------------------------------------

def latest(state: State) -> dict:
    """GET /api/latest: "description" is what the camera shows (the name the gateway has always read), "screen" what
    the shared screen shows. Each stays at its last text after its frames stop: the gateway knows which is on."""
    return {"description": state.descriptions["camera"], "fps": state.fps, "ok": True,
            "screen": state.descriptions["screen"]}


def download(key: str) -> int:
    """Put a model into the Hugging Face cache now (scripts/setup_core.py), so the first start does not wait for it:
    the repository's files (no ONNX / GGUF variants), then its processor is loaded once from the cache as a check. The
    default model's files are the pinned ones it reads, each checked (the setup fetched them already and runs this
    offline); another model's come from its repository's main branch, not pinned."""
    repo = MODELS[key][0]
    t0 = time.time()
    try:
        path = pinned_snapshot(repo)
        if path:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        else:
            from huggingface_hub import snapshot_download
            path = snapshot_download(repo, ignore_patterns=["onnx/*", "*.onnx", "*.onnx_data", "*.gguf", "*.msgpack",
                                                            "*.h5", "*.ot", "*.tflite"])
        from transformers import AutoProcessor
        AutoProcessor.from_pretrained(path)
    except Exception as error:  # noqa: BLE001  (reported in one line for the setup summary)
        print(f"[vlm] download failed: {type(error).__name__}: {str(error)[:300]}", flush=True)
        return 1
    print(f"[vlm] {repo} is in the Hugging Face cache ({path}, {time.time() - t0:.0f} s)", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8014)
    parser.add_argument("--model", default="qwen3-vl-2b", choices=sorted(MODELS))
    parser.add_argument("--feed-url", default="ws://127.0.0.1:53000/ws/vlm_feed")
    parser.add_argument("--max-tokens", type=int, default=60)
    parser.add_argument("--max-dps", type=float, default=1.0,
                        help="max descriptions per second (GPU duty-cycle cap)")
    parser.add_argument("--change-threshold", type=float, default=5.0,
                        help="mean abs diff on a 64x48 gray signature; below = skip")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check", action="store_true", help="verify imports only")
    parser.add_argument("--download", action="store_true",
                        help="download the model into the Hugging Face cache and check that its processor loads, then exit")
    args = parser.parse_args()

    if args.download:
        raise SystemExit(download(args.model))

    if args.check:
        import importlib.util
        names = (("modal", "cv2", "PIL", "numpy", "fastapi", "uvicorn", "websocket") if args.device == "modal"
                 else ("torch", "transformers", "cv2", "PIL", "numpy", "fastapi", "uvicorn", "websocket"))
        missing = [n for n in names if importlib.util.find_spec(n) is None]
        if missing:
            print(f"vision check: missing modules: {', '.join(missing)}")
            raise SystemExit(1)
        print(f"vision check: all importable ({', '.join(names)})")
        return

    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    state = State()
    model = ModalVLM(args.model) if args.device == "modal" else SmallVLM(args.model, device=args.device, max_tokens=args.max_tokens)
    print(f"[vlm] loading {model.repo} …", flush=True)
    t0 = time.time()
    model.load()
    print(f"[vlm] model ready in {time.time() - t0:.1f}s", flush=True)

    feed = FeedSubscriber(state, args.feed_url)
    feed.start()
    InferenceLoop(model, feed, state, DEFAULT_PROMPT_ZH,
                  args.max_dps, args.change_threshold).start()

    app = FastAPI(title="OpenAmika Vision")
    app.add_middleware(LocalHostOnly)      # only requests addressed to 127.0.0.1 / localhost / [::1]

    @app.get("/api/latest")
    def api_latest():
        with state.lock:
            return JSONResponse(latest(state))

    @app.get("/api/health")
    def api_health():
        return JSONResponse({
            "ok": model.is_loaded or isinstance(model, ModalVLM),
            "status": "ok" if model.is_loaded else ("idle" if isinstance(model, ModalVLM) else "loading"),
            "model": args.model,
            "model_loaded": model.is_loaded,
            "running": state.running,
            "feed_connected": state.feed_connected,
            "frames_seen": state.frames_seen,
        })

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
