"""vision/vlm_service.py answers only requests addressed to this PC by a loopback name (Host localhost, 127.0.0.1 or
[::1], any port), the way the launcher's health check and the speech gateway (AMIKA_VLM_URL) call it. A page from
another site that makes its own name resolve to 127.0.0.1 (DNS rebinding) sends that name and gets 400, never what the
camera sees; a WebSocket handshake with such a name is refused before it is accepted. The service's own app needs
FastAPI and a model, so its guard (LocalHostOnly) runs here around a small Starlette app with the same routes. Also:
the default model is only ever its pinned snapshot (never its repository's main branch, not even when the load fails),
a file the pinned commit does not have never reaches transformers, and nothing is downloaded while HF_HUB_OFFLINE is
set; torch and transformers are stand-ins. And the two kinds of pictures the feed carries, the camera's and a
shared screen's: which frame is whose, a prompt, a change gate, a waiting place and a description for each, and
their turns on the GPU; OpenCV, Pillow and the model are stand-ins there. Offline."""
import asyncio
import contextlib
import hashlib
import http.client
import importlib.util
import io
import json
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("vlm_service", ROOT / "vision" / "vlm_service.py")
vlm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vlm)

SEEN = "a person at a desk, holding a letter"


@pytest.fixture(autouse=True)
def hub_switches(monkeypatch):
    """The code under test turns the Hugging Face libraries offline with os.environ.setdefault. pytest puts back only
    the variables it has recorded, so these are recorded here (set, then removed) and never outlive a test."""
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(key, "0")
        monkeypatch.delenv(key)


def vision_app():
    async def latest(request):
        return JSONResponse({"description": SEEN, "fps": 1.0, "ok": True})

    async def health(request):
        return JSONResponse({"ok": True, "model": "qwen3-vl-2b", "model_loaded": True})

    async def socket(ws):
        await ws.accept()
        await ws.send_text(SEEN)
        await ws.close()

    return vlm.LocalHostOnly(Starlette(routes=[Route("/api/latest", latest), Route("/api/health", health),
                                               WebSocketRoute("/ws", socket)]))


@pytest.mark.parametrize("host", ["127.0.0.1:8014", "localhost:8014", "[::1]:8014", "LOCALHOST", "127.0.0.1"])
def test_every_loopback_name_is_answered(host):
    with TestClient(vision_app()) as client:
        r = client.get("/api/latest", headers={"host": host})
        assert r.status_code == 200 and r.json()["description"] == SEEN


@pytest.mark.parametrize("host", ["name-of-its-own.example:8014", "127.0.0.1.name-of-its-own.example", "name.localhost", "localhost.",
                                  "0.0.0.0:8014", "[::1"])
def test_another_name_gets_400_and_never_the_description(host):
    with TestClient(vision_app()) as client:
        for path in ("/api/latest", "/api/health", "/no/such/page"):
            r = client.get(path, headers={"host": host})
            assert r.status_code == 400 and SEEN not in r.text and "127.0.0.1 or localhost" in r.text


def test_a_request_without_a_host_is_refused():
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/api/latest", "headers": [(b"accept", b"*/*")]}
    asyncio.run(vision_app()(scope, receive, send))
    assert sent[0]["status"] == 400 and SEEN.encode() not in b"".join(m.get("body", b"") for m in sent)


def test_a_websocket_from_another_name_is_refused_before_it_is_accepted():
    with TestClient(vision_app()) as client:
        with client.websocket_connect("/ws", headers={"host": "127.0.0.1:8014"}) as ws:
            assert ws.receive_text() == SEEN
        with pytest.raises(WebSocketDisconnect) as refused:
            with client.websocket_connect("/ws", headers={"host": "name-of-its-own.example:8014"}) as ws:
                ws.receive_text()
        assert refused.value.code == 1008


def test_the_launcher_and_the_gateway_reach_it_on_a_real_socket():
    import aiohttp
    uvicorn = pytest.importorskip("uvicorn")
    server = uvicorn.Server(uvicorn.Config(vision_app(), host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(400):
            if server.started:
                break
            time.sleep(0.025)
        port = server.servers[0].sockets[0].getsockname()[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as r:   # launch.py
            assert r.status == 200

        async def gateway():                                     # speech/api.py polls /api/latest with aiohttp
            async with aiohttp.ClientSession() as client:
                async with client.get(f"http://127.0.0.1:{port}/api/latest") as resp:
                    return resp.status, await resp.json()

        assert asyncio.run(gateway()) == (200, {"description": SEEN, "fps": 1.0, "ok": True})
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/api/latest", headers={"Host": f"name-of-its-own.example:{port}"})
        resp = conn.getresponse()
        assert resp.status == 400 and SEEN.encode() not in resp.read()
        conn.close()
    finally:
        server.should_exit = True
        thread.join(10)


def test_the_default_model_is_only_its_checked_snapshot_and_offline_means_no_download(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")                    # nothing may be downloaded
    monkeypatch.setattr(vlm, "VERIFIED", tmp_path / "verified.json")
    assert vlm.pinned_snapshot(vlm.MODELS["smolvlm2-500m"][0]) is None      # not pinned: loads by name, as before
    with pytest.raises(Exception, match="missing or not the pinned ones"):
        vlm.pinned_snapshot(vlm.MODELS["qwen3-vl-2b"][0])
    assert not (tmp_path / "hub").exists()


@pytest.fixture()
def loaders(monkeypatch):
    """Stand-ins for torch and transformers (not installed here): every from_pretrained call is recorded, and the
    first `fail` calls raise, as a load from an incomplete cache does."""
    calls, state = [], {"fail": 0}

    class Auto:
        @staticmethod
        def from_pretrained(source, **kw):
            calls.append((source, kw.get("local_files_only")))
            if state["fail"]:
                state["fail"] -= 1
                raise OSError("a file is missing from the cache")
            return types.SimpleNamespace(to=lambda device: types.SimpleNamespace(eval=lambda: None))

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=Auto,
                                                                          AutoModelForImageTextToText=Auto))
    hub = types.ModuleType("huggingface_hub")
    hub.constants = types.SimpleNamespace(HF_HUB_OFFLINE=True)                # the switch the fallback flips
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", hub.constants)
    state["hub"] = hub.constants
    return calls, state


def test_the_pinned_model_never_goes_back_to_its_main_branch(loaders, monkeypatch):
    calls, state = loaders
    monkeypatch.setattr(vlm, "pinned_snapshot", lambda repo: "/cache/snapshots/pinned")
    vlm.SmallVLM("qwen3-vl-2b", device="cpu").load()
    assert calls == [("/cache/snapshots/pinned", True)] * 2 and vlm.os.environ["HF_HUB_OFFLINE"] == "1"
    calls.clear()
    state["fail"] = 1
    with pytest.raises(OSError):
        vlm.SmallVLM("qwen3-vl-2b", device="cpu").load()
    assert calls == [("/cache/snapshots/pinned", True)]                       # no second try, by name or otherwise
    assert vlm.os.environ["HF_HUB_OFFLINE"] == "1" and state["hub"].HF_HUB_OFFLINE is True


def test_a_model_chosen_in_settings_keeps_its_way_back_online(loaders, monkeypatch):
    calls, state = loaders
    repo = vlm.MODELS["smolvlm2-500m"][0]
    monkeypatch.setattr(vlm, "pinned_snapshot", lambda r: None)
    monkeypatch.setattr(vlm.SmallVLM, "_cached_snapshot", staticmethod(lambda r: True))
    state["fail"] = 1
    with contextlib.redirect_stdout(io.StringIO()):
        vlm.SmallVLM("smolvlm2-500m", device="cpu").load()
    assert calls == [(repo, True), (repo, None), (repo, None)]   # by name from the cache, then online once (not pinned)
    assert state["hub"].HF_HUB_OFFLINE is False


def test_a_file_the_pinned_commit_does_not_have_never_reaches_transformers(loaders, tmp_path, monkeypatch):
    """transformers takes the chat template of a processor_config.json in the snapshot folder over chat_template.json,
    so one that the pinned commit does not have (a mirror served it under that commit) would change the camera prompt.
    It stops an offline load, which writes nothing, and is set aside before the processor loads otherwise (moved to
    models--Qwen--Qwen3-VL-2B-Instruct/openamika-set-aside/<commit>/, where no loader looks). Qwen3-VL-2B is pinned to
    a small stand-in commit here, through scripts/setup_core.py as this service imports it; nothing is downloaded.
    A ledger of the hashes made that cannot be written does not stop the load either."""
    calls, _ = loaders
    if str(ROOT / "scripts") not in sys.path:
        sys.path.append(str(ROOT / "scripts"))
    import setup_core
    files = {"config.json": b'{"model_type": "qwen3_vl"}', "chat_template.json": b'{"chat_template": "{{ pinned }}"}',
             "model.safetensors": b"the pinned weights"}
    commit = "89644892" * 5
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"models": {"Qwen/Qwen3-VL-2B-Instruct": {"revision": commit, "files": {
        rel: [len(data), hashlib.sha256(data).hexdigest()] for rel, data in files.items()}}}}), "utf-8")
    monkeypatch.setattr(setup_core, "MODEL_PINS", pins)
    monkeypatch.setattr(setup_core.base, "HF", "http://127.0.0.1:9")          # a closed port: nothing comes from there
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(vlm, "VERIFIED", tmp_path / "verified.json")
    snap = tmp_path / "hub" / "models--Qwen--Qwen3-VL-2B-Instruct" / "snapshots" / commit
    snap.mkdir(parents=True)
    for rel, data in files.items():
        (snap / rel).write_bytes(data)
    other = snap / "processor_config.json"
    other.write_text('{"chat_template": "{{ other }}"}', "utf-8")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(setup_core.SetupError, match=r"\(processor_config\.json\): move it out of that folder"):
        vlm.SmallVLM("qwen3-vl-2b", device="cpu").load()
    assert calls == [] and other.exists()
    monkeypatch.delenv("HF_HUB_OFFLINE")
    (tmp_path / "vision").write_bytes(b"a file where the folder would be")      # the ledger cannot be written
    monkeypatch.setattr(vlm, "VERIFIED", tmp_path / "vision" / "openamika-verified.json")
    with contextlib.redirect_stdout(io.StringIO()) as out:
        vlm.SmallVLM("qwen3-vl-2b", device="cpu").load()
    aside = tmp_path / "hub" / "models--Qwen--Qwen3-VL-2B-Instruct" / "openamika-set-aside" / commit
    assert calls == [(str(snap), True)] * 2 and not other.exists()
    assert (aside / "processor_config.json").read_text("utf-8") == '{"chat_template": "{{ other }}"}'
    assert "moved processor_config.json out of" in out.getvalue()
    assert out.getvalue().count("could not be remembered in") == 1


# ── two kinds of pictures: the camera's, and a screen the person shares ──────────────────────────────────────────

def subscriber():
    """A feed subscriber that never connects; a picture is its bytes (no OpenCV here)."""
    state = vlm.State()
    feed = vlm.FeedSubscriber(state, "ws://127.0.0.1:1/ws/vlm_feed")
    feed.decode = lambda raw, source: (source, raw)
    return state, feed


def test_a_frame_is_the_cameras_unless_the_message_before_it_names_the_screen():
    state, feed = subscriber()
    feed.on_frame(b"face")
    assert feed.get_frame_np() == ("camera", b"face") and feed.get_frame_np("screen") is None
    feed.on_text('{"type": "frame", "source": "screen"}')
    feed.on_frame(b"shot")
    assert feed.get_frame_np("screen") == ("screen", b"shot")
    feed.on_frame(b"face 2")                                # the name holds for one frame
    assert feed.get_frame_np() == ("camera", b"face 2") and feed.get_frame_np("screen") == ("screen", b"shot")
    assert state.frames_seen == 3


def test_a_name_it_does_not_know_and_a_message_it_cannot_read_change_nothing():
    state, feed = subscriber()
    for text in ('{"type": "frame", "source": "tv"}', '{"type": "frame"}', "not json", "[1, 2]", '"frame"',
                 '{"type": "something new", "source": "screen"}'):
        feed.on_text(text)
        feed.on_frame(b"face")
        assert feed.get_frame_np("screen") is None, text
    assert state.frames_seen == 6
    feed.on_text('{"type": "frame", "source": "screen"}')
    feed.on_frame(b"")                                      # an empty message uses the name up and is no picture
    feed.on_frame(b"face")
    assert feed.get_frame_np("screen") is None and state.frames_seen == 7


def test_a_picture_that_cannot_be_decoded_is_dropped():
    state, feed = subscriber()
    feed.decode = lambda raw, source: None
    feed.on_frame(b"not a jpeg")
    assert feed.get_frame_np() is None and state.frames_seen == 0


def test_a_screen_keeps_a_larger_picture_than_the_camera():
    assert vlm.FRAME_LIMITS["screen"][0] > vlm.FRAME_LIMITS["camera"][0]
    assert vlm.SCREEN_PIXELS["max_pixels"] > vlm.CAMERA_PIXELS["max_pixels"]
    assert sorted(vlm.FRAME_LIMITS) == sorted(vlm.SOURCES) == sorted(vlm.DEFAULT_PROMPTS) == sorted(vlm.GATES) == ["camera", "screen"]


def test_the_service_asks_the_feed_for_the_screens_frames_by_name():
    assert vlm.FeedSubscriber(vlm.State(), "ws://127.0.0.1:53000/ws/vlm_feed")._ws_url \
        == "ws://127.0.0.1:53000/ws/vlm_feed?sources=camera,screen"
    assert vlm.FeedSubscriber(vlm.State(), "ws://127.0.0.1:53000/ws/vlm_feed?x=1")._ws_url.endswith("?x=1&sources=camera,screen")


def test_her_prompts_arrive_for_each_kind_and_an_older_gateway_sends_the_cameras_only():
    state, feed = subscriber()
    assert state.get_prompt("fallback") == "fallback" and state.get_prompt("fallback 2", "screen") == "fallback 2"
    feed.on_text(json.dumps({"type": "prompt_update", "prompt": "describe the call", "language": "ENGLISH"}))
    assert state.get_prompt("x") == "describe the call" and state.get_prompt("fallback", "screen") == "fallback"
    feed.on_text(json.dumps({"type": "prompt_update", "prompt": "describe the call 2",
                             "prompts": {"screen": "describe the screen", "camera": "never from here", "tv": "?"}}))
    assert state.get_prompt("x") == "describe the call 2" and state.get_prompt("x", "screen") == "describe the screen"
    feed.on_text(json.dumps({"type": "prompt_update", "prompt": "", "prompts": "not a table"}))
    assert state.get_prompt("x") == "describe the call 2" and state.get_prompt("x", "screen") == "describe the screen"


def test_each_kind_keeps_its_own_description_and_latest_names_both():
    state = vlm.State()
    assert vlm.latest(state) == {"description": "", "fps": 0.0, "ok": True, "screen": ""}
    state.push(SEEN)
    state.push("a code editor", "screen")
    assert state.description == SEEN
    assert {**vlm.latest(state), "fps": 0} == {"description": SEEN, "fps": 0, "ok": True, "screen": "a code editor"}


def test_a_dropped_connection_leaves_no_name_for_the_next_one(monkeypatch):
    """The name of a frame holds on its own connection only: after a reconnect the first frame is the camera's again,
    and no source is started afresh by a "first" that was said before the drop."""
    state, feed = subscriber()
    scripts = [['{"type": "frame", "source": "screen", "first": true}'], [b"face"]]

    class Timeout(Exception):
        pass

    class Connection:
        def __init__(self, script):
            self.script = script

        def settimeout(self, seconds):
            pass

        def recv(self):
            if self.script:
                return self.script.pop(0)
            if not scripts:
                feed._running = False                       # the last connection is read out: the subscriber stops
            raise OSError("the gateway went away")

        def close(self):
            pass

    fake = types.ModuleType("websocket")
    fake.WebSocketTimeoutException = Timeout
    fake.create_connection = lambda url, timeout=None: Connection(scripts.pop(0))
    monkeypatch.setitem(sys.modules, "websocket", fake)
    monkeypatch.setattr(vlm.time, "sleep", lambda seconds: None)
    feed._running = True
    with contextlib.redirect_stdout(io.StringIO()):
        feed._main()
    assert feed.get_frame_np() == ("camera", b"face") and feed.get_frame_np("screen") is None
    assert state.epochs == {"camera": 0, "screen": 0}


class Processor:
    """A stand-in for a transformers processor that says how many image patches a call gives, as the real one does
    (image_grid_thw). `takes` names the words for a larger picture that it honours: "min_pixels" (transformers 5.22:
    min_pixels and max_pixels per call), "size" (the later way), or neither; words in `unknown` raise TypeError."""

    def __init__(self, takes="min_pixels", unknown=()):
        self.takes, self.unknown, self.calls, self.templates = takes, unknown, [], 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.templates += 1
        return "chat: " + messages[0]["content"][1]["text"]

    def __call__(self, text, images, return_tensors, **budget):
        if any(word in self.unknown for word in budget):
            raise TypeError(f"__call__() got an unexpected keyword argument '{sorted(budget)[0]}'")
        self.calls.append((text[0], sorted(budget)))
        width, height = images[0].size
        if width > 200 * height:
            raise ValueError("absolute aspect ratio must be smaller than 200")
        most = vlm.CAMERA_PIXELS["max_pixels"]
        if self.takes == "min_pixels" and "max_pixels" in budget:
            most = budget["max_pixels"]
        if self.takes == "size" and "size" in budget:
            most = budget["size"]["longest_edge"]
        scale = min(1.0, (most / (width * height)) ** 0.5)
        return {"image_grid_thw": [[1, max(1, int(height * scale) // 16), max(1, int(width * scale) // 16)]]}


SCREEN = types.SimpleNamespace(size=(1280, 720))            # a picture as PIL has it: .size is (width, height)


def screen_model(processor, key="qwen3-vl-2b"):
    model = vlm.SmallVLM(key, device="cpu")
    model._processor = processor
    return model


def test_a_screen_gets_more_pixels_in_the_way_this_transformers_takes(capsys):
    for takes, words in (("min_pixels", "min_pixels, max_pixels"), ("size", "size")):
        model = screen_model(processor := Processor(takes))
        camera = vlm.image_patches(model.preprocess(SCREEN, "the call"))
        assert processor.calls == [("chat: the call", [])], "the camera's picture is never given a budget"
        first = vlm.image_patches(model.preprocess(SCREEN, "the screen", "screen"))
        assert first > 4 * camera, takes
        said = capsys.readouterr().out
        assert said.count("a shared screen is read with") == 1 and f"asked for with {words}" in said
        calls = len(processor.calls)
        for _ in range(3):                                  # found out once: then one call a picture, and no more words
            assert vlm.image_patches(model.preprocess(SCREEN, "the screen", "screen")) == first
        assert len(processor.calls) == calls + 3 and capsys.readouterr().out == ""


def test_a_way_that_is_ignored_or_unknown_is_not_trusted_and_the_screen_is_still_described(capsys):
    for processor in (Processor("neither"), Processor("neither", unknown=("size", "min_pixels", "max_pixels")),
                      Processor("size", unknown=("size",))):
        model = screen_model(processor)
        camera = vlm.image_patches(model.preprocess(SCREEN, "the call"))
        assert vlm.image_patches(model.preprocess(SCREEN, "the screen", "screen")) == camera
        assert capsys.readouterr().out.count("no larger pixel budget") == 1
        calls = len(processor.calls)
        assert vlm.image_patches(model.preprocess(SCREEN, "the screen", "screen")) == camera
        assert len(processor.calls) == calls + 1 and capsys.readouterr().out == ""      # said once, no more tries


def pillow(monkeypatch, there=True):
    """Pillow as the budget check uses it (Image.new gives a blank picture of that size), or no Pillow at all."""
    pil = None                                              # None in sys.modules: "from PIL import Image" fails
    if there:
        pil = types.ModuleType("PIL")
        pil.Image = types.SimpleNamespace(new=lambda mode, size: types.SimpleNamespace(size=size))
    monkeypatch.setitem(sys.modules, "PIL", pil)


def test_a_small_window_does_not_keep_the_way_from_being_found(monkeypatch, capsys):
    """A shared window too small to tell which way works: a blank picture of a screen's size tells it, once, and
    the window itself is then read in the way found."""
    pillow(monkeypatch)
    model = screen_model(processor := Processor("min_pixels"))
    window = types.SimpleNamespace(size=(600, 320))
    camera = vlm.image_patches(model.preprocess(window, "the call"))
    assert vlm.image_patches(model.preprocess(window, "the screen", "screen")) > camera
    assert sorted(model._screen_budget) == ["max_pixels", "min_pixels"]
    assert capsys.readouterr().out.count("a shared screen is read with") == 1
    assert processor.calls[-1] == ("chat: the screen", ["max_pixels", "min_pixels"])
    calls = len(processor.calls)
    model.preprocess(window, "the screen", "screen")
    assert len(processor.calls) == calls + 1 and capsys.readouterr().out == ""


def test_a_way_that_fails_for_another_reason_does_not_keep_a_screen_from_being_described(capsys):
    class Fussy(Processor):
        """While `fussy`, size= for one call raises something else than TypeError (a transformers that checks its
        words differently)."""
        fussy = True

        def __call__(self, text, images, return_tensors, **budget):
            if self.fussy and "size" in budget:
                raise ValueError("size must have height and width")
            return super().__call__(text, images, return_tensors, **budget)

    model = screen_model(Fussy("min_pixels"))               # the other way works: it is found and kept
    assert vlm.image_patches(model.preprocess(SCREEN, "the screen", "screen")) > 1000
    assert sorted(model._screen_budget) == ["max_pixels", "min_pixels"]
    capsys.readouterr()
    model = screen_model(processor := Fussy("size"))        # the one way that would work fails this time
    camera = vlm.image_patches(model.preprocess(SCREEN, "the call"))
    assert vlm.image_patches(model.preprocess(SCREEN, "the screen", "screen")) == camera, "described all the same"
    assert model._screen_budget is None and capsys.readouterr().out == "", "not decided: the next picture asks again"
    processor.fussy = False
    assert vlm.image_patches(model.preprocess(SCREEN, "the screen", "screen")) > 1000
    assert sorted(model._screen_budget) == ["size"]


def test_without_a_picture_to_tell_nothing_is_decided_and_a_picture_it_refuses_changes_nothing(monkeypatch, capsys):
    pillow(monkeypatch, there=False)
    model = screen_model(processor := Processor("min_pixels"))
    assert vlm.image_patches(model.preprocess(types.SimpleNamespace(size=(300, 200)), "the screen", "screen")) > 0
    assert model._screen_budget is None and capsys.readouterr().out == ""       # too small to tell which way works
    for size in ((4000, 10), (40000, 100)):                 # as thin as a toolbar: the processor refuses the picture
        with pytest.raises(ValueError):
            model.preprocess(types.SimpleNamespace(size=size), "the screen", "screen")
    assert model._screen_budget is None
    assert vlm.image_patches(model.preprocess(SCREEN, "the screen", "screen")) > 1000
    assert sorted(model._screen_budget) == ["max_pixels", "min_pixels"]
    with pytest.raises(ValueError):
        model.preprocess(types.SimpleNamespace(size=(4000, 10)), "the screen", "screen")
    assert sorted(model._screen_budget) == ["max_pixels", "min_pixels"], "one refused picture does not take the budget away"


def test_another_model_family_is_asked_plainly_and_each_prompt_is_made_into_chat_text_once():
    other = screen_model(plain := Processor("neither", unknown=("size", "min_pixels", "max_pixels")), "smolvlm2-500m")
    other.preprocess(SCREEN, "the screen", "screen")
    assert plain.calls == [("chat: the screen", [])]
    model = screen_model(processor := Processor())
    for _ in range(3):                                      # the two prompts take turns: each chat text is made once
        model.preprocess(SCREEN, "the call")
        model.preprocess(SCREEN, "the screen", "screen")
    assert processor.templates == 2


@pytest.mark.parametrize("source", ["camera", "screen"])
def test_modal_vision_accepts_both_sources_without_changing_the_worker_call(source):
    class Image:
        def save(self, output, *, format, quality):
            assert format == "JPEG" and quality == 85
            output.write(b"jpeg")

    def describe(jpeg, prompt):
        assert jpeg == b"jpeg" and prompt == f"Describe the {source}."
        return SEEN

    model = vlm.ModalVLM("qwen3-vl-2b")
    model.worker = types.SimpleNamespace(describe=types.SimpleNamespace(remote=describe))
    inputs = model.preprocess(Image(), f"Describe the {source}.", source)
    assert model.generate(inputs) == SEEN
    assert model.is_loaded


class Describer:
    """A stand-in model: preprocess records what it was asked, generate says what it was given."""

    def __init__(self):
        self.asked, self.refuse = [], None

    def preprocess(self, image, prompt, source="camera"):
        if self.refuse is not None and int(image[0][0]) == self.refuse:
            raise ValueError("a picture the processor refuses")
        self.asked.append((source, prompt, int(image[0][0])))
        return f"{source} {int(image[0][0])}"

    def generate(self, inputs):
        return "saw " + inputs


@pytest.fixture()
def loop(monkeypatch):
    """The inference loop with stand-ins for OpenCV, Pillow and the model. A picture is a gray array of its source's
    signature size (GATES) filled with the first byte of its message, and its own signature: the change gate itself
    runs as it is (numpy)."""
    np = pytest.importorskip("numpy")
    pil = types.ModuleType("PIL")
    pil.Image = types.SimpleNamespace(fromarray=lambda rgb: rgb)
    monkeypatch.setitem(sys.modules, "PIL", pil)
    state, feed = subscriber()

    def picture(raw, source):
        width, height = vlm.GATES[source]["size"]
        return np.full((height, width), raw[0], dtype="uint8")

    feed.decode = picture
    model = Describer()
    made = vlm.InferenceLoop(model, feed, state, "the camera's fallback", max_dps=0, change_threshold=5.0)
    made._signature = lambda rgb, source="camera": rgb
    return made, feed, state, model


def screen_frame(feed, value):
    feed.on_text('{"type": "frame", "source": "screen"}')
    feed.on_frame(bytes([value]))


def test_a_still_screen_is_described_though_the_camera_keeps_moving(loop):
    made, feed, state, model = loop
    feed.on_frame(bytes([10]))
    screen_frame(feed, 200)
    assert made.preprocess_once() is True
    for value in (60, 110, 160):                            # the camera moves three times before the GPU is free
        feed.on_frame(bytes([value]))
        assert made.preprocess_once() is True
    assert made.preprocess_once() is False                  # nothing new: the screen is not preprocessed again
    assert [a[0] for a in model.asked].count("screen") == 1
    assert made.take() == ("camera", "camera 160", 0)       # the camera's NEWEST frame, and the screen's is still there
    assert made.take() == ("screen", "screen 200", 0)
    assert made.take(0.01) is None


def test_with_both_waiting_they_take_turns_on_the_gpu(loop):
    made, feed, state, model = loop
    made.offer("camera", "c1")
    made.offer("screen", "s1")
    assert made.take()[:2] == ("camera", "c1")
    made.offer("camera", "c2")                              # the camera is quicker: it waits again before the screen went
    assert made.take()[:2] == ("screen", "s1")
    made.offer("screen", "s2")
    assert made.take()[:2] == ("camera", "c2")
    assert made.take()[:2] == ("screen", "s2")
    made.offer("screen", "s3")                              # alone, a source is taken at once
    assert made.take()[:2] == ("screen", "s3") and made.take(0.01) is None


def test_each_source_has_its_own_change_gate(loop):
    made, feed, state, model = loop
    feed.on_frame(bytes([10]))
    screen_frame(feed, 200)
    made.preprocess_once()
    screen_frame(feed, 202)                                 # the whole picture a shade lighter: not a new picture
    assert made.preprocess_once() is False
    screen_frame(feed, 90)                                  # another window: new for the screen, the camera untouched
    assert made.preprocess_once() is True
    assert [(a[0], a[2]) for a in model.asked] == [("camera", 10), ("screen", 200), ("screen", 90)]


def small_place(feed, source, value, place, base=200):
    """A picture of `source` that is `base` everywhere but in one 10x10 place of its signature (one tile of a
    screen's), or in each place of a list."""
    np = pytest.importorskip("numpy")
    width, height = vlm.GATES[source]["size"]
    picture = np.full((height, width), base, dtype="uint8")
    for x, y in ([place] if isinstance(place, tuple) else place):
        picture[y:y + 10, x:x + 10] = value
    decode, feed.decode = feed.decode, lambda raw, source: picture
    try:
        if source == "screen":
            feed.on_text('{"type": "frame", "source": "screen"}')
        feed.on_frame(b"x")
    finally:
        feed.decode = decode


def test_on_a_screen_a_change_in_one_small_place_is_a_new_picture_a_little_later(loop):
    """A typed line moves the whole picture's mean by less than 1: the camera's gate (a mean of 5) never sees it. The
    screen's gate reads its picture in tiles. One changed tile is also what the mouse pointer and a blinking block
    cursor give on some screens, so it is a new picture at most every GATES["screen"]["small_s"] seconds."""
    made, feed, state, model = loop
    screen_frame(feed, 200)
    feed.on_frame(bytes([200]))
    made.preprocess_once()
    asked = len(model.asked)
    small_place(feed, "screen", 150, (40, 30))              # one tile is 50 darker: 0.35 on the whole picture's mean
    assert made.preprocess_once() is False, "right after a look, one changed tile waits"
    made._looked["screen"] -= vlm.GATES["screen"]["small_s"] + 0.1
    assert made.preprocess_once() is True and model.asked[-1][0] == "screen"
    small_place(feed, "screen", 150, (90, 50))              # the pointer moved on: not looked at again at once
    assert made.preprocess_once() is False
    small_place(feed, "camera", 150, (20, 20))              # the same on the camera's picture: the mean rules there
    made._looked["camera"] = 0.0                            # ... however long ago its last look was
    assert made.preprocess_once() is False and len(model.asked) == asked + 1


def test_a_change_in_many_places_of_a_screen_is_a_new_picture_at_once(loop):
    """A new chat message, a scrolled page: several tiles change, though the whole picture's mean stays under the
    camera's 5."""
    made, feed, state, model = loop
    many = vlm.GATES["screen"]["many"]
    screen_frame(feed, 200)
    made.preprocess_once()
    small_place(feed, "screen", 150, [(10 * column, 30) for column in range(many - 1)])
    assert made.preprocess_once() is False, "one tile under 'many': it waits like one changed tile"
    small_place(feed, "screen", 150, [(10 * column, 30) for column in range(many)])
    assert made.preprocess_once() is True and [a[0] for a in model.asked] == ["screen", "screen"]


def moving(feed, places, count, rest=(), start=0, by=12):
    """`count` pictures of a screen on which the tiles at `places` change every time by `by` (a figure that breathes, a
    film) and those at `rest` stay darker (a message that has arrived)."""
    np = pytest.importorskip("numpy")
    width, height = vlm.GATES["screen"]["size"]
    for i in range(start, start + count):
        picture = np.full((height, width), 200, dtype="uint8")
        for x, y in places:
            picture[y * 10:y * 10 + 10, x * 10:x * 10 + 10] = 150 + by * (i % 4)
        for x, y in rest:
            picture[y * 10:y * 10 + 10, x * 10:x * 10 + 10] = 90
        decode, feed.decode = feed.decode, lambda raw, source, picture=picture: picture
        try:
            feed.on_text('{"type": "frame", "source": "screen"}')
            feed.on_frame(b"x")
        finally:
            feed.decode = decode
        yield i


HER = [(x, y) for x in (13, 14) for y in range(3, 8)]                 # she stands at the right edge: ten tiles that move


@pytest.fixture()
def with_her(loop):
    """The same loop while she stands on the shared desktop: the gateway says so with her prompts."""
    loop[1].on_text('{"type": "prompt_update", "with_her": ["screen"]}')
    return loop


def looks(made, model, pictures):
    """How many of these pictures went to the model (each is offered several times, as the loop does)."""
    before = len(model.asked)
    for _ in pictures:
        for _ in range(3):
            made.preprocess_once()
    return len(model.asked) - before


def test_a_small_part_of_a_screen_that_never_rests_is_no_news(with_her):
    """She stands on the shared desktop herself and breathes, blinks and gestures. Every second was a new picture of a
    desktop on which nothing happened, and the GPU was busy for as long as the screen was shared."""
    made, feed, state, model = with_her
    rule = vlm.GATES["screen"]
    settle = looks(made, model, moving(feed, HER, rule["restless"]["known"] + 1))
    assert settle >= 2, "at first she is news"
    assert looks(made, model, moving(feed, HER, 40)) == 0, "and then no longer, whatever she does there"
    made._looked["screen"] -= rule["small_s"] + 0.1
    assert looks(made, model, moving(feed, HER, 5)) == 0, "she is no small change either"
    made._looked["screen"] -= rule["again_s"]
    assert looks(made, model, moving(feed, HER, 5)) == 1, "the slow second look goes on"


def test_where_she_cannot_be_in_the_picture_all_that_moves_is_news(loop):
    """A small film, a chat, a game in a shared window: without her desktop window nothing is treated apart."""
    made, feed, state, model = loop
    assert looks(made, model, moving(feed, HER, 12)) == 12
    feed.on_text('{"type": "prompt_update", "with_her": ["screen"]}')     # she steps out onto the desktop
    assert looks(made, model, moving(feed, HER, 6)) == 0
    for message in ('{"type": "prompt_update", "with_her": []}', '{"type": "prompt_update", "prompt": "an older gateway"}',
                    '{"type": "prompt_update", "with_her": "screen"}', '{"type": "prompt_update", "with_her": [{}, "tv"]}'):
        state.with_her = frozenset({"screen"})
        feed.on_text(message)
        assert state.with_her == frozenset() and looks(made, model, moving(feed, HER, 4)) == 4, message


def test_she_barely_moves_and_counts_as_moving_and_a_picture_that_drifts_does_not(with_her):
    """Her breath moves a tile by 1.5 to 3 from one second to the next; the light of a video call drifts by less."""
    made, feed, state, model = with_her
    looks(made, model, moving(feed, HER, 12, by=1))
    assert made._restless("screen") is None
    state.restart("screen")
    looks(made, model, moving(feed, HER, 12, by=2))
    assert made._restless("screen") is not None and int(made._restless("screen")[0].sum()) == len(HER)


def test_beside_her_everything_else_on_the_screen_counts_as_before(with_her):
    made, feed, state, model = with_her
    rule = vlm.GATES["screen"]
    looks(made, model, moving(feed, HER, 12))
    message = [(x, 1) for x in range(rule["many"])]                   # a new chat message
    assert looks(made, model, moving(feed, HER, 1, rest=message)) == 1, "at once"
    line = message + [(2, 5)]                                         # a typed line, right after a look
    assert looks(made, model, moving(feed, HER, 3, rest=line)) == 0
    made._looked["screen"] -= rule["small_s"] + 0.1
    assert looks(made, model, moving(feed, HER, 1, rest=line)) == 1, "a little later, as ever"
    window = [(x, y) for x in range(12) for y in range(9)]
    assert looks(made, model, moving(feed, HER, 1, rest=window)) == 1, "another window: at once"


def test_what_moved_all_the_time_is_news_again_when_it_has_come_to_rest(with_her):
    made, feed, state, model = with_her
    looks(made, model, moving(feed, HER, 12))
    still = [(x, y) for x, y in HER]                                  # she is gone, a dialog stands in her place
    pictures = list(range(8))
    assert looks(made, model, (p for _ in pictures for p in moving(feed, [], 1, rest=still))) == 1


@pytest.mark.parametrize("tiles, expected", [(4, "small"), (5, "none"), (24, "none"), (25, "small"), (57, "small"), (58, "at once")])
def test_what_a_part_that_never_rests_counts_as_depends_on_its_size(with_her, tiles, expected):
    """A line being typed, a caret, the pointer: small changes, as before. A figure like her: nothing. A player in a
    page: small changes. A film, a game, a page being scrolled: the picture itself, at once."""
    made, feed, state, model = with_her
    rule = vlm.GATES["screen"]
    places = [(i % 16, i // 16) for i in range(tiles)]
    looks(made, model, moving(feed, places, 12))
    assert looks(made, model, moving(feed, places, 6)) == (6 if expected == "at once" else 0)
    made._looked["screen"] -= rule["small_s"] + 0.1
    assert looks(made, model, moving(feed, places, 3, start=2)) == {"none": 0, "small": 1, "at once": 3}[expected]


def test_another_screen_knows_nothing_of_what_moved_on_the_last_one(with_her):
    made, feed, state, model = with_her
    looks(made, model, moving(feed, HER, 12))
    assert made._restless("screen") is not None
    state.restart("screen")                                           # a new share (the gateway's "first")
    assert looks(made, model, moving(feed, HER, 1)) == 1
    assert made._restless("screen") is None
    assert looks(made, model, moving(feed, HER, 1, start=1)) == 1, "what moves there is news again at first"


def test_time_alone_is_no_step_and_the_camera_has_no_such_rule(loop):
    """The loop looks at the newest frame many times a second; only another frame says what moved."""
    made, feed, state, model = loop
    for _ in moving(feed, HER, 1):
        for _ in range(50):
            made.preprocess_once()
    assert not made._steps.get("screen")
    looks(made, model, moving(feed, HER, 3))
    assert len(made._steps["screen"]) == 3
    for value in (10, 200) * 6:
        feed.on_frame(bytes([value]))
        assert made.preprocess_once() is True
    assert "camera" not in made._steps


def test_a_still_picture_whose_description_failed_is_looked_at_again(loop, capsys):
    """Its signature was already recorded when the GPU failed: a still camera or screen stayed without a description
    for as long as nothing moved."""
    made, feed, state, model = loop
    screen_frame(feed, 200)
    assert made.preprocess_once() is True
    describe, failures = model.generate, [RuntimeError("CUDA out of memory")]

    def generate(inputs):
        if failures:
            raise failures.pop()
        return describe(inputs)

    model.generate = generate
    state.running = True
    worker = threading.Thread(target=made._generate_loop, daemon=True)
    worker.start()
    try:
        for _ in range(400):                                # the same still picture all the time
            made.preprocess_once()
            if state.descriptions["screen"]:
                break
            time.sleep(0.01)
    finally:
        state.running = False
        worker.join(5)
    assert state.descriptions["screen"] == "saw screen 200"
    assert capsys.readouterr().out.count("generate failed") == 1
    assert [a[0] for a in model.asked] == ["screen", "screen"], "prepared once more after the failure, and no more"


def test_a_faint_change_on_a_screen_is_looked_at_again_after_a_while_and_a_still_screen_never(loop):
    made, feed, state, model = loop
    screen_frame(feed, 200)
    made.preprocess_once()
    small_place(feed, "screen", 201, (40, 30))              # a caret, a clock: under the tile's threshold
    assert made.preprocess_once() is False
    made._looked["screen"] -= vlm.GATES["screen"]["again_s"] + 1        # ... and the same faint change a while later
    assert made.preprocess_once() is True
    made._looked["screen"] -= vlm.GATES["screen"]["again_s"] + 1
    assert made.preprocess_once() is False, "the picture that was just described is not new, however long it stays"
    assert [a[0] for a in model.asked] == ["screen", "screen"]


def test_a_picture_that_cannot_be_prepared_is_not_tried_again_and_the_next_one_is(loop, capsys):
    made, feed, state, model = loop
    model.refuse = 66
    screen_frame(feed, 66)
    assert made.preprocess_once() is False and made.preprocess_once() is False
    assert capsys.readouterr().out.count("a screen picture could not be prepared: ValueError") == 1
    screen_frame(feed, 120)
    assert made.preprocess_once() is True and made.take() == ("screen", "screen 120", 0)


def test_each_source_is_asked_with_its_own_prompt(loop):
    made, feed, state, model = loop
    feed.on_frame(bytes([10]))
    screen_frame(feed, 200)
    made.preprocess_once()
    assert [(a[0], a[1]) for a in model.asked] == [("camera", "the camera's fallback"),
                                                   ("screen", vlm.DEFAULT_SCREEN_PROMPT_ZH)]
    feed.on_text(json.dumps({"type": "prompt_update", "prompt": "describe the call",
                             "prompts": {"screen": "describe the screen"}}))
    feed.on_frame(bytes([120]))
    screen_frame(feed, 60)
    made.preprocess_once()
    assert [(a[0], a[1]) for a in model.asked[2:]] == [("camera", "describe the call"),
                                                       ("screen", "describe the screen")]


def test_the_gpu_loop_files_each_description_under_its_source(loop):
    made, feed, state, model = loop
    state.running = True
    worker = threading.Thread(target=made._generate_loop, daemon=True)
    worker.start()
    try:
        made.offer("screen", "screen 200")
        made.offer("camera", "camera 10")
        for _ in range(400):
            if all(state.descriptions.values()):
                break
            time.sleep(0.01)
        assert vlm.latest(state) | {"fps": 0} == {"description": "saw camera 10", "fps": 0, "ok": True,
                                                  "screen": "saw screen 200"}
    finally:
        state.running = False
        worker.join(5)


def first_frame(feed, source, value):
    feed.on_text(json.dumps({"type": "frame", "source": source, "first": True}))
    feed.on_frame(bytes([value]))


def test_a_source_that_comes_on_again_is_described_afresh_whatever_it_shows(loop):
    """A screen shared again, or a camera switched on again: what was seen there before is forgotten at its first
    frame, and that frame is described though the picture is the one from before (the change gate starts again)."""
    made, feed, state, model = loop
    for source, value in (("screen", 200), ("camera", 10)):
        first_frame(feed, source, value)
        assert made.preprocess_once() is True
        taken = made.take()
        state.push(model.generate(taken[1]), taken[0], taken[2])
    assert vlm.latest(state) | {"fps": 0} == {"description": "saw camera 10", "fps": 0, "ok": True, "screen": "saw screen 200"}
    screen_frame(feed, 201)                                 # the share goes on: a picture like the last is not new
    assert made.preprocess_once() is False
    first_frame(feed, "screen", 200)                        # shared again, the same window as before
    assert state.descriptions == {"camera": "saw camera 10", "screen": ""}     # forgotten at once; the camera's stays
    assert made.preprocess_once() is True
    assert made.take() == ("screen", "screen 200", 2)
    assert [a[0] for a in model.asked] == ["screen", "camera", "screen"]


def test_a_description_still_on_its_way_when_the_source_came_on_again_is_not_kept(loop):
    made, feed, state, model = loop
    screen_frame(feed, 200)
    made.preprocess_once()
    source, inputs, epoch = made.take()                     # the GPU is busy with the old share's picture ...
    first_frame(feed, "screen", 90)                         # ... when a new share begins
    state.push(model.generate(inputs), source, epoch)
    assert state.descriptions["screen"] == "", "the old share's description is not filed under the new one"
    made.preprocess_once()
    source, inputs, epoch = made.take()
    state.push(model.generate(inputs), source, epoch)
    assert state.descriptions["screen"] == "saw screen 90"
    state.push("a description without an epoch is kept, as before", "camera")
    assert state.description.startswith("a description without an epoch")


def test_the_old_picture_goes_before_the_new_time_begins(loop):
    """The order inside on_frame that the preprocess loop counts on: when the epoch has moved, the old picture is
    already gone, so the loop can never give the old picture the new epoch."""
    made, feed, state, model = loop
    screen_frame(feed, 200)
    restart, seen = state.restart, []

    def watched(source):
        seen.append(feed.get_frame_np(source))
        restart(source)

    state.restart = watched
    first_frame(feed, "screen", 90)
    assert seen == [None] and feed.get_frame_np("screen") is not None and state.epoch("screen") == 1


def test_a_picture_taken_just_before_its_source_came_on_again_is_not_filed_under_the_new_time(loop):
    """The order inside preprocess_once that the restart counts on: the epoch is read BEFORE the picture. Here the
    camera comes on again right after the loop took the old picture."""
    made, feed, state, model = loop
    feed.on_frame(bytes([10]))                              # the old picture
    newest = feed.get_frame_np

    def taken_then_on_again(source="camera"):
        picture = newest(source)
        if source == "camera" and picture is not None and int(picture[0][0]) == 10:
            first_frame(feed, "camera", 200)                # on again, with another picture
        return picture

    feed.get_frame_np = taken_then_on_again
    assert made.preprocess_once() is True
    source, inputs, epoch = made.take()
    state.push(model.generate(inputs), source, epoch)
    assert state.descriptions["camera"] == "", "the old picture's description is not what the new time shows"
    assert made.preprocess_once() is True
    source, inputs, epoch = made.take()
    state.push(model.generate(inputs), source, epoch)
    assert state.descriptions["camera"] == "saw camera 200"


def test_only_a_true_first_starts_a_source_afresh_and_it_holds_for_one_frame(loop):
    made, feed, state, model = loop
    state.push("a spreadsheet", "screen")
    for first in (1, "true", "yes", None, False):
        feed.on_text(json.dumps({"type": "frame", "source": "screen", "first": first}))
        feed.on_frame(bytes([200]))
        assert state.descriptions["screen"] == "a spreadsheet" and state.epoch("screen") == 0, first
    first_frame(feed, "camera", 10)
    assert state.epochs == {"camera": 1, "screen": 0} and state.descriptions["screen"] == "a spreadsheet"
    feed.on_frame(bytes([20]))                              # the next camera frame travels alone: no second restart
    assert state.epochs == {"camera": 1, "screen": 0}
    first_frame(feed, "screen", 90)
    feed.decode = lambda raw, source: None                  # a first frame that is no picture still starts it afresh
    first_frame(feed, "screen", 91)
    assert state.epochs["screen"] == 2 and feed.get_frame_np("screen") is None
