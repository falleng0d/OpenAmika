"""Her eyes close when the camera does, and when a shared screen is no longer shared (speech/api.py).

The vision service keeps answering GET /api/latest with its last descriptions after the frames stop. The gateway
must not go on adding that scene to his turns once no camera is connected, or that screen once it is not shared.
She has one eye for each (speech/api.py _Eye), so the same rules are checked for both, and then that the two stay
apart. She has two windows as well, the Use page and her desktop window: one camera and one screen for both, and what
one of them shows her the other one can switch off. The few functions involved are taken out of api.py by AST, so the
speech stack (torch, funasr, FastAPI) is never imported.
"""
import ast
import asyncio
import functools
import json
import re
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

SRC = (Path(__file__).resolve().parents[1] / "speech" / "api.py").read_text(encoding="utf-8")
WANTED_DEFS = {"_Eye", "vision_suffix_for", "_vision_source", "_vision_frame_name", "_vision_feed_sources",
               "_build_vlm_prompt", "_vision_prompt_message", "_vision_queue_put", "_vision_poll_loop", "ws_camera",
               "ws_vlm_feed", "vision_status", "_vision_broadcast_prompt", "_vision_window", "_vision_shows",
               "_vision_close", "_vision_take_over", "_vision_on_desktop", "_vision_desktop_changed", "vision_stop",
               "_vision_whole_screen", "_vision_shows_her"}
WANTED_NAMES = {"VISION_EXPIRE_SEC", "VISION_STALE_GRACE_SEC", "VISION_FRAMES_EXPIRE_SEC", "VISION_SOURCES",
                "_vision_eyes", "_vision_lang",
                "_vision_her_line", "_vlm_subscribers", "_VLM_PROMPT_TEMPLATES", "_VISION_SUFFIX_TEMPLATES",
                "_VLM_SCREEN_PROMPT_TEMPLATES", "_VISION_SCREEN_SUFFIX_TEMPLATES", "_VISION_TEMPLATES",
                "_VISION_ON_DESKTOP", "_vision_desktop", "_vision_told_her", "_vision_clients", "_vision_closing",
                "VISION_REPLACED", "VISION_STOPPED"}


class Gone(Exception):
    """The other side of a socket has left."""


class Refused(Exception):
    """FastAPI's HTTPException."""

    def __init__(self, status_code, detail=""):
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code


class Ask:
    """A page's POST: its action header, its JSON body, and whether it is the OpenAmika page's own."""

    def __init__(self, body, action="stop-sharing", own=True):
        self.body, self.headers, self.own = body, {"x-build-f-action": action}, own


def same_origin(request, detail=""):
    if not request.own:
        raise Refused(403, detail)


async def body_of(request):
    return request.body


@functools.lru_cache(maxsize=1)
def pieces():
    """The wanted parts of api.py, read out of it once (it is long, and every test loads them anew)."""
    chunks = []
    for node in ast.parse(SRC).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in WANTED_DEFS:
            chunks.append(ast.get_source_segment(SRC, node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(getattr(t, "id", None) in WANTED_NAMES for t in targets):
                chunks.append(ast.get_source_segment(SRC, node))
    return compile("\n\n".join(chunks), "<speech/api.py>", "exec")


def load():
    quiet = SimpleNamespace(info=lambda *a: None, debug=lambda *a: None)
    scope = {"time": time, "json": json, "re": re, "asyncio": asyncio, "aiohttp": None, "logger": quiet,
             "VLM_URL": "http://127.0.0.1:8014", "WebSocket": object, "WebSocketDisconnect": Gone, "Request": object,
             "HTTPException": Refused, "_ensure_vision_poller": lambda: None,
             "_stage_require_same_origin": same_origin, "_pet_json": body_of,
             "pet_window": SimpleNamespace(is_local=lambda host, headers: host == "127.0.0.1", supported=lambda: True,
                                           running=lambda: False)}
    exec(pieces(), scope)
    return scope


class _FollowsItsSource:
    """The rules of one eye. SOURCE names it; the two classes below run every test here for the camera and for a
    shared screen."""
    SOURCE = ""

    def setUp(self):
        self.g = load()
        self.eye = self.g["_vision_eyes"][self.SOURCE]
        self.other = self.g["_vision_eyes"]["screen" if self.SOURCE == "camera" else "camera"]

    def connect(self):
        """A client of the source connects and its first picture goes on to the vision service."""
        self.eye.joined()
        self.eye.frame()

    def later(self, seconds):
        """The pictures have been coming for `seconds` longer (the clock is not waited for: the moment they started
        moves back; the newest picture is still new)."""
        self.eye.since -= seconds

    def silence(self, seconds):
        """No picture has arrived for `seconds` (the newest picture's moment moves back)."""
        self.eye.frame_ts -= seconds

    def suffix(self):
        return self.g["vision_suffix_for"]("hello")

    def test_nothing_is_seen_before_it_connects(self):
        self.eye.take("a desk and a lamp")
        self.assertEqual(self.eye.fresh(), "")
        self.assertEqual(self.suffix(), "")

    def test_a_description_counts_while_it_is_on(self):
        self.connect()
        self.eye.take("a desk and a lamp")
        self.assertEqual(self.eye.fresh(), "a desk and a lamp")
        self.assertIn("a desk and a lamp", self.suffix())

    def test_off_ends_it_though_the_service_repeats_its_last_description(self):
        self.connect()
        self.eye.take("three people at a table")
        self.eye.left()
        for _ in range(3):                                  # the poll loop keeps getting the same answer
            self.eye.take("three people at a table")
        self.assertEqual(self.eye.fresh(), "")
        self.assertEqual(self.suffix(), "")

    def test_coming_back_does_not_bring_the_old_scene_back(self):
        self.connect()
        self.eye.take("three people at a table")
        self.eye.left()
        self.connect()
        self.eye.take("three people at a table")            # the service has not seen a new frame yet
        self.assertEqual(self.eye.fresh(), "")
        self.eye.take("an empty room")
        self.assertEqual(self.eye.fresh(), "an empty room")

    def test_back_on_the_same_scene_it_is_seen_again(self):
        """The service describes a frame only when the picture has changed: back on the same scene it goes on saying
        what it said. That is held back for a moment, not for good, or she would be blind with the source on."""
        self.connect()
        self.eye.take("a desk and a lamp")
        self.eye.left()
        self.connect()
        self.eye.take("a desk and a lamp")
        self.assertEqual(self.eye.fresh(), "", "held back right after it came back")
        self.later(self.g["VISION_STALE_GRACE_SEC"] + 0.1)
        self.eye.take("a desk and a lamp")                  # the next poll: still the same text, so the same scene
        self.assertEqual(self.eye.fresh(), "a desk and a lamp")
        self.assertIn("a desk and a lamp", self.suffix())

    def test_a_description_that_arrived_after_it_left_is_old_too(self):
        """The service may finish describing the last frame after the source went off: that text is of the old
        picture as well, and it is the one the service repeats when the source returns."""
        self.connect()
        self.eye.take("three people at a table")
        self.eye.left()
        self.eye.take("three people leaving the table")     # polled with nothing connected
        self.assertEqual(self.eye.fresh(), "")
        self.connect()
        self.eye.take("three people leaving the table")
        self.assertEqual(self.eye.fresh(), "", "the late description is not taken for a new one")
        self.eye.take("an empty room")
        self.assertEqual(self.eye.fresh(), "an empty room")

    def test_what_the_service_said_before_any_client_is_held_back_at_the_first_one(self):
        self.eye.take("yesterday's room")                   # left over in the service from an earlier run
        self.connect()
        self.eye.take("yesterday's room")
        self.assertEqual(self.eye.fresh(), "")
        self.eye.take("a face close to the camera")
        self.assertEqual(self.eye.fresh(), "a face close to the camera")

    def test_one_of_two_clients_leaving_changes_nothing(self):
        self.connect()
        self.connect()
        self.eye.take("a desk and a lamp")
        self.eye.left()
        self.assertEqual(self.eye.fresh(), "a desk and a lamp")

    def test_a_description_still_expires_when_the_service_stops_answering(self):
        self.connect()
        self.eye.take("a desk and a lamp")
        self.eye.desc_ts -= self.g["VISION_EXPIRE_SEC"] + 1
        self.assertEqual(self.eye.fresh(), "")

    def test_a_client_that_sends_no_picture_shows_her_nothing_however_long_it_stays(self):
        """A share that ended on its side, a page the browser put to sleep: connected, and no frame. The service still
        repeats the description of the share before. It must never become what she sees now."""
        self.connect()
        self.eye.take("an email from the bank about a transfer")
        self.eye.left()
        self.eye.joined()                                   # connected again, and no picture comes
        for _ in range(3):
            self.eye.take("an email from the bank about a transfer")
            self.assertEqual(self.eye.fresh(), "")
            self.eye.since -= self.g["VISION_STALE_GRACE_SEC"] + 1      # however long it stays
        self.assertEqual(self.suffix(), "")
        self.eye.frame()                                    # its first picture: the old text is held back from NOW
        self.eye.take("an email from the bank about a transfer")
        self.assertEqual(self.eye.fresh(), "")
        self.eye.take("a weather page")
        self.assertEqual(self.eye.fresh(), "a weather page")

    def test_when_the_pictures_stop_she_no_longer_sees_and_sees_again_when_they_come_back(self):
        self.connect()
        self.eye.take("a desk and a lamp")
        self.assertEqual(self.eye.fresh(), "a desk and a lamp")
        self.silence(self.g["VISION_FRAMES_EXPIRE_SEC"] + 0.5)
        self.eye.take("a desk and a lamp")                  # the client is still connected, the service still answers
        self.assertEqual(self.eye.fresh(), "", "no picture for too long: blind, not stale")
        self.assertEqual(self.suffix(), "")
        self.eye.frame()                                    # the pictures come back
        self.eye.take("a desk and a lamp")
        self.assertEqual(self.eye.fresh(), "", "held back right after they came back: it may be another scene now")
        self.eye.take("an empty room")
        self.assertEqual(self.eye.fresh(), "an empty room")

    def test_after_a_gap_the_text_from_before_is_held_back_though_nobody_asked_the_service_meanwhile(self):
        """Nothing was polled while no picture came (or the service did not answer): what she saw before the gap is
        an old picture all the same when the pictures come back."""
        self.connect()
        self.eye.take("a desk and a lamp")
        self.silence(self.g["VISION_FRAMES_EXPIRE_SEC"] + 0.5)
        self.eye.frame()                                    # the pictures come back
        self.assertEqual(self.eye.fresh(), "")
        self.eye.take("a desk and a lamp")
        self.assertEqual(self.eye.fresh(), "", "the service still says what it saw before the gap")
        self.later(self.g["VISION_STALE_GRACE_SEC"] + 0.5)
        self.eye.take("a desk and a lamp")
        self.assertEqual(self.eye.fresh(), "a desk and a lamp", "the same scene, said again after the grace")

    def test_a_short_pause_between_pictures_changes_nothing(self):
        self.connect()
        self.eye.take("a desk and a lamp")
        self.silence(self.g["VISION_FRAMES_EXPIRE_SEC"] - 1)
        self.eye.take("a desk and a lamp")
        self.assertEqual(self.eye.fresh(), "a desk and a lamp")
        since = self.eye.since
        self.eye.frame()
        self.assertEqual(self.eye.since, since, "a picture after a short pause does not start the grace again")

    def test_the_other_source_sees_nothing_of_it(self):
        self.connect()
        self.eye.take("a desk and a lamp")
        self.assertEqual((self.other.fresh(), self.other.clients, self.other.stale), ("", 0, ""))
        self.other.take("a desk and a lamp")                # the other source is off: its text is an old picture
        self.assertEqual(self.other.fresh(), "")
        self.assertEqual(self.suffix().count("a desk and a lamp"), 1)


class EyesFollowTheCamera(_FollowsItsSource, unittest.TestCase):
    SOURCE = "camera"


class EyesFollowTheSharedScreen(_FollowsItsSource, unittest.TestCase):
    SOURCE = "screen"


class Socket:
    """A /ws/camera client as Starlette hands it on: it sends its frames and leaves."""

    headers, client = {}, SimpleNamespace(host="127.0.0.1")

    def __init__(self, eyes, source=None, frames=(b"frame",)):
        self.query_params = {} if source is None else {"source": source}
        self.messages = [{"type": "websocket.receive", "bytes": f} for f in frames] + [{"type": "websocket.disconnect"}]
        self.eyes, self.accepted, self.clients_while_on = eyes, False, []

    async def accept(self):
        self.accepted = True

    async def receive(self):
        self.clients_while_on.append({name: eye.clients for name, eye in self.eyes.items()})
        return self.messages.pop(0)


class TwoThingsToLookAt(unittest.TestCase):
    """The camera and a shared screen are on at the same time, or one of them: a turn says which is which."""

    def setUp(self):
        self.g = load()
        self.camera, self.screen = self.g["_vision_eyes"]["camera"], self.g["_vision_eyes"]["screen"]

    def see(self, **seen):
        for source, text in seen.items():
            eye = self.g["_vision_eyes"][source]
            eye.joined()
            eye.frame()
            eye.take(text)

    def test_a_turn_names_the_camera_and_the_screen_each_in_its_own_words(self):
        self.g["_vision_lang"] = "ENGLISH"
        self.see(camera="a man at a desk", screen="a code editor with a Python file")
        self.assertEqual(self.g["vision_suffix_for"]("what do you think?"),
                         "（on the video call you can see: a man at a desk）"
                         "（on the screen shared with you, you can see: a code editor with a Python file）")

    def test_a_shared_screen_alone_is_never_called_the_video_call(self):
        for lang, words, camera_words in (("ENGLISH", "on the screen shared with you", "video call"),
                                          ("CHINESE", "共享的屏幕", "视频中"), ("JAPANESE", "共有している画面", "ビデオ通話")):
            g = load()
            g["_vision_lang"] = lang
            g["_vision_eyes"]["screen"].joined()
            g["_vision_eyes"]["screen"].frame()
            g["_vision_eyes"]["screen"].take("a spreadsheet")
            suffix = g["vision_suffix_for"]("hello")
            self.assertIn(words, suffix, lang)
            self.assertIn("a spreadsheet", suffix, lang)
            self.assertNotIn(camera_words, suffix, lang)

    def test_the_camera_alone_reads_as_it_always_did(self):
        self.see(camera="a man at a desk")
        self.assertEqual(self.g["vision_suffix_for"]("hello"), "（你在视频中看到：a man at a desk）")

    def test_the_screen_stops_and_the_camera_goes_on(self):
        self.see(camera="a man at a desk", screen="a spreadsheet")
        self.screen.left()
        self.screen.take("a spreadsheet")                   # the service repeats it
        self.assertEqual(self.g["vision_suffix_for"]("hello"), "（你在视频中看到：a man at a desk）")

    def test_a_client_names_its_source_in_its_address(self):
        source = self.g["_vision_source"]
        self.assertEqual([source(v) for v in ("screen", "camera", None, "", "tv", "SCREEN")],
                         ["screen", "camera", "camera", "camera", "camera", "camera"])

    def test_the_vision_service_gets_a_prompt_for_each(self):
        self.g["_vision_lang"] = "ENGLISH"
        self.g["_vision_her_line"] = "Show me what you are working on."
        message = json.loads(self.g["_vision_prompt_message"]())
        self.assertEqual((message["type"], message["language"], sorted(message["prompts"])),
                         ("prompt_update", "ENGLISH", ["screen"]))
        self.assertIn("Describe what you see", message["prompt"])                    # the camera's, where it always was
        self.assertIn("computer screen that someone is sharing with you", message["prompts"]["screen"])
        for prompt in (message["prompt"], message["prompts"]["screen"]):
            self.assertIn('you just said: "Show me what you are working on."', prompt)
        self.assertNotIn("screen", message["prompt"])
        for lang in ("CHINESE", "JAPANESE"):
            self.g["_vision_lang"] = lang
            message = json.loads(self.g["_vision_prompt_message"]())
            self.assertNotEqual(message["prompt"], message["prompts"]["screen"], lang)
            self.assertIn("Show me what you are working on.", message["prompts"]["screen"], lang)

    def test_every_language_has_the_words_for_both(self):
        for prompts, suffixes in self.g["_VISION_TEMPLATES"].values():
            self.assertEqual(sorted(prompts), ["CHINESE", "ENGLISH", "JAPANESE"])
            self.assertEqual(sorted(suffixes), ["CHINESE", "ENGLISH", "JAPANESE"])
            for text in prompts.values():
                self.assertIn("{context}", text)
            for text in suffixes.values():
                self.assertIn("{desc}", text)

    def subscriber(self, sources=("camera", "screen")):
        queue = asyncio.Queue(maxsize=3)
        self.g["_vlm_subscribers"].append((object(), queue, frozenset(sources)))
        return queue

    def sent(self, queue):
        """The frames that reached a subscriber: a frame alone, or (the message before it, the frame). Her prompts
        travel in the same queue and are left out here."""
        return [item if isinstance(item, bytes) else (json.loads(item[0]), item[1])
                for item in (queue.get_nowait() for _ in range(queue.qsize())) if not isinstance(item, str)]

    def test_the_camera_socket_counts_its_own_eye_and_its_frames_travel_alone_after_the_first(self):
        queue = self.subscriber()
        ws = Socket(self.g["_vision_eyes"], frames=(b"one", b"two", b"three"))
        asyncio.run(self.g["ws_camera"](ws))
        self.assertTrue(ws.accepted)
        self.assertEqual(ws.clients_while_on, [{"camera": 1, "screen": 0}] * 4)
        self.assertEqual((self.camera.clients, self.screen.clients), (0, 0))
        self.assertEqual(self.sent(queue), [({"type": "frame", "source": "camera", "first": True}, b"one"), b"two", b"three"])

    def test_a_screen_socket_counts_the_screen_eye_and_names_its_frames(self):
        queue = self.subscriber()
        self.see(camera="a man at a desk")
        ws = Socket(self.g["_vision_eyes"], source="screen", frames=(b"shot", b"shot 2"))
        asyncio.run(self.g["ws_camera"](ws))
        self.assertEqual(ws.clients_while_on, [{"camera": 1, "screen": 1}] * 3)
        self.assertEqual((self.camera.clients, self.screen.clients), (1, 0))
        self.assertEqual(self.camera.fresh(), "a man at a desk", "the camera's eye is not touched")
        self.assertEqual(self.sent(queue), [({"type": "frame", "source": "screen", "first": True}, b"shot"),
                                            ({"type": "frame", "source": "screen"}, b"shot 2")])

    def test_a_source_it_does_not_know_is_the_camera(self):
        queue = self.subscriber()
        asyncio.run(self.g["ws_camera"](Socket(self.g["_vision_eyes"], source="tv", frames=(b"one", b"two"))))
        self.assertEqual(self.sent(queue), [({"type": "frame", "source": "camera", "first": True}, b"one"), b"two"])

    def test_a_page_that_shares_after_one_that_sent_nothing_starts_it_afresh(self):
        """One page is connected and never sent a picture (a share that ended on its side). Then another one shares:
        its first picture is the first the service gets, whatever the number of clients says."""
        queue = self.subscriber()
        self.screen.joined()
        asyncio.run(self.g["ws_camera"](Socket(self.g["_vision_eyes"], source="screen", frames=(b"shot", b"shot 2"))))
        self.assertEqual(self.sent(queue), [({"type": "frame", "source": "screen", "first": True}, b"shot"),
                                            ({"type": "frame", "source": "screen"}, b"shot 2")])

    def test_pictures_that_come_back_after_a_gap_start_it_afresh(self):
        """The page stayed connected, but no picture came for a while (its tab was hidden and the browser slowed it
        down, the shared window was minimised). What the service saw before the gap may be another picture now, so
        the first one after it says "first" again. A short pause does not."""
        for source, pause, again in (("screen", 0.5, True), ("camera", 0.5, True), ("screen", -1.0, False)):
            self.setUp()
            queue, eye = self.subscriber(), self.g["_vision_eyes"][source]
            ws = Socket(self.g["_vision_eyes"], source=source, frames=(b"before", b"after", b"after 2"))

            async def after_a_while(receive=ws.receive, eye=eye, pause=pause):
                message = await receive()
                if message.get("bytes") == b"after":        # nothing came for this long
                    eye.frame_ts -= self.g["VISION_FRAMES_EXPIRE_SEC"] + pause
                return message

            ws.receive = after_a_while
            asyncio.run(self.g["ws_camera"](ws))
            first = [isinstance(item, tuple) and item[0].get("first", False) for item in self.sent(queue)]
            self.assertEqual(first, [True, again, False], (source, pause))

    def test_the_first_frame_says_so_only_once_the_service_is_there_to_hear_it(self):
        eyes, queues = self.g["_vision_eyes"], []
        ws = Socket(eyes, source="screen", frames=(b"nobody hears this", b"shot", b"shot 2"))
        receive = ws.receive

        async def late_subscriber():
            message = await receive()
            if len(ws.messages) == 2:                       # the first frame was taken: the service subscribes now
                queues.append(self.subscriber())
            return message

        ws.receive = late_subscriber
        asyncio.run(self.g["ws_camera"](ws))
        self.assertEqual(self.sent(queues[0]), [({"type": "frame", "source": "screen", "first": True}, b"shot"),
                                                ({"type": "frame", "source": "screen"}, b"shot 2")])

    def test_what_names_a_frame(self):
        name = self.g["_vision_frame_name"]
        self.assertIsNone(name("camera"))                   # the camera's frames travel alone, as they always did
        self.assertEqual(json.loads(name("camera", True)), {"type": "frame", "source": "camera", "first": True})
        self.assertEqual(json.loads(name("screen")), {"type": "frame", "source": "screen"})
        self.assertEqual(json.loads(name("screen", True)), {"type": "frame", "source": "screen", "first": True})

    def test_the_feed_names_a_screen_frame_right_before_it(self):
        g, events = self.g, []

        class Feed:
            client, headers, query_params = SimpleNamespace(host="127.0.0.1"), {}, {"sources": "camera,screen"}

            async def accept(self):
                events.append("accept")

            async def send_text(self, text):
                events.append(("text", json.loads(text)))
                if len(events) == 2:                        # the prompt went out: now a screen's frame, then a camera's
                    self.takes = g["_vlm_subscribers"][0][2]
                    queue = g["_vlm_subscribers"][0][1]
                    queue.put_nowait((g["_vision_frame_name"]("screen"), b"shot"))
                    queue.put_nowait(b"face")

            async def send_bytes(self, data):
                events.append(("bytes", data))
                if data == b"face":
                    raise Gone()

        feed = Feed()
        asyncio.run(g["ws_vlm_feed"](feed))
        self.assertEqual(feed.takes, frozenset({"camera", "screen"}), "it asked for both kinds by name")
        self.assertEqual(events[0], "accept")
        self.assertEqual(events[1][1]["type"], "prompt_update")
        self.assertEqual(events[2:], [("text", {"type": "frame", "source": "screen"}), ("bytes", b"shot"),
                                      ("bytes", b"face")])
        self.assertEqual(g["_vlm_subscribers"], [])

    def test_a_subscriber_of_the_older_contract_gets_the_cameras_frames_only(self):
        """A vision service that does not ask for a screen's frames would take them for the camera's. It gets none,
        and while no subscriber takes them she sees no screen: the eye opens with a frame that went on to one."""
        old = self.subscriber(sources=("camera",))
        self.screen.joined()
        self.screen.frame()                                 # an earlier share, seen by a service that could
        self.screen.take("a spreadsheet")
        self.screen.left()
        asyncio.run(self.g["ws_camera"](Socket(self.g["_vision_eyes"], source="screen", frames=(b"shot", b"shot 2"))))
        self.assertEqual(self.sent(old), [])
        self.assertEqual(self.screen.frame_ts, 0.0, "no frame went on: the screen's eye never opened")
        asyncio.run(self.g["ws_camera"](Socket(self.g["_vision_eyes"], frames=(b"face",))))
        self.assertEqual(self.sent(old), [({"type": "frame", "source": "camera", "first": True}, b"face")])

    def test_what_a_subscriber_asks_for(self):
        sources = self.g["_vision_feed_sources"]
        self.assertEqual(sources("camera,screen"), frozenset({"camera", "screen"}))
        self.assertEqual(sources(" screen , camera "), frozenset({"camera", "screen"}))
        self.assertEqual(sources("screen"), frozenset({"screen"}))
        for nothing in (None, "", "tv", ",", "SCREEN"):     # the older contract, or words it does not know
            self.assertEqual(sources(nothing), frozenset({"camera"}), nothing)

    def test_a_frame_opens_the_eye_of_its_own_source_only(self):
        self.subscriber()
        snapshots = []
        ws = Socket(self.g["_vision_eyes"], source="screen", frames=(b"shot",))
        receive = ws.receive

        async def watched():
            snapshots.append((self.camera.seeing(), self.screen.seeing()))
            return await receive()

        ws.receive = watched
        asyncio.run(self.g["ws_camera"](ws))
        self.assertEqual(snapshots, [(False, False), (False, True)])       # before its frame, after its frame
        self.assertEqual((self.camera.seeing(), self.screen.seeing()), (False, False))

    def polled(self, answers):
        """Runs the gateway's poll loop over the vision service's `answers` (one for each poll); returns what each
        eye saw after each poll. aiohttp and the pauses are stand-ins."""
        g, seen = self.g, []
        answers = list(answers)

        class Reply:
            def __init__(self, data):
                self.data = data

            async def __aenter__(self):
                return self

            async def __aexit__(self, *error):
                return False

            async def json(self):
                if isinstance(self.data, Exception):
                    raise self.data
                return self.data

        class Session:
            def __init__(self, timeout=None):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *error):
                return False

            def get(self, url):
                assert url == "http://127.0.0.1:8014/api/latest", url
                return Reply(answers.pop(0))

        async def pause(seconds):
            seen.append((self.camera.fresh(), self.screen.fresh()))
            if not answers:
                raise asyncio.CancelledError()

        g["aiohttp"] = SimpleNamespace(ClientSession=Session, ClientTimeout=lambda total: None)
        g["asyncio"] = SimpleNamespace(sleep=pause)
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(g["_vision_poll_loop"]())
        return seen

    def test_the_poll_loop_gives_each_eye_its_own_description(self):
        for eye in (self.camera, self.screen):
            eye.joined()
            eye.frame()
        seen = self.polled([
            {"ok": True, "description": "", "fps": 0.0, "screen": "a code editor"},     # a screen alone is seen
            {"ok": True, "description": "a man at a desk", "fps": 1.0, "screen": "a code editor"},
            {"ok": True, "description": "a man at a desk", "fps": 1.0},                 # an older service: no "screen"
            {"ok": False, "description": "never", "screen": "never"},                   # not ready: nothing is taken
            ValueError("not JSON"), ["not", "a", "table"],
            {"ok": True, "description": None, "screen": 7},                             # odd values do no harm
        ])
        self.assertEqual(seen[0], ("", "a code editor"))
        self.assertEqual(seen[1], ("a man at a desk", "a code editor"))
        self.assertEqual(seen[2:6], [("a man at a desk", "a code editor")] * 4)
        self.assertEqual(seen[6], ("a man at a desk", "7"))

    def test_the_status_says_what_each_eye_sees(self):
        self.see(camera="a man at a desk")
        self.g["aiohttp"] = SimpleNamespace(ClientSession=lambda timeout=None: (_ for _ in ()).throw(OSError("down")),
                                            ClientTimeout=lambda total: None)
        status = asyncio.run(self.g["vision_status"]())
        self.assertEqual({k: status[k] for k in ("ok", "enabled", "service", "description", "last_description",
                                                  "camera_clients", "screen_description", "screen_clients")},
                         {"ok": True, "enabled": True, "service": None, "description": "a man at a desk",
                          "last_description": "a man at a desk", "camera_clients": 1, "screen_description": "",
                          "screen_clients": 0})
        self.assertLessEqual(status["description_age_s"], 1.0)
        self.see(screen="a code editor")
        self.camera.left()
        status = asyncio.run(self.g["vision_status"]())
        self.assertEqual((status["description"], status["camera_clients"], status["screen_description"],
                          status["screen_clients"]), ("", 0, "a code editor", 1))

    def test_the_status_says_whose_pictures_she_sees_and_the_short_one_asks_nobody(self):
        asked = []
        self.g["aiohttp"] = SimpleNamespace(ClientSession=lambda timeout=None: asked.append(1) or (_ for _ in ()).throw(OSError()),
                                            ClientTimeout=lambda total: None)
        self.g["_vision_clients"].update(camera=(object(), "k3j9x1", False), screen=(object(), "", True))
        status = asyncio.run(self.g["vision_status"](brief=True))
        self.assertEqual((status["camera_by"], status["screen_by"], status["enabled"], status["service"], asked),
                         ("k3j9x1", "", True, None, []), "a window without a name shows her something too")
        self.g["_vision_clients"].clear()
        status = asyncio.run(self.g["vision_status"]())
        self.assertEqual((status["camera_by"], status["screen_by"], asked), (None, None, [1]))

    def test_nothing_but_the_eye_itself_writes_a_description(self):
        tree = ast.parse(SRC)
        funcs = {n.name: ast.get_source_segment(SRC, n) for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        writers = [name for name, src in funcs.items()
                   if any(".desc =" in line or ".desc_ts =" in line or ".frame_ts =" in line for line in src.splitlines())]
        self.assertEqual(writers, ["_Eye"])


class Window:
    """A /ws/camera client that stays: one of her windows with its camera or its share on. The test sends its frames;
    a close by the gateway ends it, as a browser answers one."""

    def __init__(self, source, by=None, stuck=False, surface=None, host="127.0.0.1"):
        words = {"source": source, "by": by, "surface": surface}
        self.query_params = {name: value for name, value in words.items() if value is not None}
        self.client, self.headers = SimpleNamespace(host=host), {}
        self.incoming, self.closed, self.stuck = asyncio.Queue(), None, stuck

    async def accept(self):
        pass

    async def receive(self):
        return await self.incoming.get()

    async def close(self, code=1000, reason=""):
        self.closed = (code, reason)
        if self.stuck:                                      # a browser that went away without a word
            raise RuntimeError("the connection is gone")
        self.incoming.put_nowait({"type": "websocket.disconnect"})

    async def show(self, *frames):
        for frame in frames:
            self.incoming.put_nowait({"type": "websocket.receive", "bytes": frame})
        await settled()


async def settled():
    """Everything that can run now has run."""
    for _ in range(12):
        await asyncio.sleep(0)


class OneOfEachForHerTwoWindows(unittest.IsolatedAsyncioTestCase):
    """The Use page and her desktop window can both show her a camera and a screen. She has one description for each,
    so there is one camera and one screen at a time: the newest. The window before it is told, and either window can
    switch off what the other one shows her."""

    def setUp(self):
        self.g = load()
        self.queue = asyncio.Queue(maxsize=50)
        self.g["_vlm_subscribers"].append((object(), self.queue, frozenset({"camera", "screen"})))
        self.camera, self.screen = self.g["_vision_eyes"]["camera"], self.g["_vision_eyes"]["screen"]
        self.tasks = []

    async def asyncTearDown(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def connect(self, source, by=None, **how):
        window = Window(source, by, **how)
        self.tasks.append(asyncio.create_task(self.g["ws_camera"](window)))
        await settled()
        return window

    def frames(self):
        out = [self.queue.get_nowait() for _ in range(self.queue.qsize())]
        return [item if isinstance(item, bytes) else (json.loads(item[0]).get("first", False), item[1])
                for item in out if not isinstance(item, str)]

    async def status(self):
        status = await self.g["vision_status"](brief=True)
        return {k: status[k] for k in ("camera_by", "camera_clients", "screen_by", "screen_clients")}

    async def test_the_newest_window_shows_her_the_screen_and_the_one_before_is_told(self):
        page = await self.connect("screen", "page1")
        await page.show(b"a", b"b")
        self.screen.take("a spreadsheet")
        self.assertEqual((self.screen.fresh(), await self.status()),
                         ("a spreadsheet", {"camera_by": None, "camera_clients": 0, "screen_by": "page1", "screen_clients": 1}))
        pet = await self.connect("screen", "pet2")
        self.assertEqual(self.screen.fresh(), "", "what the page showed her is over at once")
        self.assertEqual(page.closed[0], self.g["VISION_REPLACED"])
        await pet.show(b"c", b"d")
        self.screen.take("a spreadsheet")                   # the service has not seen the new picture yet
        self.assertEqual(self.screen.fresh(), "")
        self.screen.take("a chat window")
        self.assertEqual(self.screen.fresh(), "a chat window")
        self.assertEqual(self.frames(), [(True, b"a"), (False, b"b"), (True, b"c"), (False, b"d")],
                         "the new window's first picture starts the screen afresh for the vision service")
        self.assertEqual(await self.status(), {"camera_by": None, "camera_clients": 0, "screen_by": "pet2", "screen_clients": 1})

    async def test_pictures_of_the_window_before_no_longer_count(self):
        page = await self.connect("screen", "page1", stuck=True)      # its close is not answered: it goes on sending
        await page.show(b"a")
        pet = await self.connect("screen", "pet2")
        await page.show(b"late")
        await pet.show(b"c")
        self.assertEqual(self.frames(), [(True, b"a"), (True, b"c")])
        self.assertEqual((await self.status())["screen_by"], "pet2")
        page.incoming.put_nowait({"type": "websocket.disconnect"})    # it leaves at last: nothing changes for the other
        await settled()
        self.screen.take("a chat window")
        self.assertEqual((self.screen.fresh(), (await self.status())["screen_by"]), ("a chat window", "pet2"))

    async def test_nothing_is_seen_any_more_when_the_newest_leaves_though_the_one_before_hangs(self):
        """A phone showed her its camera and fell asleep; the PC's camera took its place and is switched off."""
        for source in ("camera", "screen"):
            self.setUp()
            eye = self.g["_vision_eyes"][source]
            phone = await self.connect(source, "phone1", stuck=True)
            await phone.show(b"a")
            page = await self.connect(source, "page1")
            await page.show(b"b", b"c")
            eye.take("a cat")                               # what the phone showed her last
            eye.take("a man at a desk")
            self.assertEqual(eye.fresh(), "a man at a desk")
            page.incoming.put_nowait({"type": "websocket.disconnect"})
            await settled()
            status = await self.status()
            self.assertEqual((status[f"{source}_by"], status[f"{source}_clients"]), (None, 1), "the phone still hangs")
            self.assertEqual((eye.fresh(), self.g["vision_suffix_for"]("hello")), ("", ""), "she sees nothing at once")

    async def test_a_camera_and_a_screen_are_not_in_each_others_way(self):
        page = await self.connect("camera", "page1")
        pet = await self.connect("screen", "pet2")
        await page.show(b"face", b"face 2")
        await pet.show(b"shot")
        self.assertEqual((page.closed, pet.closed), (None, None))
        self.assertEqual(self.frames(), [(True, b"face"), b"face 2", (True, b"shot")])
        self.assertEqual(await self.status(), {"camera_by": "page1", "camera_clients": 1, "screen_by": "pet2", "screen_clients": 1})

    async def test_either_window_switches_off_what_the_other_one_shows_her(self):
        for source in ("camera", "screen"):
            self.setUp()
            eye, page = self.g["_vision_eyes"][source], await self.connect(source, "page1", stuck=source == "screen")
            await page.show(b"a")
            eye.take("a man at a desk")
            self.assertEqual(eye.fresh(), "a man at a desk")
            answer = await self.g["vision_stop"](Ask({"source": source}))
            self.assertEqual(answer, {"ok": True, "source": source, "stopped": True})
            self.assertEqual((eye.fresh(), self.g["vision_suffix_for"]("hello")), ("", ""), "she is blind there at once")
            self.assertIsNone((await self.status())[f"{source}_by"])
            await page.show(b"late")                        # a window that has not heard it yet
            self.assertEqual(page.closed[0], self.g["VISION_STOPPED"])
            self.assertEqual([f for f in self.frames() if f == b"late" or f[1] == b"late"], [])
            answer = await self.g["vision_stop"](Ask({"source": source}))
            self.assertEqual(answer, {"ok": True, "source": source, "stopped": False}, "nothing is on there any more")

    async def test_only_her_own_page_switches_anything_off(self):
        page = await self.connect("screen", "page1")
        await page.show(b"a")
        for request, status in ((Ask({"source": "screen"}, own=False), 403), (Ask({"source": "screen"}, action="open-pet"), 403),
                                (Ask({"source": "tv"}), 400), (Ask({}), 400), (Ask({"source": ["screen"]}), 400)):
            with self.assertRaises(Refused) as caught:
                await self.g["vision_stop"](request)
            self.assertEqual(caught.exception.status_code, status)
        self.assertEqual((page.closed, (await self.status())["screen_by"]), (None, "page1"))

    async def test_a_window_names_itself_in_a_few_letters(self):
        name = self.g["_vision_window"]
        self.assertEqual([name(v) for v in ("k3j9x1", "A-b_9", None, "", "x" * 33, "a b", "<b>", "a\n")],
                         ["k3j9x1", "A-b_9", "", "", "", "", "", ""])
        unnamed = await self.connect("camera")
        self.assertEqual((await self.status())["camera_by"], "")
        unnamed.incoming.put_nowait({"type": "websocket.disconnect"})
        await settled()
        self.assertEqual(await self.status(), {"camera_by": None, "camera_clients": 0, "screen_by": None, "screen_clients": 0})


class SheStandsOnTheSharedDesktop(unittest.TestCase):
    """While her desktop window is open, a shared screen can show her too. Her eyes are asked to leave her out, and a
    turn says that the figure can be she herself; without her window, without a screen, or with pictures that cannot
    show her, not a word of it: a character in them is somebody else."""

    def setUp(self):
        self.g, self.open, self.asked = load(), True, 0
        self.g["pet_window"].running = self.running

    def running(self):
        self.asked += 1
        return self.open

    def share(self, **how):
        eye = self.g["_vision_eyes"]["screen"]
        self.g["_vision_take_over"]("screen", Window("screen", "page1", **how))
        eye.joined()
        eye.frame()
        eye.take("a code editor")

    def test_her_eyes_leave_her_out_of_the_screen_and_only_there(self):
        for lang, words in (("ENGLISH", "that is only you"), ("CHINESE", "那只是你自己"), ("JAPANESE", "あなた自身")):
            self.setUp()
            self.g["_vision_lang"] = lang
            self.share()
            there = json.loads(self.g["_vision_prompt_message"]())
            self.assertIn(words, there["prompts"]["screen"], lang)
            self.assertNotIn(words, there["prompt"], lang)
            self.open, self.g["_vision_desktop"] = False, (0.0, False)
            away = json.loads(self.g["_vision_prompt_message"]())
            self.assertNotIn(words, away["prompts"]["screen"], lang)
            self.assertEqual((there["with_her"], away["with_her"]), (["screen"], []), "so does the vision service")
            self.assertEqual(there["prompts"]["screen"].replace(self.g["_VISION_ON_DESKTOP"][lang][0], ""), away["prompts"]["screen"])
            for text in (there["prompts"]["screen"], away["prompts"]["screen"]):
                self.assertNotIn("{", text)
                self.assertNotIn("  ", text)

    def test_a_turn_says_that_the_figure_can_be_her(self):
        for lang, words in (("ENGLISH", "you stand on that desktop yourself"), ("CHINESE", "那就是你"), ("JAPANESE", "それはあなたです")):
            self.setUp()
            self.g["_vision_lang"] = lang
            self.assertEqual(self.g["vision_suffix_for"]("hello"), "", "nothing is shared")
            self.share()
            suffix = self.g["vision_suffix_for"]("hello")
            self.assertLess(suffix.index("a code editor"), suffix.index(words), lang)
            self.open, self.g["_vision_desktop"] = False, (0.0, False)
            self.assertNotIn(words, self.g["vision_suffix_for"]("hello"), lang)

    def test_pictures_that_cannot_show_her_say_nothing_of_it(self):
        """The characters of a game in a shared window, or on another PC's screen, are not she."""
        for how, she in (({"surface": "monitor"}, True), ({"surface": ""}, True), ({}, True),       # Firefox says nothing
                         ({"surface": "window"}, False), ({"surface": "browser"}, False),
                         ({"surface": "monitor", "host": "100.101.102.103"}, False)):
            self.setUp()
            self.g["_vision_lang"] = "ENGLISH"
            self.share(**how)
            message = json.loads(self.g["_vision_prompt_message"]())
            self.assertEqual(("that is only you" in message["prompts"]["screen"], message["with_her"]),
                             (she, ["screen"] if she else []), how)
            self.assertEqual("you stand on that desktop yourself" in self.g["vision_suffix_for"]("hello"), she, how)

    def test_a_camera_alone_says_nothing_of_it(self):
        self.g["_vision_take_over"]("camera", Window("camera", "page1"))
        eye = self.g["_vision_eyes"]["camera"]
        eye.joined()
        eye.frame()
        eye.take("a man at a desk")
        self.assertEqual((self.g["vision_suffix_for"]("hello"), self.asked), ("（你在视频中看到：a man at a desk）", 0))
        self.assertEqual((json.loads(self.g["_vision_prompt_message"]())["with_her"], self.asked), ([], 0))

    def test_her_window_is_asked_for_now_and_then_not_every_time(self):
        for _ in range(20):
            self.g["_vision_on_desktop"]()
        self.assertEqual(self.asked, 1)
        when, there = self.g["_vision_desktop"]
        self.g["_vision_desktop"] = (when - 2.1, there)
        self.open = False
        self.assertFalse(self.g["_vision_on_desktop"]())
        self.g["pet_window"].supported = lambda: False      # a system without her window: nothing is asked
        self.g["_vision_desktop"] = (0.0, False)
        self.assertFalse(self.g["_vision_on_desktop"]())
        self.assertEqual(self.asked, 2)

    def test_her_eyes_hear_of_it_when_her_window_is_closed_or_opened_out_there(self):
        """With its own X, or with pet.py: no request says so, and she may not say a word for a long time."""
        queue, told, later = asyncio.Queue(maxsize=50), [], [True, False, False, True]
        self.g["_vlm_subscribers"].append((object(), queue, frozenset({"screen"})))
        self.share()

        class Session:
            __init__ = lambda self, timeout=None: None

            async def __aenter__(self):
                return self

            async def __aexit__(self, *error):
                return False

            def get(self, url):
                raise OSError("the vision service is down")

        async def pause(seconds):
            told.append([json.loads(queue.get_nowait())["with_her"] for _ in range(queue.qsize())])
            if not later:
                raise asyncio.CancelledError()
            self.open, self.g["_vision_desktop"] = later.pop(0), (0.0, False)

        self.g["aiohttp"] = SimpleNamespace(ClientSession=Session, ClientTimeout=lambda total: None)
        self.g["asyncio"] = SimpleNamespace(sleep=pause)
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(self.g["_vision_poll_loop"]())
        self.assertEqual(told, [[["screen"]], [], [[]], [], [["screen"]]], "once at each change")

    def test_her_eyes_hear_of_it_when_her_window_opens_and_when_a_screen_is_shared(self):
        queue = asyncio.Queue(maxsize=3)
        self.g["_vlm_subscribers"].append((object(), queue, frozenset({"camera", "screen"})))
        self.g["_vision_lang"], self.open = "ENGLISH", False
        self.g["_vision_on_desktop"]()                      # a moment ago she was not there
        self.share()
        self.open = True
        self.g["_vision_desktop_changed"]()
        self.assertIn("that is only you", json.loads(queue.get_nowait())["prompts"]["screen"])
        self.g["_vision_clients"].clear()
        asyncio.run(self.g["ws_camera"](Socket(self.g["_vision_eyes"], frames=(b"face",))))
        self.assertIsInstance(queue.get_nowait(), tuple, "a camera needs no new prompt")
        asyncio.run(self.g["ws_camera"](Socket(self.g["_vision_eyes"], source="screen", frames=(b"shot",))))
        self.assertIn("that is only you", json.loads(queue.get_nowait())["prompts"]["screen"])
        self.assertEqual(queue.get_nowait()[1], b"shot", "the prompt goes before the first picture")
        self.g["VLM_URL"] = ""                              # her eyes are off: nobody to tell
        self.g["_vision_desktop_changed"]()
        self.assertTrue(queue.empty())


if __name__ == "__main__":
    unittest.main()
