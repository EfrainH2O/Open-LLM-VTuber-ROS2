"""Fork-only checks for the robot bridge (no pytest needed):

    .venv/bin/python tests/robot_fork_test.py

Uses fakes for the frontend and TTS, so it runs without a server, model or robot.
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # upstream's top-level `prompts` package

from open_llm_vtuber.robot import external_speech as es  # noqa: E402

PLAYBACK_S = 0.6  # how long the fake tablet takes to finish playing a turn


def install_fakes(spoken: list[str]) -> None:
    """Replace the pipeline pieces that need models/frontend with fast fakes."""

    def fake_pipeline(ctx):
        async def gen(text):
            yield es.SentenceOutput(display_text=SimpleNamespace(text=text), tts_text=text, actions=None)
        return gen

    async def fake_output(output, **_):
        spoken.append(output.tts_text)
        return output.tts_text

    async def fake_finalize(**_):
        await asyncio.sleep(PLAYBACK_S)  # waits for "frontend-playback-complete"

    async def fake_start(send):
        pass

    es._pipeline = fake_pipeline
    es.process_agent_output = fake_output
    es.finalize_conversation_turn = fake_finalize
    es.send_conversation_start_signals = fake_start
    es.cleanup_conversation = lambda *a: None
    es.IDLE_S = 0.3


def make_speech() -> es.ExternalSpeech:
    ctx = SimpleNamespace(history_uid=None, agent_engine=None, character_config=None,
                          live2d_model=None, tts_engine=None, translate_engine=None)
    ws = SimpleNamespace(send_text=None)
    handler = SimpleNamespace(client_contexts={"robot": ctx}, client_connections={"robot": ws},
                              current_conversation_tasks={})
    return es.ExternalSpeech(handler, "robot")


async def text_during_playback_wait_is_not_stuck() -> None:
    """Regression: a text arriving while the previous turn waits for playback was left in the
    queue until a third text came."""
    spoken: list[str] = []
    install_fakes(spoken)
    speech = make_speech()
    speech.say("こんにちは。")
    await asyncio.sleep(es.IDLE_S + 0.1)   # turn 1 idle -> now waiting for playback
    speech.say("今日はいい天気ですね。")
    await asyncio.sleep(es.IDLE_S + PLAYBACK_S * 2 + 0.5)
    assert spoken == ["こんにちは。", "今日はいい天気ですね。"], f"second text stuck: {spoken}"


async def burst_is_one_turn() -> None:
    spoken: list[str] = []
    install_fakes(spoken)
    speech = make_speech()
    for t in ["一", "二", "三"]:
        speech.say(t)
    await asyncio.sleep(es.IDLE_S + PLAYBACK_S + 0.3)
    assert spoken == ["一", "二", "三"], spoken
    assert speech.task.done()


async def client_gone_does_not_spin() -> None:
    spoken: list[str] = []
    install_fakes(spoken)
    speech = make_speech()
    speech.ws_handler.client_contexts.clear()
    speech.say("誰もいない")
    await asyncio.sleep(0.2)
    assert speech.task.done() and speech.queue.empty() and spoken == []


R = "robot-1"      # the robot whose tablet is client "robot" in make_bridge()
R2 = "kachaka-2"
VT_SECRET = "vtuber-secret"


def make_bridge():
    """A bridge with robot R's tablet connected as client "robot"; Kachaka speech is recorded."""
    import numpy as np
    from open_llm_vtuber.robot.bridge import RobotBridge
    from open_llm_vtuber.robot.tts_voices import TtsVoices

    b = RobotBridge.__new__(RobotBridge)
    b.ws_handler = SimpleNamespace(current_conversation_tasks={}, received_data_buffers={"robot": np.ones(5)},
                                   client_contexts={}, client_connections={})
    b.enabled, b.token, b.legacy_token = True, VT_SECRET, ""
    b.chars_per_sec, b.lead_ms = 6.0, 400
    b.robots, b.by_uid, b.pending, b.known = {}, {}, {}, None
    b._conn, b.saved = None, {}
    b.tts_voices = TtsVoices(path="")   # no voices: conf.yaml's TTS
    b.link(R).uid, b.by_uid["robot"] = "robot", R
    b.spoken = []
    b.spoken_by = []

    async def send_speak(robot_id, text):
        b.spoken.append(text)
        b.spoken_by.append((robot_id, text))
    b.send_speak = send_speak
    return b


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_text(self, data):
        self.sent.append(data)


async def teleop_blocks_ai_triggers_on_robot_only() -> None:
    b = make_bridge()
    ws = FakeWS()
    assert not await b.reject_if_blocked(ws, "robot", "mic-audio-end")      # not teleoperated
    b.set_teleop(R, True)
    assert await b.reject_if_blocked(ws, "robot", "mic-audio-end")
    assert await b.reject_if_blocked(ws, "robot", "text-input")
    assert await b.reject_if_blocked(ws, "robot", "ai-speak-signal")
    assert len(b.ws_handler.received_data_buffers["robot"]) == 0             # mic audio dropped
    assert "conversation-chain-end" in ws.sent[0]                             # frontend leaves "thinking"
    assert not await b.reject_if_blocked(ws, "pc-browser", "text-input")    # other clients unaffected
    assert not await b.reject_if_blocked(ws, "robot", "fetch-history-list")
    b.set_teleop(R, False)
    assert not await b.reject_if_blocked(ws, "robot", "text-input")


async def teleop_keeps_operator_voice_but_mutes_ai_sentences() -> None:
    b = make_bridge()
    b.set_teleop(R, True)
    await b.on_audio_play_start("robot", {"display_text": {"robot_say": "AIの答え", "robot_source": "ai"}})
    await b.on_audio_play_start("robot", {"display_text": {"robot_say": "操作者の声", "robot_source": "operator"}})
    assert b.spoken == ["操作者の声"]
    b.set_teleop(R, False)
    await b.on_audio_play_start("robot", {"display_text": {"robot_say": "AIの答え", "robot_source": "ai"}})
    assert b.spoken == ["操作者の声", "AIの答え"]
    await b.on_audio_play_start("pc-browser", {"display_text": {"robot_say": "PC", "robot_source": "ai"}})
    assert b.spoken_by == [(R, "操作者の声"), (R, "AIの答え")]   # only robot clients drive a Kachaka


async def sentences_are_labelled_by_source() -> None:
    import json
    from open_llm_vtuber.robot.bridge import RobotWebSocket
    from open_llm_vtuber.robot.external_speech import OPERATOR_SPEECH

    b = make_bridge()
    b.link(R).timing = SimpleNamespace(estimate_ms=lambda t: 0, lead_ms=0)
    inner = FakeWS()
    ws = RobotWebSocket(inner, b, R)
    payload = json.dumps({"type": "audio", "audio": None, "display_text": {"text": "こんにちは"}})
    await ws.send_text(payload)                       # LLM conversation context

    async def as_operator():
        OPERATOR_SPEECH.set(True)
        await ws.send_text(payload)
    await asyncio.create_task(as_operator())          # operator speech worker context
    sources = [json.loads(m)["display_text"]["robot_source"] for m in inner.sent]
    assert sources == ["ai", "operator"], sources


async def robot_webview_is_not_told_to_start_its_mic() -> None:
    """Regression: upstream greets every client with start-mic; the tablet WebView has no mic
    (the app owns it), so its VAD failed with "Failed to start VAD". Other messages still pass."""
    import json
    from open_llm_vtuber.robot.bridge import RobotWebSocket

    inner = FakeWS()
    ws = RobotWebSocket(inner, make_bridge(), R)
    await ws.send_text(json.dumps({"type": "control", "text": "start-mic"}))   # as upstream sends it
    await ws.send_text(json.dumps({"type": "control", "text": "stop-mic"}))
    await ws.send_text(json.dumps({"type": "full-text", "text": "start-mic"}))
    assert [json.loads(m) for m in inner.sent] == [
        {"type": "control", "text": "stop-mic"}, {"type": "full-text", "text": "start-mic"}], inner.sent


async def tts_failure_still_gets_a_mouth_track() -> None:
    """Regression: edge-tts 403 -> audio None -> the tablet kept "Thinking..." and Kachaka was silent."""
    import json
    from open_llm_vtuber.robot.lipsync import KachakaTiming

    b = make_bridge()
    timing = b.link(R).timing = KachakaTiming(chars_per_sec=6.0, lead_ms=400)
    silent = json.dumps({"type": "audio", "audio": None, "volumes": [], "slice_length": 20,
                         "display_text": {"text": "[joy] こんにちは"}})
    out = json.loads(b.transform_audio(silent, operator=True, robot_id=R))
    assert out["audio"], "no mouth track"
    assert out["display_text"]["robot_say"] == "こんにちは"
    expected = timing.estimate_ms("こんにちは") // 20       # 5 chars: 400 + 833 ms
    assert abs(len(out["volumes"]) - expected) <= 2, (len(out["volumes"]), expected)
    assert max(out["volumes"][:20]) == 0 and max(out["volumes"]) > 0.3   # lead-in silent, then speech


def _wav_b64(ms: int = 500) -> str:
    import base64
    import io
    from pydub import AudioSegment

    buf = io.BytesIO()
    AudioSegment.silent(duration=ms, frame_rate=16000).export(buf, format="wav")
    return base64.b64encode(buf.getvalue()).decode()


async def robot_without_a_voice_is_heard_through_its_tablet() -> None:
    """The tablet is the voice (robot-server: voice "tablet"; the tablet's default, and the only
    choice for a robot with no speech service): the TTS audio is the voice. The payload stays as
    the TTS made it and unmuted, and no speak command goes to the robot."""
    import json

    b = make_bridge()
    audio = _wav_b64()
    payload = json.dumps({"type": "audio", "audio": audio, "volumes": [0.1] * 25, "slice_length": 20,
                          "display_text": {"text": "[joy] こんにちは"}})
    kachaka = json.loads(b.transform_audio(payload, robot_id=R))["display_text"]
    assert kachaka["robot_voice"] == "robot" and kachaka["robot_say"] == "こんにちは"   # the default

    await b._on_message(json.dumps({"type": "voice", "robot": R, "output": "tablet"}))
    await b._on_message(json.dumps({"type": "voice", "robot": R, "output": "loudspeaker"}))   # unknown: ignored
    await b._on_message(json.dumps({"type": "voice", "output": "robot"}))                     # no robot: dropped
    assert b.link(R).voice.name == "tablet" and b.link(R2).voice.name == "robot"   # per robot
    out = json.loads(b.transform_audio(payload, operator=True, robot_id=R))
    assert out["audio"] == audio and out["volumes"] == [0.1] * 25      # not re-timed
    assert "robot_say" not in json.dumps(out)                          # the tablet mutes on that marker
    assert out["display_text"] == {"text": "[joy] こんにちは", "robot_source": "operator", "robot_voice": "tablet"}

    # the tablet plays it: nothing for Kachaka to say, but what the robot had not answered is dropped
    answer = asyncio.create_task(asyncio.sleep(0.05))
    b.ws_handler.current_conversation_tasks["robot"] = answer
    b.link(R).pending_heard = "それと"
    await b.on_audio_play_start("robot", {"display_text": out["display_text"]})
    assert b.spoken == [] and b.link(R).pending_heard == "" and b.link(R).spoken_turn is answer
    await answer

    # no avatar page on that tablet (make_bridge has none): no audio can play there, so the
    # operator's words still go to the robot, which says them if it can
    await b._on_message(json.dumps({"type": "speech", "robot": R, "text": "聞こえますか"}))
    assert b.spoken == ["聞こえますか"]
    # a failed TTS leaves the sentence shown but silent: no synthetic mouth track pretending to speak
    silent = json.dumps({"type": "audio", "audio": None, "display_text": {"text": "こんにちは"}})
    assert json.loads(b.transform_audio(silent, robot_id=R))["audio"] is None

    await b._on_message(json.dumps({"type": "voice", "robot": R, "output": "robot"}))   # switched to Kachaka
    assert json.loads(b.transform_audio(payload, robot_id=R))["display_text"]["robot_say"] == "こんにちは"


async def operator_emotion_is_stored_and_wheel_capped() -> None:
    import json

    b = make_bridge()
    await b._on_message(json.dumps({"type": "expression", "robot": R, "name": "joy"}))
    assert b.link(R).expression == "joy"
    await b._on_message(json.dumps({"type": "expression", "robot": R, "name": 3}))   # junk ignored
    await b._on_message(json.dumps({"type": "expression", "name": "sad"}))           # no robot: dropped
    assert b.link(R).expression == "joy"
    emo = {f"e{i}": i for i in range(11)}
    b.ws_handler.default_context_cache = SimpleNamespace(live2d_model=SimpleNamespace(emo_map=emo))
    assert b.emotions() == [f"e{i}" for i in range(8)]
    del b.ws_handler.default_context_cache
    assert b.emotions() == []


async def operator_emotion_shown_and_kept_after_each_turn() -> None:
    """The avatar shows the wheel's emotion, and gets it back after the frontend's end-of-turn reset."""
    import json
    from open_llm_vtuber.robot.bridge import RobotWebSocket

    b = make_bridge()
    model = SimpleNamespace(live2d_model=SimpleNamespace(emo_map={"neutral": 0, "joy": 3}))
    inner = FakeWS()
    ws = RobotWebSocket(inner, b, R)
    b.link(R).ctx = model
    b.ws_handler.client_connections = {"robot": ws}
    await b._on_message(json.dumps({"type": "expression", "robot": R, "name": "joy"}))
    clip = json.loads(inner.sent[-1])
    assert clip["type"] == "audio" and clip["actions"] == {"expressions": [3]}
    assert clip["display_text"] is None and clip["audio"]       # silent carrier: no subtitle, no Kachaka
    assert clip["robot_say"] == ""                               # tablet keeps the avatar audio muted
    # end of a turn: the frontend resets to default, so the emotion is queued right after
    await ws.send_text(json.dumps({"type": "control", "text": "conversation-chain-end"}))
    assert "conversation-chain-end" in inner.sent[-2]
    assert json.loads(inner.sent[-1])["actions"] == {"expressions": [3]}
    # an emotion the model does not have: nothing sent
    n = len(inner.sent)
    await b._on_message(json.dumps({"type": "expression", "robot": R, "name": "unknown"}))
    await ws.send_text(json.dumps({"type": "control", "text": "conversation-chain-end"}))
    assert len(inner.sent) == n + 1


async def teleop_cancels_running_ai_answer_not_operator_speech() -> None:
    b = make_bridge()
    ai = asyncio.create_task(asyncio.sleep(10))
    b.ws_handler.current_conversation_tasks["robot"] = ai
    b.set_teleop(R, True)
    await asyncio.sleep(0)
    assert ai.cancelled()
    b.set_teleop(R, False)
    op = asyncio.create_task(asyncio.sleep(10))
    b.link(R).speech = SimpleNamespace(task=op)
    b.ws_handler.current_conversation_tasks["robot"] = op
    b.set_teleop(R, True)
    await asyncio.sleep(0)
    assert not op.cancelled()
    op.cancel()


async def heard_speech_becomes_the_robots_next_turn() -> None:
    """Robot hearing: what someone near the robot said runs as a text turn on the robot client.
    Heard during an answer: one merged turn after it. Teleoperated or no tablet: not answered."""
    import json

    b = make_bridge()
    ws = FakeWS()
    triggers = []

    async def trigger(websocket, uid, data):
        triggers.append((websocket, uid, data))
    b.ws_handler.client_connections = {"robot": ws}
    b.ws_handler._handle_conversation_trigger = trigger

    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": " こんにちは "}))
    assert triggers == [(ws, "robot", {"type": "text-input", "text": "こんにちは"})]
    assert json.loads(ws.sent[-1]) == {"type": "user-input-transcription", "text": "こんにちは"}

    answer = asyncio.create_task(asyncio.sleep(0.05))
    b.ws_handler.current_conversation_tasks["robot"] = answer
    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": "ねえ"}))
    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": "聞いてる？"}))
    assert len(triggers) == 1                                  # no overlapping turn
    await answer
    await asyncio.sleep(0.01)
    assert triggers[-1][2] == {"type": "text-input", "text": "ねえ 聞いてる？"}

    b.set_teleop(R, True)
    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": "無視"}))
    b.set_teleop(R, False)
    await b._on_message(json.dumps({"type": "heard", "text": "無視"}))             # no robot: dropped
    await b._on_message(json.dumps({"type": "heard", "robot": R2, "text": "無視"}))  # R2 has no tablet
    b.link(R).uid = None
    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": "無視"}))
    assert len(triggers) == 2


async def kachaka_speaking_drops_what_was_not_answered() -> None:
    """Once Kachaka starts speaking an answer, speech heard while it was being prepared is dropped,
    and so is speech heard until that turn ends. After it, the robot hears again."""
    import json

    b = make_bridge()
    ws = FakeWS()
    triggers = []

    async def trigger(websocket, uid, data):
        triggers.append(data["text"])
    b.ws_handler.client_connections = {"robot": ws}
    b.ws_handler._handle_conversation_trigger = trigger

    answer = asyncio.create_task(asyncio.sleep(0.05))
    b.ws_handler.current_conversation_tasks["robot"] = answer
    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": "それと"}))   # while it thinks
    assert b.link(R).pending_heard == "それと"
    await b.on_audio_play_start("robot", {"display_text": {"robot_say": "はい", "robot_source": "ai"}})
    assert b.spoken == ["はい"] and b.link(R).pending_heard == ""
    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": "まだ話してる"}))   # between sentences
    await answer
    await asyncio.sleep(0.01)
    assert triggers == []
    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": "次の話"}))
    assert triggers == ["次の話"]


def robot_server_tokens():
    """robot-server's app/tokens.py, to check both sides agree on the ticket format."""
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "robot-server" / "app" / "tokens.py"
    spec = importlib.util.spec_from_file_location("robot_server_tokens", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def tickets_from_robot_server_identify_the_robot() -> None:
    from open_llm_vtuber.robot.bridge import verify_ticket

    make_ticket = robot_server_tokens().make_ticket
    ticket = make_ticket(VT_SECRET, R2, ttl_s=60, now=1000)
    assert verify_ticket(VT_SECRET, ticket, now=1030) == R2
    assert verify_ticket(VT_SECRET, ticket, now=1061) is None                     # expired
    assert verify_ticket("another-secret", ticket, now=1030) is None              # not robot-server's
    assert verify_ticket(VT_SECRET, ticket.replace(R2, "kachaka-3"), now=1030) is None   # forged robot id

    b = make_bridge()
    conn = lambda **q: SimpleNamespace(query_params=q)   # noqa: E731
    assert b.robot_id_of(conn(robot_ticket=make_ticket(VT_SECRET, R2, 60))) == R2
    assert b.robot_id_of(conn()) is None                                          # a PC browser
    assert b.robot_id_of(conn(robot_ticket="vt1.kachaka-2.9999999999.bad")) is None
    b.legacy_token = "shared-old-token"
    assert b.robot_id_of(conn(robot_token="shared-old-token")) == "robot-1"      # old tablet app
    await b._on_message('{"type":"robots","list":[{"id":"robot-1"}]}')
    assert b.robot_id_of(conn(robot_ticket=make_ticket(VT_SECRET, R2, 60))) is None   # no longer registered


async def two_robots_never_share_state() -> None:
    """Teleop, emotion, heard text and Kachaka speech of one robot never reach another."""
    import json

    b = make_bridge()
    b.link(R2).uid, b.by_uid["tablet-2"] = "tablet-2", R2
    ws1, ws2 = FakeWS(), FakeWS()
    b.ws_handler.client_connections = {"robot": ws1, "tablet-2": ws2}
    triggers = []

    async def trigger(websocket, uid, data):
        triggers.append((uid, data["text"]))
    b.ws_handler._handle_conversation_trigger = trigger

    await b._on_message(json.dumps({"type": "teleop", "robot": R2, "on": True}))
    assert b.link(R2).teleop and not b.link(R).teleop
    await b._on_message(json.dumps({"type": "heard", "robot": R, "text": "一号の部屋"}))
    await b._on_message(json.dumps({"type": "heard", "robot": R2, "text": "二号の部屋"}))   # R2 teleoperated
    assert triggers == [("robot", "一号の部屋")]
    await b._on_message(json.dumps({"type": "expression", "robot": R2, "name": "sad"}))
    assert b.link(R2).expression == "sad" and b.link(R).expression == ""
    await b._on_message(json.dumps({"type": "spoke", "robot": R2, "chars": 10, "ms": 1000}))
    assert b.link(R2).timing.chars_per_sec != b.link(R).timing.chars_per_sec   # each Kachaka learns its own rate
    await b.on_audio_play_start("tablet-2", {"display_text": {"robot_say": "二号", "robot_source": "operator"}})
    await b.on_audio_play_start("robot", {"display_text": {"robot_say": "一号", "robot_source": "ai"}})
    assert b.spoken_by == [(R2, "二号"), (R, "一号")]
    # the robot's new WebView replaces the old one; the old one's disconnect changes nothing
    b.ws_handler.client_contexts = {}
    b.attach("tablet-2b", R2)
    b.detach("tablet-2")
    assert b.link(R2).uid == "tablet-2b" and b.client_link("tablet-2") is None


def stub_llm():
    """Real BasicMemoryAgents from our conf.yaml, but with a stub LLM (no network). Returns the undo."""
    from open_llm_vtuber.agent import agent_factory

    real = agent_factory.StatelessLLMFactory.create_llm
    agent_factory.StatelessLLMFactory.create_llm = staticmethod(lambda **_: SimpleNamespace(model="stub"))
    return lambda: setattr(agent_factory.StatelessLLMFactory, "create_llm", staticmethod(real))


async def each_robot_has_its_own_memory_and_history() -> None:
    """Hard rule: robot A's conversation never reaches robot B (LLM memory, prompt, history files),
    a PC browser keeps the shared default agent, and robot A's reconnect resumes A's memory only."""
    import json
    import os
    import tempfile

    from open_llm_vtuber.agent.input_types import BatchInput, TextData, TextSource
    from open_llm_vtuber.chat_history_manager import get_history_list, store_message
    from open_llm_vtuber.config_manager.utils import read_yaml, validate_config
    from open_llm_vtuber.robot.bridge import RobotBridge
    from open_llm_vtuber.service_context import ServiceContext
    from open_llm_vtuber.websocket_handler import WebSocketHandler

    conf = validate_config(read_yaml(str(Path(__file__).resolve().parents[2] / "vtuber-conf" / "conf.yaml")))
    conf.character_config.agent_config.agent_settings.basic_memory_agent.use_mcpp = False   # no MCP servers
    restore = stub_llm()
    old_cwd = os.getcwd()
    os.chdir(tempfile.mkdtemp())   # chat_history/ is relative to the working directory
    try:
        default = ServiceContext()
        default.config, default.system_config = conf, conf.system_config
        default.character_config = conf.character_config
        default.live2d_model = SimpleNamespace(emo_str="[neutral], [joy]", emo_map={"neutral": 0, "joy": 1},
                                               live2d_model_name="mao_pro", model_info={})
        await default.init_agent(conf.character_config.agent_config, conf.character_config.persona_prompt)
        shared = default.agent_engine
        handler = WebSocketHandler(default)
        bridge = RobotBridge.__new__(RobotBridge)
        RobotBridge.__init__(bridge, handler)
        handler.robot_bridge = bridge

        async def connect(uid, robot_id=None):
            if robot_id:
                bridge.expect(uid, robot_id)
            ctx = await handler._init_service_context(FakeWS().send_text, uid)
            handler.client_contexts[uid] = ctx
            if robot_id:
                bridge.attach(uid, robot_id)
                ws = FakeWS()
                assert await bridge.intercept(ws, uid, {"type": "create-new-history"})   # what the frontend sends
                assert json.loads(ws.sent[0])["history_uid"] == ctx.history_uid
            return ctx

        a, b, pc = await connect("a", R), await connect("b", R2), await connect("pc")
        assert len({id(a.agent_engine), id(b.agent_engine), id(shared)}) == 3   # three separate memories
        assert pc.agent_engine is shared and pc.character_config.conf_uid == conf.character_config.conf_uid
        assert a.character_config.conf_uid.endswith("@robot-1") and b.character_config.conf_uid.endswith("@kachaka-2")

        # robot A's conversation...
        a.agent_engine._add_message("私の名前は太郎です", "user")
        a.agent_engine._add_message("太郎さん、よろしく", "assistant")
        store_message(a.character_config.conf_uid, a.history_uid, "human", "私の名前は太郎です")
        # ...is nowhere in what robot B (or the PC) would send to the LLM
        ask = BatchInput(texts=[TextData(source=TextSource.INPUT, content="私の名前は？")])
        for other in (b, pc):
            prompt = json.dumps(other.agent_engine._to_messages(ask), ensure_ascii=False)
            assert "太郎" not in prompt, prompt
        assert "太郎" in json.dumps(a.agent_engine._to_messages(ask), ensure_ascii=False)
        # robot B cannot list or load A's history: its own folder only
        assert get_history_list(b.character_config.conf_uid) == []
        assert [h["uid"] for h in get_history_list(a.character_config.conf_uid)] == [a.history_uid]
        # groups and character switches are refused for robots (both would mix conversations)
        ws = FakeWS()
        assert await bridge.intercept(ws, "pc", {"type": "add-client-to-group", "invitee_uid": "a"})
        assert await bridge.intercept(ws, "a", {"type": "add-client-to-group", "invitee_uid": "pc"})
        assert await bridge.intercept(ws, "b", {"type": "switch-config", "file": "other.yaml"})
        assert not await bridge.intercept(ws, "pc", {"type": "switch-config", "file": "other.yaml"})
        # robot A's tablet reloads: same memory, same conversation; B unchanged
        history_a = a.history_uid
        bridge.detach("a")
        a2 = await connect("a2", R)
        assert a2.agent_engine is a.agent_engine and a2.history_uid == history_a
        assert b.agent_engine is not a2.agent_engine
    finally:
        os.chdir(old_cwd)
        restore()


async def settings(bridge, robot_id: str, **values) -> None:
    """robot-server's "settings" for a robot: what it uses now (null: the default)."""
    import json
    await bridge._on_message(json.dumps({"type": "settings", "robot": robot_id, "avatar": None, "tts_voice": None,
                                         "tts_language": None, "ai_language": None, "operator": False, **values}))


async def each_robot_shows_the_avatar_robot_server_says() -> None:
    """robot-server says which avatar model a robot shows ("settings": its tablet's pick, or its
    operator's while it is teleoperated): only that robot's avatar, emotion tags and wheel change;
    another robot, a PC browser and the robot's memory stay, and its reloaded page shows it again.
    Its page's menu lists only that model (the tablet's settings pick it). robot-server learns what
    can be picked ("options"), with what this VTuber kept per robot before robot-server stored it."""
    import json
    import os
    import tempfile

    from open_llm_vtuber.config_manager.utils import read_yaml, validate_config
    from open_llm_vtuber.live2d_model import Live2dModel
    from open_llm_vtuber.robot.bridge import RobotBridge
    from open_llm_vtuber.service_context import ServiceContext
    from open_llm_vtuber.websocket_handler import WebSocketHandler

    presets = Path(__file__).resolve().parents[2]
    conf = validate_config(read_yaml(str(presets / "vtuber-conf" / "conf.yaml")))
    conf.character_config.agent_config.agent_settings.basic_memory_agent.use_mcpp = False   # no MCP servers
    restore = stub_llm()
    old_cwd = os.getcwd()
    os.chdir(tempfile.mkdtemp())   # model_dict.json, chat_history/ and robot_state/ are relative to it
    try:
        assert "ROBOT_VOICES_FILE" not in os.environ   # robot_voices.yaml next to this conf.yaml: none
        models = json.loads((presets / "vtuber-conf" / "model_dict.json").read_text(encoding="utf-8"))
        models.append({"name": "shizuku", "url": "/live2d-models-local/shizuku/runtime/shizuku.model3.json",
                       "emotionMap": {"neutral": 0, "smile": 0}})
        Path("model_dict.json").write_text(json.dumps(models), encoding="utf-8")
        Path("conf.yaml").write_bytes((presets / "vtuber-conf" / "conf.yaml").read_bytes())   # a PC menu's first entry
        default = ServiceContext()
        default.config, default.system_config = conf, conf.system_config
        default.character_config = conf.character_config
        default.live2d_model = Live2dModel(conf.character_config.live2d_model_name)
        await default.init_agent(conf.character_config.agent_config, conf.character_config.persona_prompt)
        handler = WebSocketHandler(default)
        sent_to_server = []

        class Conn:   # the link to robot-server
            async def send(self, data):
                sent_to_server.append(json.loads(data))

        def new_bridge():
            bridge = RobotBridge(handler)
            bridge._conn = Conn()
            handler.robot_bridge = bridge
            return bridge

        async def connect(bridge, uid, robot_id=None):
            if robot_id:
                bridge.expect(uid, robot_id)
            ctx = await handler._init_service_context(FakeWS().send_text, uid)
            handler.client_contexts[uid] = ctx
            if robot_id:
                bridge.attach(uid, robot_id)
            return ctx

        default_model = conf.character_config.live2d_model_name   # conf.yaml's default avatar (arch_chan)
        bridge = new_bridge()
        a, b, pc = await connect(bridge, "a", R), await connect(bridge, "b", R2), await connect(bridge, "pc")
        assert a.live2d_model.live2d_model_name == default_model and a.character_config.conf_name == default_model
        # what robot-server gets when its link is up: the models (ours, then shizuku) and the default
        options = bridge.options()
        assert options["avatars"] == [m["name"] for m in models] and options["avatars"][-1] == "shizuku"
        assert options["defaults"]["avatar"] == default_model and options["saved"] == {}
        assert options["tts_voices"] == [] and options["languages"] == []   # no robot_voices.yaml here
        # a robot's menu lists only the model it shows; a PC browser keeps upstream's character presets
        ws = FakeWS()
        assert await bridge.intercept(ws, "a", {"type": "fetch-configs"})
        assert json.loads(ws.sent[-1]) == {"type": "config-files",
                                           "configs": [{"filename": f"model:{default_model}", "name": default_model}]}
        # a PC browser's menu: the characters as upstream, then the models
        ws = FakeWS()
        assert await bridge.intercept(ws, "pc", {"type": "fetch-configs"})
        pc_menu = json.loads(ws.sent[-1])["configs"]
        assert pc_menu[0]["filename"] == "conf.yaml"
        assert pc_menu[-len(models):] == [{"filename": f"model:{m['name']}", "name": f"Avatar: {m['name']}"} for m in models]

        # robot-server: robot A shows shizuku now; its open page reloads it
        a.agent_engine._add_message("私の名前は太郎です", "user")
        memory = list(a.agent_engine._memory)
        page_a = FakeWS()
        handler.client_connections["a"] = page_a
        await settings(bridge, R, avatar="shizuku")
        assert len(page_a.sent) == 1
        model_msg = json.loads(page_a.sent[0])
        assert model_msg["type"] == "set-model-and-conf" and model_msg["model_info"]["name"] == "shizuku"
        assert model_msg["conf_name"] == "shizuku" and model_msg["conf_uid"] == a.character_config.conf_uid
        assert a.live2d_model.live2d_model_name == "shizuku" and a.agent_engine._live2d_model is a.live2d_model
        assert "[smile]" in a.agent_engine._system and "[excited]" not in a.agent_engine._system
        assert a.agent_engine._memory == memory                                   # same memory
        assert sent_to_server[-1] == {"type": "emotions", "robot": R, "names": ["neutral", "smile"]}   # its wheel
        await settings(bridge, R, avatar="shizuku")   # the same again: nothing reloads
        assert len(page_a.sent) == 1
        # ...and nobody else changed: robot B, the PC browser, the default context
        for ctx in (b, pc, default):
            assert ctx.live2d_model.live2d_model_name == default_model
            assert ctx.agent_engine._live2d_model.live2d_model_name == default_model
            assert "[excited]" in ctx.agent_engine._system and "[smile]" not in ctx.agent_engine._system
        assert bridge.emotions(bridge.link(R2)) == bridge.emotions() != bridge.emotions(bridge.link(R))

        # its page's menu has shizuku only: another model picked there is refused, the same one comes back
        ws = FakeWS()
        assert await bridge.intercept(ws, "a", {"type": "fetch-configs"})
        assert json.loads(ws.sent[-1])["configs"] == [{"filename": "model:shizuku", "name": "shizuku"}]
        ws = FakeWS()
        assert await bridge.intercept(ws, "a", {"type": "switch-config", "file": f"model:{default_model}"})
        assert json.loads(ws.sent[0])["type"] == "error" and json.loads(ws.sent[1])["model_info"]["name"] == "shizuku"
        assert await bridge.intercept(ws, "a", {"type": "switch-config", "file": "other.yaml"})   # a character: refused too
        assert a.live2d_model.live2d_model_name == "shizuku"

        # the PC browser picks a model in its menu: only its page changes, nothing is saved
        ws = FakeWS()
        assert await bridge.intercept(ws, "pc", {"type": "switch-config", "file": "model:shizuku"})
        assert json.loads(ws.sent[0])["model_info"]["name"] == "shizuku" and json.loads(ws.sent[0])["conf_name"] == "Avatar: shizuku"
        assert pc.live2d_model.live2d_model_name == "shizuku" and default.live2d_model.live2d_model_name == default_model
        assert b.live2d_model.live2d_model_name == default_model and bridge.link(R2).model is None

        # a model that is not listed (or a licensed one in cloud mode), or none: the default avatar
        await settings(bridge, R, avatar="nope")
        assert a.live2d_model.live2d_model_name == default_model and "[excited]" in a.agent_engine._system
        await settings(bridge, R, avatar="mao_pro")
        assert a.live2d_model.live2d_model_name == "mao_pro"
        await settings(bridge, R)
        assert a.live2d_model.live2d_model_name == default_model and bridge.link(R).model is None
        await settings(bridge, R, avatar="shizuku")

        # A's tablet reloads: shizuku again, with the same memory
        bridge.detach("a")
        a2 = await connect(bridge, "a2", R)
        assert a2.live2d_model.live2d_model_name == "shizuku" and a2.character_config.conf_name == "shizuku"
        assert a2.agent_engine is a.agent_engine
        # changed while its page was closed: the reloaded page has it, emotion tags too
        bridge.detach("a2")
        await settings(bridge, R, avatar=default_model)
        a3 = await connect(bridge, "a3", R)
        assert a3.live2d_model.live2d_model_name == default_model and "[excited]" in a3.agent_engine._system
        assert a3.agent_engine is a.agent_engine and a3.agent_engine._memory[:1] == memory

        # VTuber restart: no avatar until robot-server says; the choices this VTuber kept before
        # robot-server stored them (its old files) go to robot-server in "options"
        Path("robot_state").mkdir()
        Path("robot_state/avatars.json").write_text(json.dumps({R: "shizuku", R2: "mao_pro"}), encoding="utf-8")
        Path("robot_state/languages.json").write_text(json.dumps({R: "english", "x": 3}), encoding="utf-8")
        Path("robot_state/tts_voices.json").write_text("not json", encoding="utf-8")   # unreadable: skipped
        restarted = new_bridge()
        assert restarted.link(R).model is None
        assert restarted.options()["saved"] == {R: {"avatar": "shizuku", "language": "english"}, R2: {"avatar": "mao_pro"}}
    finally:
        os.chdir(old_cwd)
        restore()


async def each_robot_speaks_with_the_voice_robot_server_says() -> None:
    """robot-server says which voice type of robot_voices.yaml a robot speaks with ("settings"): only
    that robot's TTS engine changes; its character, memory and avatar, other robots, a PC browser
    and the default context stay, and its reloaded page has it again. Our robot_voices.yaml gives
    feminine (the default), neutral and masculine edge-tts voices, none of them pitch-shifted; an
    unknown voice is the default one, and a voice that cannot be made keeps the robot's voice."""
    import json
    import os
    import tempfile

    from open_llm_vtuber.config_manager.utils import read_yaml, validate_config
    from open_llm_vtuber.live2d_model import Live2dModel
    from open_llm_vtuber.robot import tts_voices
    from open_llm_vtuber.robot.bridge import RobotBridge
    from open_llm_vtuber.service_context import ServiceContext
    from open_llm_vtuber.websocket_handler import WebSocketHandler

    presets = Path(__file__).resolve().parents[2]
    conf = validate_config(read_yaml(str(presets / "vtuber-conf" / "conf.yaml")))
    conf.character_config.agent_config.agent_settings.basic_memory_agent.use_mcpp = False
    assert "female" not in conf.character_config.persona_prompt.lower()   # one character for every voice
    restore = stub_llm()
    old_cwd = os.getcwd()
    old_env = {k: os.environ.pop(k, None) for k in ("ROBOT_VOICES_FILE", "ROBOT_TTS_VOICES_FILE", "ROBOT_LANGUAGES_FILE")}
    os.chdir(tempfile.mkdtemp())
    try:
        Path("model_dict.json").write_bytes((presets / "vtuber-conf" / "model_dict.json").read_bytes())
        Path("conf.yaml").write_bytes((presets / "vtuber-conf" / "conf.yaml").read_bytes())
        assert tts_voices.TtsVoices().names == []   # no robot_voices.yaml next to conf.yaml yet
        Path("robot_voices.yaml").write_bytes((presets / "vtuber-conf" / "robot_voices.yaml").read_bytes())
        default = ServiceContext()
        default.config, default.system_config = conf, conf.system_config
        default.character_config = conf.character_config
        default.live2d_model = Live2dModel(conf.character_config.live2d_model_name)
        default.init_tts(conf.character_config.tts_config)
        default.character_config.tts_config = conf.character_config.tts_config
        await default.init_agent(conf.character_config.agent_config, conf.character_config.persona_prompt)
        default_engine = default.tts_engine
        handler = WebSocketHandler(default)
        sent_to_server = []

        class Conn:
            async def send(self, data):
                sent_to_server.append(json.loads(data))

        def new_bridge():
            bridge = RobotBridge(handler)
            bridge._conn = Conn()
            handler.robot_bridge = bridge
            return bridge

        async def connect(bridge, uid, robot_id=None):
            if robot_id:
                bridge.expect(uid, robot_id)
            ctx = await handler._init_service_context(FakeWS().send_text, uid)
            handler.client_contexts[uid] = ctx
            if robot_id:
                bridge.attach(uid, robot_id)
            return ctx

        def voice(ctx):
            return (ctx.tts_engine.voice, getattr(ctx.tts_engine, "pitch", None))

        names = ["feminine", "neutral", "masculine"]
        bridge = new_bridge()
        assert bridge.tts_voices.names == names and bridge.tts_voices.default == "feminine"
        options = bridge.options()   # for robot-server: the operators' push-to-talk needs each language's Whisper code
        assert options["tts_voices"] == names and options["defaults"]["tts_voice"] == "feminine"
        assert options["languages"] == ["japanese", "english"] and options["defaults"]["language"] == "japanese"
        assert options["language_codes"] == {"japanese": "ja", "english": "en"}
        a, b, pc = await connect(bridge, "a", R), await connect(bridge, "b", R2), await connect(bridge, "pc")
        # a robot without settings speaks with the default voice, conf.yaml's one; a PC browser as upstream
        assert voice(a) == voice(b) == ("ja-JP-NanamiNeural", "+0Hz") and isinstance(a.tts_engine, tts_voices.EdgeVoice)
        assert pc.tts_engine is default_engine and default.tts_engine is default_engine

        # robot-server: robot A speaks with the masculine voice now; only A's engine changes
        a.agent_engine._add_message("私の名前は太郎です", "user")
        memory, system, model = list(a.agent_engine._memory), a.agent_engine._system, a.live2d_model
        await settings(bridge, R, tts_voice="masculine")
        assert voice(a) == ("ja-JP-KeitaNeural", "+0Hz")
        assert a.agent_engine._memory == memory and a.agent_engine._system == system and a.live2d_model is model
        assert voice(b) == ("ja-JP-NanamiNeural", "+0Hz") and pc.tts_engine is default_engine
        await settings(bridge, R, tts_voice="robotic")   # not listed: the default voice
        assert voice(a) == ("ja-JP-NanamiNeural", "+0Hz")
        await settings(bridge, R, tts_voice="neutral")
        assert voice(a) == ("it-IT-GiuseppeMultilingualNeural", "+0Hz")
        assert bridge.tts_voices.engine("feminine", "japanese", default.character_config.tts_config) is b.tts_engine   # shared

        # the voice, and a pitch and rate if a voice sets them, reach edge-tts (no network: a stand-in Communicate)
        calls = []

        class Communicate:
            def __init__(self, text, voice, *, pitch="+0Hz", rate="+0%"):
                calls.append((text, voice, pitch, rate))

            def save_sync(self, file_name):
                Path(file_name).write_bytes(b"mp3")

        pitched = tts_voices.EdgeVoice("ja-JP-KeitaNeural", pitch="+20Hz", rate="+10%")
        real, tts_voices.edge_tts.Communicate = tts_voices.edge_tts.Communicate, Communicate
        try:
            assert Path(a.tts_engine.generate_audio("こんにちは", "t1")).read_bytes() == b"mp3"
            pitched.generate_audio("はい", "t2")
        finally:
            tts_voices.edge_tts.Communicate = real
        assert calls == [("こんにちは", "it-IT-GiuseppeMultilingualNeural", "+0Hz", "+0%"),
                         ("はい", "ja-JP-KeitaNeural", "+20Hz", "+10%")]

        # A's tablet reloads: neutral again, same memory; changed while its page was closed: the new one
        bridge.detach("a")
        a2 = await connect(bridge, "a2", R)
        assert voice(a2) == ("it-IT-GiuseppeMultilingualNeural", "+0Hz") and a2.agent_engine is a.agent_engine
        bridge.detach("a2")
        await settings(bridge, R, tts_voice="masculine")
        a3 = await connect(bridge, "a3", R)
        assert voice(a3) == ("ja-JP-KeitaNeural", "+0Hz") and a3.agent_engine is a.agent_engine

        # a voice whose settings edge-tts refuses: the robot keeps its voice
        Path("robot_voices.yaml").write_text(
            "voices:\n  feminine: {edge_tts: {voice: ja-JP-NanamiNeural}}\n  loud: {edge_tts: {pitch: loud}}\n", encoding="utf-8")
        bridge = new_bridge()
        assert bridge.tts_voices.names == ["feminine", "loud"] and bridge.tts_voices.default == "feminine"
        c = await connect(bridge, "c", R)
        assert voice(c) == ("ja-JP-NanamiNeural", "+0Hz")
        await settings(bridge, R, tts_voice="loud")
        assert voice(c) == ("ja-JP-NanamiNeural", "+0Hz")
    finally:
        os.chdir(old_cwd)
        for k, v in old_env.items():
            if v is not None:
                os.environ[k] = v
        restore()


async def each_robot_answers_in_its_own_language() -> None:
    """The robot's own language (robot-server "settings" ai_language, its tablet's pick) is the one its
    AI answers in: only that robot's system prompt gets that language's rules (memory kept), and
    every request to the LLM ends with that language's reminder, which its memory does not keep. Its
    voice speaks the language of the settings in use (tts_language: its operator's while it is
    teleoperated, no translation), so an operator's words are read in their language while the AI
    still answers in the robot's. Both are used only while its tablet is the voice: with the robot's
    own speaker it speaks the default language (Japanese). Every other client gets the default rules
    and no reminder. A reloaded page has them, also after a change while it was closed."""
    import json
    import os
    import tempfile

    from open_llm_vtuber.config_manager.utils import read_yaml, validate_config
    from open_llm_vtuber.live2d_model import Live2dModel
    from open_llm_vtuber.robot.bridge import RobotBridge
    from open_llm_vtuber.service_context import ServiceContext
    from open_llm_vtuber.websocket_handler import WebSocketHandler

    presets = Path(__file__).resolve().parents[2]
    conf = validate_config(read_yaml(str(presets / "vtuber-conf" / "conf.yaml")))
    conf.character_config.agent_config.agent_settings.basic_memory_agent.use_mcpp = False
    assert "日本語" not in conf.character_config.persona_prompt   # the language rules live in robot_voices.yaml
    restore = stub_llm()
    old_cwd = os.getcwd()
    keys = ("ROBOT_VOICES_FILE", "ROBOT_TTS_VOICES_FILE", "ROBOT_LANGUAGES_FILE")
    old_env = {k: os.environ.pop(k, None) for k in keys}
    os.chdir(tempfile.mkdtemp())
    try:
        for name in ("model_dict.json", "conf.yaml", "robot_voices.yaml"):
            Path(name).write_bytes((presets / "vtuber-conf" / name).read_bytes())
        default = ServiceContext()
        default.config, default.system_config = conf, conf.system_config
        default.character_config = conf.character_config
        default.live2d_model = Live2dModel(conf.character_config.live2d_model_name)
        default.init_tts(conf.character_config.tts_config)
        await default.init_agent(conf.character_config.agent_config, conf.character_config.persona_prompt)
        handler = WebSocketHandler(default)
        sent_to_server = []

        class Conn:
            async def send(self, data):
                sent_to_server.append(json.loads(data))

        def new_bridge():
            bridge = RobotBridge(handler)
            bridge._conn = Conn()
            handler.robot_bridge = bridge
            return bridge

        async def connect(bridge, uid, robot_id=None):
            if robot_id:
                bridge.expect(uid, robot_id)
            ctx = await handler._init_service_context(FakeWS().send_text, uid)
            handler.client_contexts[uid] = ctx
            if robot_id:
                bridge.attach(uid, robot_id)
            return ctx

        JA, EN = "日本語だけで話す", "language is set to English"
        JA_TURN, EN_TURN = "日本語だけで答えること", "answer only in English"

        def speaks(ctx):
            system = ctx.agent_engine._system
            assert (JA in system) != (EN in system), "exactly one language's rules"
            return ("japanese" if JA in system else "english", ctx.tts_engine.voice)

        def asks(ctx, remember=False):
            """What the LLM gets after the conversation when someone says こんにちは."""
            from open_llm_vtuber.agent.input_types import BatchInput, TextData, TextSource
            said = BatchInput(texts=[TextData(source=TextSource.INPUT, content="こんにちは")],
                              metadata=None if remember else {"skip_memory": True})
            return json.dumps(ctx.agent_engine._to_messages(said)[-1], ensure_ascii=False)

        async def tell(bridge, **msg):
            await bridge._on_message(json.dumps({"robot": R, **msg}))

        bridge = new_bridge()
        assert bridge.tts_voices.language_names == ["japanese", "english"] and bridge.tts_voices.default_language == "japanese"
        assert JA in default.agent_engine._system and EN not in default.agent_engine._system
        a, b, pc = await connect(bridge, "a", R), await connect(bridge, "b", R2), await connect(bridge, "pc")
        assert speaks(a) == speaks(b) == ("japanese", "ja-JP-NanamiNeural")
        assert JA in pc.agent_engine._system
        assert JA_TURN in asks(a) and "Reminder" not in asks(pc)   # a PC browser's agent is not reminded

        # A's tablet is the voice (its default) and English is the robot's language: only A changes, memory kept
        await tell(bridge, type="voice", output="tablet")
        a.agent_engine._add_message("私の名前は太郎です", "user")
        memory = list(a.agent_engine._memory)
        await settings(bridge, R, ai_language="english", tts_language="english")
        assert speaks(a) == ("english", "en-US-AvaMultilingualNeural") and a.agent_engine._memory == memory
        assert EN_TURN in asks(a) and JA_TURN not in asks(a)
        assert speaks(b) == ("japanese", "ja-JP-NanamiNeural") and JA_TURN in asks(b)
        assert JA in pc.agent_engine._system and JA in default.agent_engine._system
        # the reminder goes to the LLM only: the memory keeps what was said
        assert EN_TURN in asks(a, remember=True) and a.agent_engine._memory[-1] == {"role": "user", "content": "こんにちは"}
        a.agent_engine._memory[:] = memory
        await settings(bridge, R, ai_language="english", tts_language="english", tts_voice="masculine")
        assert speaks(a) == ("english", "en-US-BrianMultilingualNeural")
        await settings(bridge, R, ai_language="klingon", tts_voice="masculine")   # not listed: the default
        assert speaks(a) == ("japanese", "ja-JP-KeitaNeural") and JA_TURN in asks(a)

        # teleoperated by an operator who speaks Japanese: their words are read in Japanese,
        # and the AI still answers in the robot's language
        await settings(bridge, R, ai_language="english", tts_language="japanese", tts_voice="masculine", operator=True)
        assert speaks(a) == ("english", "ja-JP-KeitaNeural") and EN_TURN in asks(a)
        await settings(bridge, R, ai_language="english", tts_voice="masculine")   # back to its own settings
        assert speaks(a) == ("english", "en-US-BrianMultilingualNeural")

        # the robot's own speaker becomes the voice: the default language; the tablet again: English
        await tell(bridge, type="voice", output="robot")
        assert speaks(a) == ("japanese", "ja-JP-KeitaNeural") and JA_TURN in asks(a)
        assert bridge.link(R).language == "english"   # kept for when the tablet is the voice
        await tell(bridge, type="voice", output="tablet")
        assert speaks(a) == ("english", "en-US-BrianMultilingualNeural") and EN_TURN in asks(a)
        assert a.agent_engine._memory == memory

        # changed while the page was closed: the reloaded page has it, with the same agent
        bridge.detach("a")
        await settings(bridge, R, ai_language="japanese", tts_voice="masculine")
        a2 = await connect(bridge, "a2", R)
        assert a2.agent_engine is a.agent_engine and speaks(a2) == ("japanese", "ja-JP-KeitaNeural")
        assert JA_TURN in asks(a2)
        await settings(bridge, R, ai_language="english", tts_voice="masculine")
        assert speaks(a2) == ("english", "en-US-BrianMultilingualNeural") and EN_TURN in asks(a2)

        # a robot whose tablet has not said where it is heard: its own speaker, the default language
        restarted = new_bridge()
        assert restarted.language_of(restarted.link(R2)) == "japanese"
    finally:
        os.chdir(old_cwd)
        for k, v in old_env.items():
            if v is not None:
                os.environ[k] = v
        restore()


async def licensed_models_only_in_local_mode() -> None:
    """Models in live2d-models-local/ (a license keeps them in the lab) are listed and served only
    with DEPLOY_MODE=local: in cloud mode (or unset) the page cannot load them (404), robots cannot
    pick them, and a licensed default or saved choice falls back to the first open model."""
    import json
    import os
    import tempfile

    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient
    from open_llm_vtuber.live2d_model import Live2dModel
    from open_llm_vtuber.robot import local_models
    from open_llm_vtuber.robot.avatar import model_names, preset_list
    from open_llm_vtuber.robot.bridge import RobotBridge
    from open_llm_vtuber.server import CORSStaticFiles, FrontendStaticFiles
    from open_llm_vtuber.service_context import ServiceContext

    presets = Path(__file__).resolve().parents[2]
    ours = json.loads((presets / "vtuber-conf" / "model_dict.json").read_text(encoding="utf-8"))
    licensed = {"mao_pro", "haru", "office_m", "natori"}   # Live2D samples, a BOOTH model: only open ones may reach a public server
    assert {m["name"] for m in ours if local_models.is_local_only(m)} == licensed, "check vtuber-conf/model_dict.json"
    for m in ours:   # each model's files are where its url says (the open folder or the local-only one)
        assert (presets / "vtuber-conf" / m["url"].lstrip("/")).is_file(), m["url"]
    assert not list((ROOT / "live2d-models").glob("*/**/*.moc3")), "no model in this public repo"
    assert local_models.is_local_only({"url": "http://host:12393/live2d-models-local/x/x.model3.json"})
    assert not local_models.is_local_only({"url": "/live2d-models/x-local/x.model3.json"})

    old_cwd, old_mode = os.getcwd(), os.environ.get("DEPLOY_MODE")
    os.chdir(tempfile.mkdtemp())
    try:
        Path("model_dict.json").write_text(json.dumps(ours), encoding="utf-8")
        for folder, model in (("live2d-models", "ArchChan"), ("live2d-models-local", "mao_pro")):
            Path(folder, model).mkdir(parents=True)
            Path(folder, model, "x.model3.json").write_text("{}", encoding="utf-8")

        def page():
            app = Starlette(routes=[Mount("/live2d-models", CORSStaticFiles(directory="live2d-models"))])
            local_models.mount(app, CORSStaticFiles)   # what server.py does, in its order
            app.routes.append(Mount("/", FrontendStaticFiles(directory=str(ROOT / "frontend"), html=True)))
            with TestClient(app) as http:
                return (http.get("/live2d-models-local/mao_pro/x.model3.json").status_code,
                        http.get("/live2d-models/ArchChan/x.model3.json").status_code,
                        http.get("/live2d-models/%2e%2e/live2d-models-local/mao_pro/x.model3.json").status_code)   # no way around

        open_names = [m["name"] for m in ours if m["name"] not in licensed]
        for mode in ("cloud", None, "Local "):   # anything but exactly "local" hides them
            if mode is None:
                os.environ.pop("DEPLOY_MODE", None)
            else:
                os.environ["DEPLOY_MODE"] = mode
            assert not local_models.allowed(), mode
            assert model_names() == open_names
            assert preset_list(model_names())[0]["name"] == "arch_chan"
            try:
                Live2dModel("mao_pro")
                raise AssertionError("a licensed model loaded in cloud mode")
            except KeyError:
                pass
            ctx = ServiceContext()
            ctx.character_config = SimpleNamespace(live2d_model_name="")
            ctx.init_live2d("mao_pro")   # a licensed default in conf.yaml (ours was mao_pro until 2026-12-07)
            assert ctx.live2d_model.live2d_model_name == "arch_chan" == ctx.character_config.live2d_model_name
            assert local_models.usable_name("pink_sakura") == "pink_sakura" and local_models.usable_name("nope") == "nope"
            assert page() == (404, 200, 404), page()
            bridge = RobotBridge(SimpleNamespace())
            assert bridge.options()["avatars"] == open_names   # robots and operators cannot pick them
            assert bridge._model("haru") is None   # chosen on a local server, then deployed: the default avatar (arch_chan)

        os.environ["DEPLOY_MODE"] = "local"
        assert local_models.allowed() and model_names() == [m["name"] for m in ours]
        assert Live2dModel("mao_pro").model_info["url"].startswith("/live2d-models-local/")
        assert local_models.usable_name("mao_pro") == "mao_pro"
        assert page() == (200, 200, 404), page()
        assert RobotBridge(SimpleNamespace())._model("haru").live2d_model_name == "haru"
    finally:
        os.chdir(old_cwd)
        if old_mode is None:
            os.environ.pop("DEPLOY_MODE", None)
        else:
            os.environ["DEPLOY_MODE"] = old_mode


async def our_conf_has_asr_off_and_loads_no_engine() -> None:
    """../vtuber-conf/conf.yaml (asr_model: null) validates, and no speech model is loaded."""
    from open_llm_vtuber.config_manager.utils import read_yaml, validate_config
    from open_llm_vtuber.service_context import ServiceContext

    conf = validate_config(read_yaml(str(Path(__file__).resolve().parents[2] / "vtuber-conf" / "conf.yaml")))
    asr = conf.character_config.asr_config
    assert asr.asr_model is None, asr.asr_model
    ctx = ServiceContext()
    ctx.init_asr(asr)
    assert ctx.asr_engine is None


async def mic_audio_without_asr_gets_an_error_not_a_turn() -> None:
    """A PC browser that still sends its mic while ASR is off: told so, no turn, buffer cleared."""
    import json
    import numpy as np
    from open_llm_vtuber.conversations.conversation_handler import handle_conversation_trigger

    ws, buffers, tasks = FakeWS(), {"pc": np.ones(1600, dtype=np.float32)}, {}
    await handle_conversation_trigger("mic-audio-end", {}, "pc", SimpleNamespace(asr_engine=None), ws,
                                      {}, {}, None, buffers, tasks, None)
    assert tasks == {} and len(buffers["pc"]) == 0
    assert [json.loads(m)["type"] for m in ws.sent] == ["error"], ws.sent


ROOT = Path(__file__).resolve().parents[1]
ROBOT_TOOLS = {"robot_status", "move_to_location", "visit_locations", "bring_shelf", "return_shelf", "go_charge",
               "stop_robot", "call_operator"}


async def only_time_and_the_robot_tool_are_enabled() -> None:
    """The AI has two MCP servers: time and kachaka (no web search)."""
    import json
    from open_llm_vtuber.config_manager.utils import read_yaml, validate_config

    conf = validate_config(read_yaml(str(ROOT.parent / "vtuber-conf" / "conf.yaml")))
    agent = conf.character_config.agent_config.agent_settings.basic_memory_agent
    assert agent.use_mcpp and agent.mcp_enabled_servers == ["time", "kachaka"], agent.mcp_enabled_servers
    assert set(json.loads((ROOT / "mcp_servers.json").read_text())["mcp_servers"]) == {"time", "kachaka"}


async def robot_tool_is_bound_to_its_robot_only() -> None:
    """Each client context has its own server registry: only a robot client's kachaka process gets
    the robot id (and the token); a PC browser's does not."""
    from open_llm_vtuber.mcpp.server_registry import ServerRegistry
    from open_llm_vtuber.robot.bridge import http_origin

    b = make_bridge()
    b.url = "ws://robot-server:8000/vtuber"
    robot_ctx = SimpleNamespace(mcp_server_registery=ServerRegistry(ROOT / "mcp_servers.json"))
    pc_ctx = SimpleNamespace(mcp_server_registery=ServerRegistry(ROOT / "mcp_servers.json"))
    b._bind_robot_tool(robot_ctx, R2)
    assert robot_ctx.mcp_server_registery.get_server("kachaka").env == {
        "KACHAKA_ROBOT_ID": R2, "ROBOT_SERVER_URL": "http://robot-server:8000", "VTUBER_TOKEN": VT_SECRET}
    assert pc_ctx.mcp_server_registery.get_server("kachaka").env is None
    assert robot_ctx.mcp_server_registery.get_server("time").env is None
    b._bind_robot_tool(SimpleNamespace(mcp_server_registery=None), R)   # MCP off: nothing to bind
    assert http_origin("wss://robot.example.com/vtuber") == "https://robot.example.com"


async def robot_tool_acts_on_its_robot_through_robot_server() -> None:
    """The real kachaka MCP server (stdio, as the VTuber starts it): its eight tools, and a call becomes
    POST /vtuber/action (or /vtuber/call-operator) for the bound robot only, with the VTuber token."""
    import json
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    calls = []

    class FakeRobotServer(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Authorization"], body))
            if self.path == "/vtuber/call-operator":
                ok, text = True, "Staff have been called"
            elif body["action"] == "route":
                ok, text = True, "Route started"
            else:
                ok = body["args"].get("location") == "キッチン"
                text = "キッチンへ移動中" if ok else "No such location"
            out = json.dumps({"ok": ok, "text": text}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *_):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeRobotServer)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    script = str(ROOT / "src" / "open_llm_vtuber" / "robot" / "kachaka_mcp.py")

    async def session(env):
        params = StdioServerParameters(command=sys.executable, args=[script], env=env)
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            texts = []
            for tool, args in (("move_to_location", {"location": "キッチン"}),
                               ("move_to_location", {"location": "月"}),
                               ("visit_locations", {"locations": ["玄関", "キッチン"], "wait_seconds": 5}),
                               ("call_operator", {"reason": "  返金の相談をしたいお客様  "})):
                texts.append((await s.call_tool(tool, args)).content[0].text)
            return names, texts

    try:
        bound = {"KACHAKA_ROBOT_ID": R2, "ROBOT_SERVER_URL": f"http://127.0.0.1:{httpd.server_port}",
                 "VTUBER_TOKEN": VT_SECRET, "PATH": os.environ.get("PATH", "")}
        names, texts = await session(bound)
        assert names == ROBOT_TOOLS, names
        assert texts == ["OK: キッチンへ移動中", "Not done: No such location", "OK: Route started",
                         "OK: Staff have been called"], texts
        auth = f"Bearer {VT_SECRET}"
        assert calls[0] == ("/vtuber/action", auth,
                            {"robot": R2, "action": "move_to", "args": {"location": "キッチン"}}), calls[0]
        assert calls[2] == ("/vtuber/action", auth, {"robot": R2, "action": "route",
                            "args": {"locations": ["玄関", "キッチン"], "wait_s": 5}}), calls[2]
        assert calls[3] == ("/vtuber/call-operator", auth, {"robot": R2, "reason": "返金の相談をしたいお客様"}), calls[3]
        # started without a robot (a PC browser's context, or the tool listing): never calls robot-server
        calls.clear()
        _, texts = await session(None)
        assert all(t.startswith("Not available") for t in texts) and calls == [], (texts, calls)
    finally:
        httpd.shutdown()


async def page_starts_with_only_the_avatar() -> None:
    """The frontend mount serves the submodule's bundle with the chat-history sidebar and the
    text-input footer collapsed at start and the face centering appended, under a new URL; every
    other file as upstream."""
    import re
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient
    from open_llm_vtuber.robot.frontend import FACE_CENTER, INOCHI2D, ROBOT_WEB_DIR, collapse_panels
    from open_llm_vtuber.server import CORSStaticFiles, FrontendStaticFiles

    upstream = next((ROOT / "frontend" / "assets").glob("main-*.js")).read_text(encoding="utf-8")
    assert collapse_panels(upstream) is not None, "frontend changed: update robot/frontend.py"
    # what face_center.js uses of the bundle's Live2D code
    for api in ("window.getLive2DManager=", "window.getLAppAdapter=", "getModel(o){return o<this._models.getSize()",
                "setModelPosition(o,s){", "isInitialized(){", "getModelMatrix(){", "getCanvasWidth(){",
                'canvas=document.getElementById("canvas")', "getHitAreasCount(){", "getHitAreaId(s){",
                "getHitAreaName(s){", "getString(){return this._id}", "getDrawableIndex(o){",
                "getDrawableVertices(o){", "getDrawableVertexCount(o){", "getArray(){return this._tr}"):
        assert api in upstream, f"frontend changed ({api}): check robot/face_center.js"
    # what inochi2d.js uses: the hidden model's lip-sync level and the adapter's expressions
    for api in ("_wavFileHandler", "_lastRms", "getExpressionName(o){", 'useLocalStorage("modelInfo"',
                "a.setExpression(s);else if(typeof s==\"number\"){const $=a.getExpressionName(s)"):
        assert api in upstream, f"frontend changed ({api}): check robot/inochi2d.js"
    # the built Inochi2D runtime (robot-inochi2d/build.sh) is there and has what inochi2d.js calls
    runtime = (Path(ROBOT_WEB_DIR) / "inochi2d" / "inochi2d.js").read_text(encoding="utf-8")
    for api in ("export class Avatar", "draw(dt, names, values)", "set_camera(x, y, scale)", "resize(width, height)", "free()"):
        assert api in runtime, f"rebuild robot-inochi2d ({api})"
    app = Starlette(routes=[Mount("/robot-web", CORSStaticFiles(directory=ROBOT_WEB_DIR)),
                            Mount("/", FrontendStaticFiles(directory=str(ROOT / "frontend"), html=True))])
    with TestClient(app) as http:
        page = http.get("/?robot_ticket=x")
        assert page.status_code == 200 and page.headers["cache-control"] == "no-cache", page.headers
        src = re.search(r'src="\./(assets/main-[^"]+\.js\?robot=[0-9a-f]{12})"', page.text)
        assert src, page.text
        js = http.get("/" + src.group(1))
        assert js.headers["content-type"].startswith("application/javascript"), js.headers
        start = re.search(r"function AppContent\(\)\{const\[\w+,\w+\]=reactExports\.useState\((!\d)\),"
                          r"\[\w+,\w+\]=reactExports\.useState\((!\d)\)", js.text)
        assert start and start.groups() == ("!1", "!0"), start   # sidebar closed, footer collapsed
        assert js.text == collapse_panels(upstream) + "\n" + FACE_CENTER + "\n" + INOCHI2D, "bundle + our scripts"
        wasm = http.get("/robot-web/inochi2d/inochi2d_bg.wasm")
        assert wasm.status_code == 200 and wasm.headers["content-type"] == "application/wasm", wasm.headers
        assert js.headers["access-control-allow-origin"] == "*"
        again = http.get("/" + src.group(1), headers={"if-none-match": js.headers["etag"]})
        assert again.status_code == 304, again.status_code
        assert http.get("/favicon.ico").headers.get("cache-control") is None   # upstream's file response


async def tool_calls_stay_in_memory() -> None:
    """A tool round (the call and its result) stays in the agent's memory, not only the text around
    it. Upstream kept only the text, so the next turns saw "moving... arrived" with no call behind
    it, and the model narrated moving the robot instead of calling the tool (the robot never moved)."""
    import json
    from open_llm_vtuber.agent.agents.basic_memory_agent import BasicMemoryAgent
    from open_llm_vtuber.agent.input_types import BatchInput, TextData, TextSource
    from open_llm_vtuber.mcpp.types import ToolCallFunctionObject, ToolCallObject

    call = ToolCallObject(id="call_1", type="function", index=0,
                          function=ToolCallFunctionObject(name="move_to_location", arguments='{"location":"ダイニング"}'))

    class ScriptedLlm:   # first pass: text + tool call; second pass (with the result): text only
        def __init__(self):
            self.passes = 0
        async def chat_completion(self, messages, system, tools=None):
            self.passes += 1
            if self.passes == 1:
                yield "ダイニングに向かいます。"
                yield [call]
            else:
                yield "移動を始めました。"

    class FakeExecutor:
        def __init__(self, results):
            self.results = results
        async def execute_tools(self, tool_calls, caller_mode):
            yield {"type": "tool_call_status", "status": "running"}
            yield {"type": "final_tool_results", "results": self.results}

    result = {"role": "tool", "tool_call_id": "call_1", "content": "OK: ダイニングへ移動中"}
    agent = BasicMemoryAgent(ScriptedLlm(), "sys", SimpleNamespace(emo_str="", emo_map={}),
                             tool_executor=FakeExecutor([result]))
    agent._add_message("ダイニングに行って", "user")
    [_ async for _ in agent._openai_tool_interaction_loop(list(agent._memory), tools=[{"type": "function"}])]
    assert [m["role"] for m in agent._memory] == ["user", "assistant", "tool", "assistant"], agent._memory
    assert agent._memory[1]["content"] == "ダイニングに向かいます。"
    assert agent._memory[1]["tool_calls"][0]["function"]["name"] == "move_to_location"
    assert agent._memory[2] == result and agent._memory[3]["content"] == "移動を始めました。"
    # the next turn's prompt shows that moving the robot took a tool call
    nxt = agent._to_messages(BatchInput(texts=[TextData(source=TextSource.INPUT, content="充電して")]))
    assert '"move_to_location"' in json.dumps(nxt, ensure_ascii=False)
    agent.handle_interrupt("移動を")   # upstream's interrupt handling still works after a tool round
    assert agent._memory[-1]["content"] == "[Interrupted by user]"

    # no result came back: a call without its result would break the API, so only the text stays
    agent = BasicMemoryAgent(ScriptedLlm(), "sys", SimpleNamespace(emo_str="", emo_map={}),
                             tool_executor=FakeExecutor([]))
    agent._add_message("ダイニングに行って", "user")
    [_ async for _ in agent._openai_tool_interaction_loop(list(agent._memory), tools=[{"type": "function"}])]
    assert [m["role"] for m in agent._memory] == ["user", "assistant", "assistant"], agent._memory
    assert all("tool_calls" not in m for m in agent._memory)


async def tool_rounds_are_capped_then_the_llm_speaks() -> None:
    """A model that answers every tool result with another call (nemotron-3.5-lightning sometimes
    calls call_operator again) would loop forever upstream and never speak. After MAX_TOOL_ROUNDS
    rounds the next request goes without tools, and its words end the turn."""
    from open_llm_vtuber.agent.agents.basic_memory_agent import BasicMemoryAgent
    from open_llm_vtuber.mcpp.types import ToolCallFunctionObject, ToolCallObject
    from open_llm_vtuber.robot.tool_memory import MAX_TOOL_ROUNDS

    class CallsForever:   # a tool call whenever tools are offered, words only without them
        def __init__(self):
            self.offered = []
        async def chat_completion(self, messages, system, tools=None):
            self.offered.append(tools)
            if tools:
                n = len(self.offered)
                yield [ToolCallObject(id=f"call_{n}", type="function", index=0, function=ToolCallFunctionObject(
                    name="call_operator", arguments='{"reason":"助けが必要"}'))]
            else:
                yield "スタッフを呼びました。少々お待ちください。"

    class Executor:
        async def execute_tools(self, tool_calls, caller_mode):
            yield {"type": "final_tool_results", "results": [
                {"role": "tool", "tool_call_id": tool_calls[0].id, "content": "OK: Staff have been called."}]}

    llm = CallsForever()
    agent = BasicMemoryAgent(llm, "sys", SimpleNamespace(emo_str="", emo_map={}), tool_executor=Executor())
    agent._add_message("スタッフを呼んで", "user")
    out = [o async for o in agent._openai_tool_interaction_loop(list(agent._memory), tools=[{"type": "function"}])]
    assert len(llm.offered) == MAX_TOOL_ROUNDS + 1 and llm.offered[-1] is None, llm.offered
    assert all(llm.offered[:-1]), "tools are offered until the cap"
    assert out == ["スタッフを呼びました。少々お待ちください。"], out
    assert agent._memory[-1]["role"] == "assistant" and agent._memory[-1]["content"] == out[0]
    assert sum(m["role"] == "tool" for m in agent._memory) == MAX_TOOL_ROUNDS


async def main() -> None:
    import os
    os.environ["DEPLOY_MODE"] = "local"   # like the lab: the tests pick licensed avatars (mao_pro, haru)
    for k in ("ROBOT_AVATARS_FILE", "ROBOT_VOICES_FILE", "ROBOT_TTS_VOICES_FILE", "ROBOT_LANGUAGES_FILE"):
        os.environ.pop(k, None)
    for test in (only_time_and_the_robot_tool_are_enabled, robot_tool_is_bound_to_its_robot_only,
                 robot_tool_acts_on_its_robot_through_robot_server,
                 text_during_playback_wait_is_not_stuck, burst_is_one_turn, client_gone_does_not_spin,
                 teleop_blocks_ai_triggers_on_robot_only, teleop_keeps_operator_voice_but_mutes_ai_sentences,
                 sentences_are_labelled_by_source, robot_webview_is_not_told_to_start_its_mic,
                 tts_failure_still_gets_a_mouth_track, robot_without_a_voice_is_heard_through_its_tablet,
                 operator_emotion_is_stored_and_wheel_capped, operator_emotion_shown_and_kept_after_each_turn,
                 teleop_cancels_running_ai_answer_not_operator_speech, heard_speech_becomes_the_robots_next_turn,
                 kachaka_speaking_drops_what_was_not_answered,
                 our_conf_has_asr_off_and_loads_no_engine, mic_audio_without_asr_gets_an_error_not_a_turn,
                 tickets_from_robot_server_identify_the_robot, two_robots_never_share_state,
                 each_robot_has_its_own_memory_and_history, each_robot_shows_the_avatar_robot_server_says,
                 each_robot_speaks_with_the_voice_robot_server_says, each_robot_answers_in_its_own_language,
                 licensed_models_only_in_local_mode, page_starts_with_only_the_avatar,
                 tool_calls_stay_in_memory, tool_rounds_are_capped_then_the_llm_speaks):
        await test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    asyncio.run(main())
