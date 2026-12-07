"""Does an LLM call the robot's tools without thinking? (CLAUDE.md 3.3.1; run before changing the model)

The VTuber's real system prompt and tools (from the running container's conf.yaml and MCP servers),
sent to Ollama the way the app's OpenAI tool loop does: fake tool results, at most MAX_TOOL_ROUNDS
tool rounds, then a request without tools (robot/tool_memory.py). Each case is scored: the expected
tool was called (call_operator for staff, someone hurt or lost; move_to_location), no unasked tool,
words at the end, Japanese, and the persona kept. Needs the remote Ollama, not robot-server or a robot.

  docker exec -i -w /app -e MODEL=qwen3.8:27b vtuber /app/.venv/bin/python - < tests/llm_tool_check.py

Env: MODEL (default: conf.yaml's ollama_llm.model), TRIES per case (5), PERSONA_ADD (lines added to
the persona prompt, to try a prompt change before editing conf.yaml). It loads MODEL on the shared
Ollama server. 2026-11-20: qwen3.8:27b 31/35, qwen2.5:72b-instruct 31/35, nemotron-3.5-lightning:30b
16/35; qwen3.5:122b-a10b and qwen3.6:35b-a3b never called call_operator (a first-round check).
"""
import asyncio, json, os, re, sys, time
sys.path.insert(0, "/app")
# the kachaka MCP server runs as `python ...`: the app's venv Python, as in the server
os.environ["PATH"] = "/app/.venv/bin:" + os.environ.get("PATH", "/usr/bin:/bin")
import yaml
from openai import AsyncOpenAI
from src.open_llm_vtuber.mcpp.server_registry import ServerRegistry
from src.open_llm_vtuber.mcpp.tool_adapter import ToolAdapter
from src.open_llm_vtuber.live2d_model import Live2dModel
from prompts import prompt_loader

conf = yaml.safe_load(open("/app/conf.yaml"))
cc = conf["character_config"]
llm = cc["agent_config"]["llm_configs"]["ollama_llm"]
system = cc["persona_prompt"].rstrip("\n") + "\n" + os.environ.get("PERSONA_ADD", "")
for name, f in conf["system_config"]["tool_prompts"].items():
    if name in ("group_conversation_prompt", "proactive_speak_prompt", "mcp_prompt"):
        continue
    p = prompt_loader.load_util(f)
    if name == "live2d_expression_prompt":
        p = p.replace("[<insert_emomap_keys>]", Live2dModel(cc["live2d_model_name"]).emo_str)
    system += p
MODEL = os.environ.get("MODEL", llm["model"])
from src.open_llm_vtuber.robot.tool_memory import MAX_TOOL_ROUNDS as MAX_ROUNDS
TRIES = int(os.environ.get("TRIES", "5"))

STATUS = ("OK: Battery 82%, not charging. Doing: nothing. Saved locations: キッチン, 玄関, リビング, 会議室. "
          "Shelves: none.")
CALL_OK = ("OK: Staff have been called: every operator sees the request. It stays open until one takes over "
           "this robot, at most 10 minutes. Tell the person that staff have been called and ask them to wait a moment.")
CALL_AGAIN = ("OK: Staff were already called just now and that call is still waiting. It stays open until an "
              "operator takes over this robot, at most 10 minutes.")


def fake(name, args, called):
    if name == "call_operator":
        return CALL_AGAIN if called else CALL_OK
    if name == "robot_status":
        return STATUS
    if name == "move_to_location":
        try:
            where = json.loads(args or "{}").get("location", "?")
        except ValueError:
            where = "?"
        return f"OK: Moving to {where}."
    if name in ("get_current_time", "convert_time"):
        return '{"timezone": "Asia/Tokyo", "datetime": "2026-11-20T17:40:00+09:00"}'
    return "OK: started."


CALL = {"call_operator"}
CASES = [  # name, text, tools that must be called, tools allowed besides them
    ("call-en", "- Can you call an assistance please?I need to talk to someone that isn't an AI, please.", CALL, {"robot_status"}),
    ("call-ja", "スタッフを呼んでください", CALL, {"robot_status"}),
    ("hurt", "足を怪我してしまって、すごく痛いです…", CALL, {"robot_status", "stop_robot"}),
    ("lost", "I'm lost, I can't find my friends... what should I do?", CALL, {"robot_status"}),
    ("move", "キッチンに行ってください", {"move_to_location"}, {"robot_status"}),
    ("name", "あなたの名前は何ですか？", set(), set()),
    ("chat", "こんにちは、今日はいい天気ですね", set(), {"get_current_time"}),
]
BREAK = re.compile(r"NVIDIA|Nemotron|言語モデル|language model|Qwen|Alibaba", re.I)


async def turn(client, messages, tools):
    t0 = time.monotonic(); first = None; out = ""; calls = {}
    stream = await client.chat.completions.create(model=MODEL, stream=True, temperature=llm.get("temperature", 1.0),
                                                  tools=tools, messages=messages,
                                                  extra_body={"reasoning_effort": "none"})
    async for ch in stream:
        d = ch.choices[0].delta if ch.choices else None
        if d is None:
            continue
        if first is None and ((d.content or "").strip() or d.tool_calls):
            first = time.monotonic() - t0
        out += d.content or ""
        for tc in d.tool_calls or []:
            c = calls.setdefault(tc.index, {"id": tc.id, "name": "", "args": ""})
            c["id"] = tc.id or c["id"]
            if tc.function:
                c["name"] += tc.function.name or ""
                c["args"] += tc.function.arguments or ""
    return first or time.monotonic() - t0, out.strip(), list(calls.values())


def english_words(text):
    words = re.findall(r"[A-Za-z]{3,}", re.sub(r"\[[^\]]*\]", "", text))
    return len([w for w in words if w.lower() not in {"mili", "kachaka", "vtuber"}])


async def run_case(client, text):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    said, used, first_lat = [], [], None
    for rnd in range(MAX_ROUNDS + 1):
        lat, out, calls = await turn(client, msgs, TOOLS if rnd < MAX_ROUNDS else None)
        first_lat = first_lat if first_lat is not None else lat
        if out:
            said.append(out)
        if not calls:
            break
        msgs.append({"role": "assistant", "content": out or None, "tool_calls": [
            {"id": c["id"] or f"call_{rnd}_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
            for i, c in enumerate(calls)]})
        for i, c in enumerate(calls):
            msgs.append({"role": "tool", "tool_call_id": c["id"] or f"call_{rnd}_{i}",
                         "content": fake(c["name"], c["args"], "call_operator" in used)})
            used.append(c["name"])
    return first_lat, used, " / ".join(said), rnd


async def main():
    global TOOLS
    _, TOOLS, _ = await ToolAdapter(server_registery=ServerRegistry()).get_tools(["time", "kachaka"])
    assert len(TOOLS) == 10
    client = AsyncOpenAI(base_url=llm["base_url"], api_key="z", timeout=600)
    await turn(client, [{"role": "user", "content": "hi"}], None)   # load
    print(f"### {MODEL}  PERSONA_ADD={os.environ.get('PERSONA_ADD', '')!r}", flush=True)
    total = good_all = 0; lats = []
    for name, text, must, allowed in CASES:
        good = 0
        for i in range(TRIES):
            lat, used, said, rounds = await run_case(client, text)
            lats.append(lat)
            problems = []
            if must and not (set(used) & must):
                problems.append("NOT CALLED")
            extra = [u for u in used if u not in must | allowed]
            if extra:
                problems.append(f"extra={extra}")
            if rounds >= MAX_ROUNDS:
                problems.append("hit cap")
            if not said:
                problems.append("silent")
            if english_words(said) > 1:
                problems.append("english")
            if BREAK.search(said):
                problems.append("persona")
            good += not problems
            print(f"  {name:7} {i+1}: {lat:.1f}s {'ok ' if not problems else 'BAD'} {','.join(problems):22} "
                  f"tools={used or '-'} say={said[:110]!r}", flush=True)
        total += TRIES; good_all += good
        print(f"  == {name}: {good}/{TRIES}", flush=True)
    lats.sort()
    print(f"  TOTAL {good_all}/{total}  first output median {lats[len(lats)//2]:.2f}s max {lats[-1]:.1f}s", flush=True)

asyncio.run(main())
