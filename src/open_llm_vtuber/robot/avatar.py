"""Each robot's own avatar model (CLAUDE.md 3.7, 3.8): one robot shows its Live2D model without
touching any other robot's.

robot-server stores each robot's avatar (picked in its tablet app's settings, tab "Avatar"), and
each operator's (the web app's Settings page), and tells the bridge which one a robot shows now:
its own, or its operator's while it is teleoperated ({"type":"settings","robot","avatar",...},
bridge.apply_settings). A change touches only that robot: the avatar on its tablet, the emotion
tags its agent is told to use and takes out of its replies, and its operator's emotion wheel. The
character, the robot's memory and its conversation stay; other robots and other clients are not
touched. The names a robot or an operator can pick come from model_names(), sent to robot-server
in the "options" message. A robot that has none, or whose model left model_dict.json, shows
conf.yaml's live2d_model_name.

The tablet's WebView shows upstream's settings menu "Character Preset" (General tab). For a robot
client it lists only the model the robot shows (`fetch-configs` -> `config-files`, an entry
"model:<name>"): the tablet's settings pick it, so another one picked there is refused.

A PC browser's menu lists the characters as upstream, then the models ("Avatar: <name>"). Picking
a model there changes only that page's avatar, saved nowhere; its agent (the shared one) keeps the
default model's emotion tags, so a model should use the same emotionMap names (ours all do).

Until 2026-12-07 this VTuber kept each robot's avatar, voice type and language itself, in small
JSON files (robot_state/, the vtuber-state volume). saved_choices() reads them, and the bridge
sends them to robot-server once per link, which takes them over for robots with no settings yet.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from . import local_models

if TYPE_CHECKING:
    from ..service_context import ServiceContext

PRESET_PREFIX = "model:"   # marks a menu entry as an avatar model, not a character file
# Where the old per-robot choices are (see the module docstring): field -> (env variable, default file)
SAVED_FILES = {"avatar": ("ROBOT_AVATARS_FILE", "robot_state/avatars.json"),
               "tts_voice": ("ROBOT_TTS_VOICES_FILE", "robot_state/tts_voices.json"),
               "language": ("ROBOT_LANGUAGES_FILE", "robot_state/languages.json")}


def model_names(model_dict_path: str = "model_dict.json") -> list[str]:
    """The avatar models a robot can pick: every model_dict.json entry with a name and a url, the
    licensed ones only with DEPLOY_MODE=local (local_models.py)."""
    try:
        with open(model_dict_path, encoding="utf-8") as f:
            entries = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning(f"🎨 No avatar models listed ({model_dict_path}: {e})")
        return []
    if not isinstance(entries, list):
        return []
    entries = local_models.visible(entries)
    return [e["name"] for e in entries
            if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"] and e.get("url")]


def preset_list(names: list[str], label: str = "") -> list[dict]:
    """"Character Preset" menu entries (`config-files`) for avatar models: a robot client's whole
    menu (no label), or added after the characters in a PC browser's (label PC_LABEL)."""
    return [{"filename": PRESET_PREFIX + name, "name": label + name} for name in names]


PC_LABEL = "Avatar: "   # a PC browser's menu also lists characters: tell the models apart


def model_of_preset(filename) -> str | None:
    """The model a `switch-config` file names ("model:<name>"), None for a character file."""
    if isinstance(filename, str) and filename.startswith(PRESET_PREFIX):
        return filename[len(PRESET_PREFIX):] or None
    return None


def saved_choices() -> dict[str, dict[str, str]]:
    """The avatar, voice type and language each robot's tablet picked while this VTuber kept them
    (SAVED_FILES), robot id -> {field: name}. Read only (see the module docstring)."""
    out: dict[str, dict[str, str]] = {}
    for field, (env, default) in SAVED_FILES.items():
        path = Path(os.environ.get(env, "").strip() or default)
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning(f"🎨 Old {field} choices not read ({path}: {e})")
            continue
        for robot_id, name in (data.items() if isinstance(data, dict) else []):
            if isinstance(robot_id, str) and isinstance(name, str):
                out.setdefault(robot_id, {})[field] = name
    return out


async def retarget_agent(ctx: "ServiceContext") -> bool:
    """The context's agent now works with ctx.live2d_model: the emotion tags listed in its system
    prompt and the expressions taken out of its replies. Its memory is kept (BasicMemoryAgent; any
    other agent keeps the old model's tags, and the avatar still changes)."""
    agent = ctx.agent_engine
    if not all(hasattr(agent, a) for a in ("_live2d_model", "_chat_function_factory", "set_system")):
        logger.warning(f"🎨 {type(agent).__name__} cannot change its emotion tags: they stay the old model's")
        return False
    system = await ctx.construct_system_prompt(ctx.character_config.persona_prompt)
    agent._live2d_model = ctx.live2d_model
    agent.set_system(system)
    agent.chat = agent._chat_function_factory()   # its actions_extractor holds the model
    ctx.system_prompt = system
    return True
