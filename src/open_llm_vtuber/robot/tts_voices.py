"""Each robot's own TTS voice (CLAUDE.md 3.7): the same character with another voice.

A robot's tablet picks one of the voices listed in robot_voices.yaml (settings, tab Avatar, under
the models), e.g. feminine, neutral and masculine. Only that robot changes: the TTS engine its
context speaks with. Its character (persona), memory, conversation and avatar model stay, and no
other robot or client is touched. The tablet sends it through robot-server
({"type":"tts_voice","robot","name"}) and gets each robot's voice and the list back in the
"avatar" message ("tts_voice", "tts_voices").

robot_voices.yaml sits next to conf.yaml (vtuber-conf/ in our compose; ROBOT_VOICES_FILE sets
another path). Each voice overrides conf.yaml's tts_config: `tts_model` (default: conf.yaml's) and
that engine's settings, e.g. `edge_tts: {voice: ja-JP-KeitaNeural}`. edge_tts also takes `pitch`
("-50Hz") and `rate` ("+10%") here (EdgeVoice; upstream's engine takes only the voice). `default`
names the voice of a robot that never picked one (else the first). No file, or no voice in it:
the list is empty, the tablet shows no voices and every robot speaks with conf.yaml's tts_config.

The choice is kept per robot like the avatar (ROBOT_TTS_VOICES_FILE, default
robot_state/tts_voices.json, the vtuber-state volume). The file is read once at start: restart
the VTuber after editing it. Only the robot clients use these voices; when the robot's own speaker
is the voice ("Kachaka voice" on), the TTS audio is only a muted mouth track, so the voice is not
heard.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import edge_tts
from loguru import logger

from ..tts.edge_tts import TTSEngine as EdgeTTSEngine
from ..tts.tts_factory import TTSFactory

if TYPE_CHECKING:
    from ..config_manager.tts import TTSConfig
    from ..tts.tts_interface import TTSInterface

FILE_ENV = "ROBOT_VOICES_FILE"
FILE_NAME = "robot_voices.yaml"
STATE_FILE = "robot_state/tts_voices.json"
VOICES_MAX = 20
NAME_MAX = 64


def default_path() -> str:
    """ROBOT_VOICES_FILE, else robot_voices.yaml in conf.yaml's real folder (/app/conf in Docker,
    where /app/conf.yaml links to it)."""
    if path := os.environ.get(FILE_ENV, "").strip():
        return path
    return str(Path(os.path.realpath("conf.yaml")).parent / FILE_NAME)


class EdgeVoice(EdgeTTSEngine):
    """edge-tts with a pitch and a rate. Bad values fail here, when the voice is first used, not at
    every sentence."""

    def __init__(self, voice: str, pitch: str = "+0Hz", rate: str = "+0%", **_ignored):
        super().__init__(voice)
        self.pitch, self.rate = str(pitch), str(rate)
        edge_tts.Communicate("check", self.voice, pitch=self.pitch, rate=self.rate)   # ValueError if malformed

    def generate_audio(self, text, file_name_no_ext=None):
        file_name = self.generate_cache_file_name(file_name_no_ext, self.file_extension)
        try:
            edge_tts.Communicate(text, self.voice, pitch=self.pitch, rate=self.rate).save_sync(file_name)
        except Exception as e:
            logger.critical(f"\nError: edge-tts unable to generate audio ({self.voice}): {e}")
            return None
        return file_name


class TtsVoices:
    """The voices of robot_voices.yaml, and one TTS engine per voice, made when first used and then
    shared by every robot that picked it."""

    def __init__(self, path: str | None = None):
        self.path = path if path is not None else default_path()
        self.voices: dict[str, dict] = {}
        self.default: str | None = None
        self._engines: dict[str, "TTSInterface | None"] = {}
        self._load()

    def _load(self) -> None:
        if not self.path or not Path(self.path).is_file():
            logger.info(f"🗣️ No robot voices ({self.path} not found): every robot speaks with conf.yaml's tts_config")
            return
        from ..config_manager.utils import read_yaml
        try:
            data = read_yaml(self.path) or {}
        except Exception as e:
            logger.warning(f"🗣️ Robot voices not read ({self.path}: {e}): every robot speaks with conf.yaml's tts_config")
            return
        voices = data.get("voices") if isinstance(data, dict) else None
        if not isinstance(voices, dict):
            logger.warning(f"🗣️ {self.path} has no `voices:` map: every robot speaks with conf.yaml's tts_config")
            return
        for name, spec in voices.items():
            if not (isinstance(name, str) and 0 < len(name) <= NAME_MAX and isinstance(spec, dict)):
                logger.warning(f"🗣️ Robot voice {name!r} skipped: needs a short name and a map of settings")
                continue
            if len(self.voices) == VOICES_MAX:
                logger.warning(f"🗣️ More than {VOICES_MAX} robot voices: the rest are skipped")
                break
            self.voices[name] = spec
        wanted = data.get("default")
        self.default = wanted if wanted in self.voices else next(iter(self.voices), None)
        if wanted is not None and wanted not in self.voices:
            logger.warning(f"🗣️ Default robot voice {wanted!r} is not listed: {self.default} instead")
        logger.info(f"🗣️ Robot voices: {', '.join(self.voices) or 'none'} (default {self.default})")

    @property
    def names(self) -> list[str]:
        return list(self.voices)

    def usable(self, name: str | None) -> str | None:
        """`name` if it is listed, else the default (None: no voices)."""
        return name if name in self.voices else self.default

    def engine(self, name: str | None, base: "TTSConfig") -> "TTSInterface | None":
        """The engine of voice `name` (the default voice if not listed), over conf.yaml's tts_config
        `base`. None: no voices, or this one cannot be made (logged once); keep the current engine."""
        name = self.usable(name)
        if name is None:
            return None
        if name not in self._engines:
            self._engines[name] = self._build(name, base)
        return self._engines[name]

    def _build(self, name: str, base: "TTSConfig") -> "TTSInterface | None":
        spec = self.voices[name]
        model = str(spec.get("tts_model") or base.tts_model)
        own = getattr(base, model.lower(), None)   # that engine's block in conf.yaml, if any
        settings = own.model_dump() if own is not None else {}
        if isinstance(spec.get(model), dict):
            settings.update(spec[model])
        try:
            if model == "edge_tts":
                engine = EdgeVoice(**settings)
            else:
                engine = TTSFactory.get_tts_engine(model, **settings)
        except Exception as e:
            logger.error(f"🗣️ Robot voice {name} ({model}) could not be made: {e}. Robots that pick it keep their voice")
            return None
        logger.info(f"🗣️ Robot voice {name}: {model} {settings}")
        return engine
