"""Each robot's own TTS voice and output language (CLAUDE.md 3.7): the same character, heard with
another voice type, speaking another language.

A robot's tablet picks, in its settings (tab Voice, only while the tablet is the voice), one voice
type and one output language listed in robot_voices.yaml: e.g. feminine / neutral / masculine, and
japanese / english. Only that robot changes. Its character (persona), memory, conversation and
avatar model stay, and no other robot or client is touched.
- The voice type and the language pick its context's TTS engine.
- The language also picks the rules appended to its agent's persona (`prompt`): which language the
  AI answers in, whatever language the person speaks or earlier messages were in.
The tablet sends them through robot-server ({"type":"tts_voice"|"output_language","robot","name"})
and gets each robot's state and the lists back in the "avatar" message ("tts_voice",
"tts_voices", "output_language", "output_languages").

robot_voices.yaml sits next to conf.yaml (vtuber-conf/ in our compose; ROBOT_VOICES_FILE sets
another path). Each voice overrides conf.yaml's tts_config: `tts_model` (default: conf.yaml's) and
that engine's settings, e.g. `edge_tts: {voice: ja-JP-KeitaNeural}`. Under a language's name it can
override them again for that language (`english: {edge_tts: {voice: en-US-BrianMultilingualNeural}}`);
without one, the voice is used as it is (a multilingual voice speaks every language). edge_tts also
takes `pitch` ("-20Hz") and `rate` ("+10%") here (EdgeVoice; upstream's engine takes only the
voice). `default` and `default_language` name what a robot that never picked uses (else the first).
No file, or no voice / language in it: that list is empty, the tablet shows no choice, and every
robot speaks with conf.yaml's tts_config / gets no language rules.

The robot's language is used only while its tablet is the voice. While its own speaker is the voice
("Kachaka voice" on: the TTS audio is only a muted mouth track timed for Japanese, and Kachaka's
English is untested) it speaks the default language; the "avatar" message then says so.

Every other context (the default one, a PC browser) gets the default language's rules
(`language_rules`, called by ServiceContext.construct_system_prompt).

The choices are kept per robot like the avatar (ROBOT_TTS_VOICES_FILE and ROBOT_LANGUAGES_FILE,
default robot_state/tts_voices.json and robot_state/languages.json, the vtuber-state volume). The
file is read once at start: restart the VTuber after editing it.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import edge_tts
from loguru import logger

from ..tts.edge_tts import TTSEngine as EdgeTTSEngine
from ..tts.tts_factory import TTSFactory

if TYPE_CHECKING:
    from ..config_manager.tts import TTSConfig
    from ..service_context import ServiceContext
    from ..tts.tts_interface import TTSInterface

FILE_ENV = "ROBOT_VOICES_FILE"
FILE_NAME = "robot_voices.yaml"
STATE_FILE = "robot_state/tts_voices.json"
LANGUAGES_STATE_FILE = "robot_state/languages.json"
LANGUAGE_ATTR = "robot_language_rules"   # set on a robot client's context by the bridge
VOICES_MAX = 20
NAME_MAX = 64


def default_path() -> str:
    """ROBOT_VOICES_FILE, else robot_voices.yaml in conf.yaml's real folder (/app/conf in Docker,
    where /app/conf.yaml links to it)."""
    if path := os.environ.get(FILE_ENV, "").strip():
        return path
    return str(Path(os.path.realpath("conf.yaml")).parent / FILE_NAME)


@lru_cache(maxsize=4)
def _default_rules(path: str) -> str:
    voices = TtsVoices(path)
    return voices.rules(voices.default_language)


def language_rules(ctx: "ServiceContext") -> str:
    """[robot fork hook] The output-language rules appended to a context's persona when its system
    prompt is built: its robot's language (set by the bridge), else robot_voices.yaml's default one.
    Empty without a file or languages."""
    rules = getattr(ctx, LANGUAGE_ATTR, None)
    if rules is None:
        rules = _default_rules(default_path())
    return "\n" + rules.strip() + "\n" if rules and rules.strip() else ""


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


def _named_maps(raw, what: str) -> dict[str, dict]:
    """name -> settings map, at most VOICES_MAX, bad entries skipped (logged)."""
    out: dict[str, dict] = {}
    for name, spec in (raw.items() if isinstance(raw, dict) else []):
        if not (isinstance(name, str) and 0 < len(name) <= NAME_MAX and isinstance(spec, dict)):
            logger.warning(f"🗣️ Robot {what} {name!r} skipped: needs a short name and a map of settings")
            continue
        if len(out) == VOICES_MAX:
            logger.warning(f"🗣️ More than {VOICES_MAX} robot {what}s: the rest are skipped")
            break
        out[name] = spec
    return out


def _pick_default(wanted, names: dict, what: str) -> str | None:
    default = wanted if wanted in names else next(iter(names), None)
    if wanted is not None and wanted not in names:
        logger.warning(f"🗣️ Default robot {what} {wanted!r} is not listed: {default} instead")
    return default


class TtsVoices:
    """The voices and languages of robot_voices.yaml, and one TTS engine per voice and language,
    made when first used and then shared by every robot that picked them."""

    def __init__(self, path: str | None = None):
        self.path = path if path is not None else default_path()
        self.voices: dict[str, dict] = {}
        self.languages: dict[str, dict] = {}
        self.default: str | None = None
        self.default_language: str | None = None
        self._engines: dict[tuple, "TTSInterface | None"] = {}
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
        if not isinstance(data, dict):
            data = {}
        self.languages = _named_maps(data.get("languages"), "language")
        self.voices = _named_maps(data.get("voices"), "voice")
        if not self.voices:
            logger.warning(f"🗣️ {self.path} has no `voices:` map: every robot speaks with conf.yaml's tts_config")
        self.default = _pick_default(data.get("default"), self.voices, "voice")
        self.default_language = _pick_default(data.get("default_language"), self.languages, "language")
        logger.info(f"🗣️ Robot voices: {', '.join(self.voices) or 'none'} (default {self.default}); "
                    f"languages: {', '.join(self.languages) or 'none'} (default {self.default_language})")

    @property
    def names(self) -> list[str]:
        return list(self.voices)

    @property
    def language_names(self) -> list[str]:
        return list(self.languages)

    def usable(self, name: str | None) -> str | None:
        """Voice `name` if it is listed, else the default (None: no voices)."""
        return name if name in self.voices else self.default

    def usable_language(self, name: str | None) -> str | None:
        """Language `name` if it is listed, else the default (None: no languages)."""
        return name if name in self.languages else self.default_language

    def rules(self, language: str | None) -> str:
        """The persona rules of a language ("" if none)."""
        rules = self.languages.get(self.usable_language(language) or "", {}).get("prompt")
        return rules if isinstance(rules, str) else ""

    def engine(self, name: str | None, language: str | None, base: "TTSConfig") -> "TTSInterface | None":
        """The engine of voice `name` in `language` (the defaults if not listed), over conf.yaml's
        tts_config `base`. None: no voices, or this one cannot be made (logged once); keep the
        current engine."""
        name, language = self.usable(name), self.usable_language(language)
        if name is None:
            return None
        if (name, language) not in self._engines:
            self._engines[(name, language)] = self._build(name, language, base)
        return self._engines[(name, language)]

    def _build(self, name: str, language: str | None, base: "TTSConfig") -> "TTSInterface | None":
        spec = self.voices[name]
        over = spec.get(language) if language and isinstance(spec.get(language), dict) else {}
        model = str(over.get("tts_model") or spec.get("tts_model") or base.tts_model)
        own = getattr(base, model.lower(), None)   # that engine's block in conf.yaml, if any
        settings = own.model_dump() if own is not None else {}
        for layer in (spec, over):   # the voice, then its override for this language
            if isinstance(layer.get(model), dict):
                settings.update(layer[model])
        label = f"{name}/{language}" if language else name
        try:
            if model == "edge_tts":
                engine = EdgeVoice(**settings)
            else:
                engine = TTSFactory.get_tts_engine(model, **settings)
        except Exception as e:
            logger.error(f"🗣️ Robot voice {label} ({model}) could not be made: {e}. Robots that pick it keep their voice")
            return None
        logger.info(f"🗣️ Robot voice {label}: {model} {settings}")
        return engine
