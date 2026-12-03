"""Avatar models that need a license (CLAUDE.md 3.7): shown only when the server runs locally.

Models whose license does not allow showing them on a public server (Live2D's samples `mao_pro`,
`haru` and `shizuku`, a BOOTH model with its own terms) are not kept in this public repo. They are
in the private repo's `vtuber-conf/live2d-models-local/`, which the image's start-app links as
`live2d-models-local/` (`run-local-nodocker.sh` does the same), and their `model_dict.json` url
starts with `/live2d-models-local/`. Open-license models stay in `live2d-models/`.

DEPLOY_MODE=local (`.env.local`): that folder is served at /live2d-models-local and its models are
listed like the others. Any other value (`cloud`, or unset): the folder is not mounted, so its
urls answer 404, and its entries are left out wherever model_dict.json is read: a robot's avatar
list and saved choice, the "Character Preset" menu, `Live2dModel`. A default model (conf.yaml's
`live2d_model_name`, a character file) among them is replaced by the first model left.
"""

from __future__ import annotations

import json
import os
from urllib.parse import urlparse

from loguru import logger

LOCAL_DIR = "live2d-models-local"
LOCAL_URL = "/" + LOCAL_DIR


def allowed() -> bool:
    """True only with DEPLOY_MODE=local: anything else, unset included, hides the licensed models."""
    return os.environ.get("DEPLOY_MODE", "").strip() == "local"


def is_local_only(entry) -> bool:
    """A model_dict.json entry whose model is in live2d-models-local/ (its url, also a full one)."""
    url = entry.get("url") if isinstance(entry, dict) else None
    if not isinstance(url, str):
        return False
    path = urlparse(url).path
    return path == LOCAL_URL or path.startswith(LOCAL_URL + "/")


def visible(entries):
    """model_dict.json's entries this server may show: all of them only with DEPLOY_MODE=local."""
    if allowed() or not isinstance(entries, list):
        return entries
    return [e for e in entries if not is_local_only(e)]


def usable_name(name: str, model_dict_path: str = "model_dict.json") -> str:
    """`name`, or the first model this server may show when `name` is a licensed model it may not.
    Unchanged when model_dict.json does not list it (upstream's error) or lists no other model."""
    if allowed():
        return name
    try:
        with open(model_dict_path, encoding="utf-8") as f:
            entries = json.load(f)
    except (OSError, ValueError):
        return name
    if not isinstance(entries, list) or not any(
            isinstance(e, dict) and e.get("name") == name and is_local_only(e) for e in entries):
        return name
    shown = [e["name"] for e in visible(entries)
             if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"] and e.get("url")]
    if not shown:
        logger.warning(f"🎨 Avatar {name} is shown only with DEPLOY_MODE=local, and {model_dict_path} lists no other model")
        return name
    logger.warning(f"🎨 Avatar {name} is shown only with DEPLOY_MODE=local (licensed model): {shown[0]} instead")
    return shown[0]


def mount(app, static_files) -> bool:
    """Serve live2d-models-local/ at /live2d-models-local, only with DEPLOY_MODE=local (server.py).
    `static_files` is the StaticFiles class the other model folder is served with."""
    if not allowed():
        mode = os.environ.get("DEPLOY_MODE") or "unset"
        logger.info(f"🎨 Licensed avatar models hidden (DEPLOY_MODE={mode}): {LOCAL_URL} is not served")
        return False
    if not os.path.isdir(LOCAL_DIR):
        logger.info(f"🎨 No {LOCAL_DIR}/ folder: no licensed avatar models")
        return False
    app.mount(LOCAL_URL, static_files(directory=LOCAL_DIR), name=LOCAL_DIR)
    logger.info(f"🎨 Licensed avatar models served at {LOCAL_URL} (DEPLOY_MODE=local)")
    return True
