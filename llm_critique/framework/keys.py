"""Load API keys from a keys file or folder, so you don't have to export them in every shell.

Looked for, in this order (all that exist are read; the first value found for a name wins, and a
variable already set in the environment always wins):

  $CRITIQUE_KEYS            a file or a folder (set it to "off" to skip keys files)
  ~/.critique/keys.env
  ~/dev-keys, ~/.dev-keys   a file or a folder
  /dev-keys                 a file or a folder

A file holds NAME=value lines (dotenv style: `export`, quotes and # comments are fine). A folder
holds .env files like that, or one file per key named after the variable (ANTHROPIC_API_KEY or
ANTHROPIC_API_KEY.txt) whose content is the key.

Only names that look like keys are loaded (ending in _API_KEY, or named by a model in
models.yaml), so a keys file can't change PATH or other settings. Values are never printed.

Keys kept in a vault: HOME/key-commands.yaml maps a key's name to a command that prints it,
for example `ANTHROPIC_API_KEY: vault kv get -field=api_key secret/llm/anthropic` or
`OPENAI_API_KEY: op read op://Work/OpenAI/credential`. The command runs only when a call needs
the key, once per run, without a shell; its output is never printed.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
MAX_FILE_BYTES = 64 * 1024

# Names this process set from a keys file. They are kept out of the environment of `claude`
# and `codex`, so those tools keep using your login rather than a key they'd find there.
LOADED_FROM_FILES: Set[str] = set()


def default_locations() -> List[Path]:
    from .runstore import critique_home

    paths = []
    if (os.getenv("CRITIQUE_KEYS") or "").lower() == "off":
        return paths  # keys files disabled
    if os.getenv("CRITIQUE_KEYS"):
        paths.append(Path(os.environ["CRITIQUE_KEYS"]).expanduser())
    home = Path.home()
    paths += [critique_home() / "keys.env", home / "dev-keys", home / ".dev-keys",
              Path("/dev-keys")]
    return paths


def _allowed(name: str, extra: Set[str]) -> bool:
    return bool(NAME.match(name)) and (name.endswith("_API_KEY") or name in extra)


def _unquote(value: str) -> str:
    if "#" in value and not value.startswith(("'", '"')):
        value = value.split(" #", 1)[0].rstrip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return value


def parse_env_text(text: str) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = LINE.match(line)
        if match:
            values[match.group(1)] = _unquote(match.group(2))
    return values


def _read(path: Path) -> Optional[str]:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def read_location(path: Path) -> Dict[str, str]:
    """NAME -> value from one file or folder."""
    if path.is_file():
        text = _read(path)
        return parse_env_text(text) if text is not None else {}
    values: Dict[str, str] = {}
    if path.is_dir():
        for child in sorted(path.iterdir()):
            if not child.is_file() or child.name.startswith("."):
                continue
            stem = child.name[:-4] if child.name.endswith(".txt") else child.name
            text = _read(child)
            if text is None:
                continue
            if NAME.match(stem):
                values.setdefault(stem, text.strip())
            elif child.suffix == ".env" or child.name.endswith(".env"):
                for name, value in parse_env_text(text).items():
                    values.setdefault(name, value)
    return values


def load_keys(
    key_names: Iterable[str] = (),
    locations: Optional[List[Path]] = None,
    environ: Optional[Dict[str, str]] = None,
) -> List[Dict[str, object]]:
    """Set missing key variables from the keys locations. Returns what was loaded, without values."""
    environ = os.environ if environ is None else environ
    extra = {name for name in key_names if name}
    report = []
    for location in locations if locations is not None else default_locations():
        try:
            if not location.exists():
                continue
        except OSError:
            continue
        loaded = []
        for name, value in read_location(location).items():
            if value and _allowed(name, extra) and not environ.get(name):
                environ[name] = value
                loaded.append(name)
                if environ is os.environ:
                    LOADED_FROM_FILES.add(name)
        report.append({"source": str(location), "loaded": sorted(loaded)})
    return report


# ── keys from commands (a vault, 1Password, a keychain) ──────────────────────────────────────

KEY_COMMANDS_FILE = "key-commands.yaml"


def key_commands_path() -> Path:
    from .gateway import _home

    return _home() / KEY_COMMANDS_FILE


def key_commands() -> Dict[str, str]:
    """NAME -> command from HOME/key-commands.yaml (names must look like keys)."""
    import yaml

    path = key_commands_path()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeDecodeError):
        return {}
    except yaml.YAMLError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(name): str(cmd) for name, cmd in data.items()
            if cmd and NAME.match(str(name)) and str(name).endswith("_KEY")}


def key_present(name: Optional[str]) -> bool:
    """True when the key is in the environment or a command can fetch it."""
    if not name:
        return False
    return bool(os.getenv(name)) or name in key_commands()


def get_key(name: Optional[str]) -> Optional[str]:
    """The key's value: the environment first, then its command (which then sets it)."""
    if not name:
        return None
    if os.getenv(name):
        return os.environ[name]
    command = key_commands().get(name)
    if not command:
        return None
    from .gateway import run_key_command

    value = run_key_command(command, name)
    os.environ[name] = value
    LOADED_FROM_FILES.add(name)  # keep it away from claude/codex, which use your login
    return value
