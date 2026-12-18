"""Install the skills for Claude Code, Codex, pi and opencode, or build zips for claude.ai.

Two skills ship: decision (the /decision command: pick a style, run it, get the call) and
decision-flow (build, edit, compare and run flows directly). Both are installed by default.

All four read the open Agent Skills format: a folder with SKILL.md. The packaged folder only
uses frontmatter fields every surface accepts, and Codex's own settings live in
agents/openai.yaml, which the others ignore, so one folder serves them all.

Codex and pi share ~/.agents/skills, and opencode also reads ~/.claude/skills and
~/.agents/skills, so installing for several harnesses writes each folder once and skips opencode's
own folder when another install already covers it (two copies would load as duplicates).

A copied install also bundles the built-in flows and the personas under references/, so the
skill can run in host mode where the critique-flow command isn't available.
"""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Union

from .personas import PersonaLibrary
from .spec import BUILTIN_FLOWS_DIR

SKILL_NAME = "decision-flow"
SKILL_SOURCE = Path(__file__).resolve().parent / "skill" / SKILL_NAME
SKILLS = ["decision", "decision-flow"]
SKILL_SOURCES = {name: Path(__file__).resolve().parent / "skill" / name for name in SKILLS}


def expand_skills(choice: Optional[str]) -> List[str]:
    """decision | decision-flow | all (the default)."""
    if choice in (None, "all"):
        return list(SKILLS)
    if choice not in SKILL_SOURCES:
        raise ValueError(f"unknown skill {choice!r}; choose from {', '.join(SKILLS)}, all")
    return [choice]

# Where each tool looks for user-level and project-level skills.
TARGETS: Dict[str, Dict[str, str]] = {
    "claude": {"user": "~/.claude/skills", "project": ".claude/skills"},
    "codex": {"user": "~/.agents/skills", "project": ".agents/skills"},
    "pi": {"user": "~/.agents/skills", "project": ".agents/skills"},
    "opencode": {"user": "~/.config/opencode/skills", "project": ".opencode/skills"},
}
# Claude Code is the primary harness; "all" lists it first.
ALL_TARGETS = ["claude", "codex", "pi", "opencode"]
# Folders a harness reads besides its own, so an install there already reaches it.
ALSO_READS: Dict[str, List[str]] = {"opencode": ["claude", "codex", "pi"]}


def expand_targets(choice: str) -> List[str]:
    """claude | codex | pi | opencode | both (claude and codex) | all."""
    if choice == "all":
        return list(ALL_TARGETS)
    if choice == "both":
        return ["claude", "codex"]
    if choice not in TARGETS:
        raise ValueError(f"unknown target {choice!r}; choose from {', '.join(ALL_TARGETS)}, all")
    return [choice]


def destination(target: str, scope: str, cwd: Optional[Path] = None,
                skill: str = SKILL_NAME) -> Path:
    base = TARGETS[target][scope]
    path = Path(base).expanduser() if scope == "user" else (cwd or Path.cwd()) / base
    return path / skill


def personas_markdown(personas: Optional[PersonaLibrary] = None) -> str:
    personas = personas or PersonaLibrary()
    parts = [
        "# Personas",
        "",
        "Each persona's identity text, as the engine sends it as the system prompt. Personas are",
        "perspectives modelled on public figures, not their actual views.",
    ]
    for key in personas.keys():
        parts += ["", f"## {key}", "", personas.get(key).system_prompt()]
    return "\n".join(parts) + "\n"


def launcher_script() -> str:
    """A shell script that runs this install's critique-flow with the same Python.

    It lets the skill work from a plain virtual environment (pip install pydantic pyyaml)
    without `pip install -e .` putting critique-flow on the PATH.
    """
    root = Path(__file__).resolve().parents[2]
    return (
        "#!/bin/sh\n"
        "# Runs critique-flow from the install that wrote this skill.\n"
        f"PYTHONPATH={shlex.quote(str(root))}${{PYTHONPATH:+:$PYTHONPATH}} "
        f"exec {shlex.quote(sys.executable)} -m llm_critique.framework \"$@\"\n"
    )


def build(dest: Path, launcher: bool = True, skill: str = SKILL_NAME) -> List[str]:
    """Write a complete copy of the skill into dest (which must not exist). Returns the files.

    The launcher is only written for installs on this machine, never into the claude.ai zip,
    because it holds local paths.
    """
    shutil.copytree(SKILL_SOURCES[skill], dest,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    flows_dir = dest / "references" / "flows"
    flows_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(BUILTIN_FLOWS_DIR.glob("*.yaml")):
        shutil.copy2(path, flows_dir / path.name)
    (dest / "references" / "personas.md").write_text(personas_markdown(), encoding="utf-8")
    if launcher and os.name != "nt":
        script = dest / "scripts" / "critique-flow"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(launcher_script(), encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())


def _backup(path: Path, backups: Path) -> Optional[Path]:
    if not (path.exists() or path.is_symlink()):
        return None
    backups.mkdir(parents=True, exist_ok=True)
    stem = f"{path.parent.parent.name.lstrip('.')}-{path.parent.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    target = backups / stem
    count = 1
    while target.exists() or target.with_suffix(".link").exists():
        target = backups / f"{stem}-{count}"
        count += 1
    if path.is_symlink():
        target.with_suffix(".link").write_text(os.readlink(path), encoding="utf-8")
        path.unlink()
        return target.with_suffix(".link")
    shutil.move(str(path), str(target))
    return target


def install(
    targets: List[str],
    scope: str = "user",
    link: bool = False,
    dest_override: Optional[Union[str, Path]] = None,
    backups: Optional[Path] = None,
    cwd: Optional[Path] = None,
    dry_run: bool = False,
    skills: Optional[List[str]] = None,
) -> List[Dict[str, Optional[str]]]:
    """Copy (or symlink) the skill into each target. An existing copy is moved to backups first.

    Backups go outside the skills folder, so the tools don't load an old copy as a second skill.
    """
    from .runstore import critique_home

    backups = backups or critique_home() / "skill-backups"
    results = []
    for skill in skills or [SKILL_NAME]:
        written: Dict[str, str] = {}  # path -> the target that wrote it
        for target in targets:
            dest = (
                Path(dest_override).expanduser() / skill
                if dest_override
                else destination(target, scope, cwd, skill)
            )
            item: Dict[str, Optional[str]] = {
                "skill": skill, "target": target, "path": str(dest),
                "mode": "link" if link else "copy",
                "backup": None, "shared_with": None, "covered_by": None,
            }
            covering = [t for t in ALSO_READS.get(target, []) if t in targets and t != target]
            if not dest_override and covering:
                # opencode reads the claude and agents folders too; a second copy would duplicate.
                item.update(covered_by=covering[0],
                            path=str(destination(covering[0], scope, cwd, skill)), mode="covered")
                results.append(item)
                continue
            if str(dest) in written:
                item.update(shared_with=written[str(dest)], mode="shared")
                results.append(item)
                continue
            written[str(dest)] = target
            if not dry_run:
                dest.parent.mkdir(parents=True, exist_ok=True)
                backup = _backup(dest, backups)
                item["backup"] = str(backup) if backup else None
                if link:
                    dest.symlink_to(SKILL_SOURCES[skill], target_is_directory=True)
                else:
                    build(dest, skill=skill)
            results.append(item)
    return results


def make_zip(path: Union[str, Path], skill: str = SKILL_NAME) -> Path:
    """A zip with the skill's folder at its root, for uploading as a custom skill on claude.ai."""
    import tempfile

    out = Path(path).expanduser()
    if out.is_dir() or out.suffix.lower() != ".zip":
        out = out / f"{skill}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / skill
        build(folder, launcher=False, skill=skill)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    archive.write(file, Path(skill) / file.relative_to(folder))
    return out
