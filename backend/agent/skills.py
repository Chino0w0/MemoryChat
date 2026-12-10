from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from contracts import SkillMeta
from security import SKILL_NAME_PATTERN, SkillSecurityError, validate_skill_name


class SkillLoader:
    """Scans skills/*/SKILL.md using progressive disclosure with strict path containment."""

    def __init__(self, skills_root: str | Path):
        self.skills_root = Path(skills_root)

    def list_skills(self) -> list[SkillMeta]:
        if not self.skills_root.exists():
            return []
        root_resolved = self.skills_root.resolve()
        results: list[SkillMeta] = []
        for child in sorted(self.skills_root.iterdir()):
            if not child.is_dir():
                continue
            dir_name = child.name
            if not SKILL_NAME_PATTERN.fullmatch(dir_name):
                continue
            skill_md = child / "SKILL.md"
            if not skill_md.exists():
                continue
            resolved = skill_md.resolve()
            if not resolved.is_relative_to(root_resolved) or not resolved.is_file():
                continue
            meta = self._parse_frontmatter(resolved.read_text(encoding="utf-8"))
            raw_name = meta.get("name") or dir_name
            name = raw_name if SKILL_NAME_PATTERN.fullmatch(raw_name) and raw_name == dir_name else dir_name
            desc = str(meta.get("description") or "").strip()
            results.append(
                SkillMeta(
                    name=name,
                    description=desc,
                    path=f"skills/{dir_name}/SKILL.md",
                )
            )
        return results

    def load_skill_body(self, name: str) -> str | None:
        valid_name = validate_skill_name(name)
        root_resolved = self.skills_root.resolve()
        target = self.skills_root / valid_name / "SKILL.md"
        target_resolved = target.resolve()
        if not target_resolved.is_relative_to(root_resolved):
            raise SkillSecurityError(f"Resolved skill path escapes skills_root: {valid_name}")
        if not target_resolved.is_file():
            return None
        raw = target_resolved.read_text(encoding="utf-8")
        return re.sub(r"^---\s*\n.*?\n---\s*\n?", "", raw, count=1, flags=re.DOTALL).strip()

    @staticmethod
    def _parse_frontmatter(raw: str) -> dict[str, Any]:
        match = re.match(r"^---\s*\n(.*?)\n---", raw, flags=re.DOTALL)
        if not match:
            return {}
        meta: dict[str, Any] = {}
        for line in match.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip('"').strip("'")
        return meta
