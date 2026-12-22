"""Inventory repository-writing steps from the checked-out GitHub workflow definitions."""
from __future__ import annotations

import argparse
import json
import re
import shlex
from pathlib import Path

import yaml


CI_PUSH = "scripts/ci_push.sh"
DIRECT_WRITE = re.compile(r"\bgit\s+push\b|\bgh\s+pr\s+merge\b|\bcreateCommitOnBranch\b")
WRITE_ACTION = re.compile(r"git-auto-commit|add-and-commit|github-push-action", re.IGNORECASE)
LITERAL_PATH = re.compile(r"[A-Za-z0-9._/-]+")
GITHUB_TOKEN = re.compile(r"\$\{\{\s*(secrets|github)\.(GITHUB_TOKEN|token)\s*\}\}", re.IGNORECASE)


def _paths(command: str) -> list[str] | None:
    try:
        parts = shlex.split(command, comments=True)
    except ValueError:
        return None
    if len(parts) < 4 or parts[:2] != ["bash", CI_PUSH]:
        return None
    paths = parts[3:]
    return paths if all(LITERAL_PATH.fullmatch(path) for path in paths) else None


def _contents(workflow: dict, job: dict) -> str:
    permissions = job.get("permissions", workflow.get("permissions"))
    if permissions is None:
        return "repository_default"
    if isinstance(permissions, dict):
        return permissions.get("contents", "none")
    return {"read-all": "read", "write-all": "write"}.get(permissions, "none")


def inventory(root: Path) -> dict:
    workflows = sorted((root / ".github" / "workflows").glob("*.y*ml"))
    steps, unresolved = [], []
    for path in workflows:
        workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        for job_name, job in workflow.get("jobs", {}).items():
            for step in job.get("steps", []):
                command = step.get("run") or ""
                uses = step.get("uses") or ""
                loc = {"workflow": path.name, "job": job_name,
                       "step": step.get("name") or step.get("id") or "(unnamed)"}
                for line in command.replace("\\\n", " ").splitlines():
                    if line.lstrip().startswith("#"):
                        continue
                    if CI_PUSH in line:
                        paths = _paths(line)
                        if paths is None:
                            unresolved.append({**loc, "reason": "unparsed_ci_push_arguments"})
                            continue
                        env = {**(workflow.get("env") or {}), **(job.get("env") or {}), **(step.get("env") or {})}
                        token = env.get("GITHUB_TOKEN")
                        steps.append({
                            **loc,
                            "paths": paths,
                            "destination": "main",
                            "contents_permission": _contents(workflow, job),
                            "credential": ("github_actions_token" if token and GITHUB_TOKEN.fullmatch(token)
                                           else "custom_or_unresolved"),
                        })
                    if DIRECT_WRITE.search(line):
                        unresolved.append({**loc, "reason": "direct_git_or_github_write"})
                if WRITE_ACTION.search(uses):
                    unresolved.append({**loc, "reason": "third_party_write_action"})
    return {
        "workflows_scanned": len(workflows),
        "writer_workflows": len({step["workflow"] for step in steps}),
        "writer_calls": len(steps),
        "configuration_paths": sorted({path for step in steps for path in step["paths"]
                                       if not (path == "outputs" or path.startswith("outputs/"))}),
        "writers": steps,
        "unresolved": unresolved,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report = inventory(args.root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if not report["workflows_scanned"] or report["unresolved"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
