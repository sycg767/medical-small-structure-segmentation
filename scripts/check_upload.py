"""Audit exact staged/tracked blobs and optionally all local Git history."""

import argparse
import re
import subprocess
import sys
from pathlib import PurePosixPath

MAX_BYTES = 2 * 1024 * 1024
ROOT_FILES = {"README.md", "AGENTS.md", "pyproject.toml", ".gitignore", ".gitattributes",
              "datasets/README.md", "experiments/README.md", "reports/README.md"}
CODE_DIRS = {"tools", "scripts", "shared", "models", "web", "tests", "configs", "requirements", "docs", ".github", "server_tools"}
TEXT_SUFFIXES = {".py", ".sh", ".json", ".txt", ".md", ".html", ".js", ".ts", ".tsx", ".css", ".svg", ".cjs", ".mjs", ".toml", ".yml", ".yaml"}
PUBLIC_RESULTS = {
    "summary.json", "config.json", "run_meta.json", "README.md",
    "experiment_registry.csv", "benchmark_summary.csv",
    "ablation_summary.json", "full_ablation_summary.json", "extended_ablation_summary.json",
    "overall_summary.json", "test_summary.json", "drive_zero_shot_summary.json",
}
PUBLIC_RELEASES = {"dataset_meta.json", "dataset_files.sha256", "splits.csv", "excluded_samples.csv", "index.json"}
PRIVATE_NAMES = {"kaggle.json", ".netrc", ".npmrc", "credentials.json", "credentials", "secret", "secrets", "token.json"}
SECRET = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{25,}|AKIA[A-Z0-9]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{32,})\b|-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----")
LOCAL_USER = re.compile(r"(?i)[A-Z]:[\\/]+Users[\\/]+[^\s\\/]+|/(?:home|Users)/[^/\s]+/")
ASSIGNED_SECRET = re.compile(r'''(?im)\b(?:password|token|api[_-]?key|secret|kaggle_key|github_token)\s*["']?\s*[:=]\s*["'][A-Za-z0-9+/=_-]{24,}["']''')


def allowed_path(name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or path.as_posix() != name or ".." in path.parts
            or any(part.lower() in PRIVATE_NAMES or part.lower().startswith(".env") for part in path.parts)):
        return False
    if name in ROOT_FILES:
        return True
    if path.parts[0] in CODE_DIRS:
        return path.suffix.lower() in TEXT_SUFFIXES
    if name.startswith("datasets/releases/"):
        return path.name in PUBLIC_RELEASES
    if name.startswith("results/"):
        return path.name in PUBLIC_RESULTS
    return name.startswith("reports/project_audit/") and path.suffix == ".md"


def content_problems(data):
    if len(data) > MAX_BYTES:
        return ["exceeds allowed size"]
    if b"\x00" in data:
        return ["binary content"]
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return ["non-UTF-8 blob"]
    if text.startswith("version https://git-lfs.github.com/spec/v1"):
        return ["large file pointer"]
    problems = []
    if SECRET.search(text) or ASSIGNED_SECRET.search(text):
        problems.append("credential pattern")
    if LOCAL_USER.search(text):
        problems.append("absolute personal workspace path")
    return problems


def git(*args):
    return subprocess.check_output(["git", *args])


def audit(include_history):
    entries = set()
    for line in git("ls-files", "--stage", "-z").split(b"\0"):
        if line:
            header, name = line.split(b"\t", 1)
            mode, oid, stage = header.decode().split()
            if stage != "0":
                raise ValueError("Index has unresolved merges")
            entries.add((mode, oid, name.decode("utf-8")))
    commits = []
    if include_history:
        commits = git("rev-list", "--all").decode().splitlines()
        for commit in commits:
            for line in git("ls-tree", "-r", "-z", commit).split(b"\0"):
                if line:
                    header, name = line.split(b"\t", 1)
                    mode, kind, oid = header.decode().split()
                    entries.add((mode, oid, name.decode("utf-8")))
    errors, cache = [], {}
    for mode, oid, name in sorted(entries, key=lambda row: row[2]):
        if mode not in ("100644", "100755") or not allowed_path(name):
            errors.append((name, "path or file type not approved for the repository"))
            continue
        if oid not in cache:
            size = int(git("cat-file", "-s", oid).decode())
            cache[oid] = ["exceeds allowed size"] if size > MAX_BYTES else content_problems(git("cat-file", "blob", oid))
        errors.extend((name, problem) for problem in cache[oid])
    for name, problem in errors:
        print(f"BLOCKED {name}: {problem}", file=sys.stderr)
    print(f"Audited {len(entries)} distinct staged/tracked file revisions and {len(commits)} history commits")
    return int(bool(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    sys.exit(audit(args.history))
