#!/usr/bin/env python3
"""Static security, privacy, and repository hygiene audit for RustingStrata.

Validates all Git-tracked files using Python stdlib only so it runs offline locally
and in GitHub Actions CI before publishing or merging PRs.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB

FORBIDDEN_EXTS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".gguf",
    ".safetensors",
    ".pt",
    ".pth",
    ".onnx",
    ".bin",
}

FORBIDDEN_PREFIXES = (
    "bench/gtx1650/runs/",
    ".bench_cache/",
    ".strata/",
    ".opencode/",
)

SECRET_PATTERNS = [
    ("PEM private key", re.compile(r"-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----")),
    ("AWS access key", re.compile(r"(?<![A-Za-z0-9_])AKIA[0-9A-Z]{16}(?![A-Za-z0-9_])")),
    (
        "GitHub token",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{16,}"
            r"|(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}"
        ),
    ),
    ("HuggingFace token", re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])")),
    ("API secret key", re.compile(r"(?<![A-Za-z0-9_])sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}")),
]

HOST_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.])/(home|media|Users)/([A-Za-z0-9_.-]+)")
UPSTREAM_VASYLT_PREFIXES = (
    "tools/glm_ref/",
    "tools/deepseek_ref/",
    "src/gemma4/",
    "tests/",
)
SAFE_DOC_USERS = {"user", "runner", "ubuntu", "ci", "dev", "me", "example", "alice", "bob"}
BLOCKED_EXACT_USERS = {"helton"}
LOCAL_USERNAME_RE = re.compile(r"\bpara\s+`helton`\b", re.IGNORECASE)


def git_tracked_files() -> list[str]:
    raw = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    )
    # Deduplicate while preserving order in case a file appears staged + modified.
    seen: set[str] = set()
    files: list[str] = []
    for p in raw.split(b"\x00"):
        if not p:
            continue
        s = p.decode("utf-8", errors="surrogateescape")
        if s not in seen:
            seen.add(s)
            files.append(s)
    return files


def check_gitignore_conflicts() -> list[str]:
    raw = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
    tracked = [p.decode("utf-8", errors="surrogateescape") for p in raw.split(b"\x00") if p]
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "-v", "--stdin"],
        input="\n".join(tracked) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        return [f"git check-ignore failed: {proc.stderr.strip()}"]
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def audit_repo(verbose: bool = False) -> list[str]:
    errors: list[str] = []
    tracked = git_tracked_files()
    if not tracked:
        return ["no Git-tracked files found"]

    for conflict in check_gitignore_conflicts():
        errors.append(f"tracked file matches .gitignore: {conflict}")

    for rel in tracked:
        full = ROOT / rel
        if not full.exists():
            continue
        lower = rel.lower()
        name_lower = full.name.lower()

        if name_lower == ".env" or (
            name_lower.startswith(".env.") and name_lower not in {".env.example", ".env.template"}
        ):
            errors.append(f"forbidden env file tracked: {rel}")

        size = full.stat().st_size
        is_small_test_gguf = (
            full.suffix.lower() == ".gguf"
            and rel.startswith("tests/fixtures/")
            and size <= 1 * 1024 * 1024
        )
        if full.suffix.lower() in FORBIDDEN_EXTS and not is_small_test_gguf:
            errors.append(f"forbidden binary/secret extension tracked: {rel}")

        if any(rel.startswith(p) for p in FORBIDDEN_PREFIXES):
            errors.append(f"tracked file inside ignored/local path prefix: {rel}")

        if size > MAX_FILE_BYTES:
            errors.append(f"tracked file exceeds 10 MiB ({size} bytes): {rel}")

        try:
            text = full.read_text(encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            # Skip binary assets below 10 MiB unless already disallowed by extension.
            continue

        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in SECRET_PATTERNS:
                if pat.search(line):
                    errors.append(f"{rel}:{lineno}: potential {label} detected")

            for m in HOST_PATH_RE.finditer(line):
                user = m.group(2)
                ul = user.lower()
                if ul in BLOCKED_EXACT_USERS:
                    errors.append(f"{rel}:{lineno}: unsanitized personal path /{m.group(1)}/{user}")
                elif ul == "vasylt" and rel.startswith(UPSTREAM_VASYLT_PREFIXES):
                    continue
                elif len(ul) <= 2 or ul in SAFE_DOC_USERS:
                    continue
                else:
                    errors.append(f"{rel}:{lineno}: unsanitized host path /{m.group(1)}/{user}")
            if LOCAL_USERNAME_RE.search(line):
                errors.append(f"{rel}:{lineno}: local OS username reference detected")

    if verbose and not errors:
        print(f"repo_audit: scanned {len(tracked)} tracked files, 0 issues found.")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit RustingStrata repository hygiene & privacy.")
    parser.add_argument("--verbose", action="store_true", help="Print summary even when passing.")
    args = parser.parse_args()

    errors = audit_repo(verbose=args.verbose or os.environ.get("CI") is not None)
    if errors:
        print("repo_audit FAILED:", file=sys.stderr)
        for err in errors[:100]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 100:
            print(f"  ... and {len(errors) - 100} more issues.", file=sys.stderr)
        return 1
    print("repo_audit: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
