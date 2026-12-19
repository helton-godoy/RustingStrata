#!/usr/bin/env python3
"""Scan objects reachable from one Git revision before publishing it."""

import argparse
import subprocess
import sys
from pathlib import Path

from repo_audit import HOST_PATH_RE, SAFE_DOC_USERS, SECRET_PATTERNS

ROOT = Path(__file__).resolve().parent.parent


def audit_revision(revision: str) -> list[str]:
    objects = subprocess.check_output(
        ["git", "rev-list", "--objects", "--no-object-names", "--end-of-options", revision],
        cwd=ROOT,
    ).splitlines()
    if not objects:
        raise ValueError("revision has no reachable objects")

    findings = []
    with subprocess.Popen(
        ["git", "cat-file", "--batch"], cwd=ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as reader:
        for object_id in objects:
            reader.stdin.write(object_id + b"\n")
            reader.stdin.flush()
            header = reader.stdout.readline().split()
            if len(header) != 3:
                raise ValueError("cannot read Git object")
            data = reader.stdout.read(int(header[2]))
            if reader.stdout.read(1) != b"\n":
                raise ValueError("incomplete Git object")
            if header[1] not in (b"blob", b"commit", b"tag"):
                continue
            content = data.decode("utf-8", errors="replace")
            labels = [label for label, pattern in SECRET_PATTERNS if pattern.search(content)]
            if any(len(match.group(2)) > 2 and match.group(2).lower() not in SAFE_DOC_USERS
                   for match in HOST_PATH_RE.finditer(content)):
                labels.append("personal host path")
            for label in labels:
                findings.append(f"{object_id.decode()}: {label}")
        reader.stdin.close()
        if reader.wait() != 0:
            raise ValueError("git cat-file failed")
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", help="Exact branch, tag or commit to publish")
    args = parser.parse_args()
    try:
        findings = audit_revision(args.revision)
    except (ValueError, subprocess.CalledProcessError) as error:
        print(f"History audit failed: {error}", file=sys.stderr)
        return 2
    for finding in findings:
        print(finding, file=sys.stderr)
    if findings:
        print(f"History audit found {len(findings)} issues.", file=sys.stderr)
        return 1
    print("History audit: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
