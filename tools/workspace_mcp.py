#!/usr/bin/env python3
"""Local MCP tools for an explicitly selected programming workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile

MAX_FILE = 1024 * 1024
MAX_RESULT = 12000
TASKS = {
    "status": ["git", "--no-optional-locks", "status", "--short"],
    "diff": ["git", "--no-pager", "diff", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
    "check": ["cargo", "check", "--locked"],
    "test": ["cargo", "test", "--locked"],
    "build": ["cargo", "build", "--locked"],
}

TOOLS = [
    ("list_directory", "List entries in a workspace directory. Use . for the root.", {"path": "string"}),
    ("search_code", "Find literal text in tracked and unignored files under a workspace path.", {"path": "string", "query": "string"}),
    ("read_file", "Read a UTF-8 source file, with 1-based inclusive line bounds.", {"path": "string", "start": "integer", "end": "integer"}),
    ("write_file", "Rewrite an existing UTF-8 file. Use the revision from read_file and send only the new content. For large edits, prefer small replace_text calls.", {"path": "string", "revision": "string", "text": "string"}),
    ("replace_text", "Make a small edit by replacing one exact, unique occurrence. Copy old text with indentation, excluding line prefixes. Use write_file for a full rewrite.", {"path": "string", "old": "string", "new": "string"}),
    ("create_file", "Create a new UTF-8 file in an existing directory. Fails if it already exists.", {"path": "string", "text": "string"}),
    ("run_task", "Run a fixed workspace task: status, diff against HEAD, check, test, or build.", {"task": "string"}),
]


def path_in(root, name):
    relative = Path(name)
    if relative.is_absolute():
        if not relative.is_relative_to(root):
            raise ValueError(f"Path is outside {root}. Use the MCP server assigned to that project or file.")
        relative = relative.relative_to(root)
    if any(part in ("..", ".git") for part in relative.parts):
        raise ValueError("Parent traversal and Git metadata paths are unsupported.")
    path = root
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise ValueError("Symbolic links are unsupported.")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Path leaves the workspace.")
    return path


def read(path):
    if not path.is_file():
        raise ValueError("Expected a regular file.")
    with path.open("rb") as f:
        data = f.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError("File exceeds the 1 MiB limit.")
    return data.decode("utf-8")


def run_command(root, command, task, success=(0,)):
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True) as proc:
            try:
                code = proc.wait(timeout=80)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                code = "timeout after 80 seconds"
        size = log.tell()
        if task in ("diff", "search"):
            log.seek(0)
            output = log.read(MAX_RESULT).decode(errors="replace")
            if size > MAX_RESULT:
                output += "\n[output truncated]"
        else:
            log.seek(max(0, size - MAX_RESULT))
            output = log.read(MAX_RESULT).decode(errors="replace")
        return f"Task {task}, exit {code}\n{output}", code not in success


def revision(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def call(root, name, args):
    if name == "run_task":
        task = args["task"]
        if task not in TASKS:
            raise ValueError("Choose status, diff, check, test, or build.")
        return run_command(root, TASKS[task], task)
    if name not in {"list_directory", "search_code", "read_file", "replace_text", "write_file", "create_file"}:
        raise ValueError("Unknown tool.")
    path = path_in(root, args["path"])
    if name == "list_directory":
        entries = sorted(p.name + ("/" if not p.is_symlink() and p.is_dir() else "")
                         for p in path.iterdir() if p.name != ".git")
        return "\n".join(entries)[:MAX_RESULT], False
    if name == "search_code":
        query = args["query"]
        if not query or "\n" in query or len(query) > 1024:
            raise ValueError("Provide one nonempty line of at most 1024 characters.")
        return run_command(root, ["git", "--literal-pathspecs", "grep", "--untracked", "--exclude-standard",
                                  "-nIF", "-e", query, "--", str(path.relative_to(root))], "search", (0, 1))
    if name == "read_file":
        start, end = args["start"], args["end"]
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            raise ValueError("Expected positive, inclusive line bounds.")
        original = read(path)
        lines = original.splitlines()
        selected = "\n".join(f"{i}: {line}" for i, line in enumerate(lines[start - 1:end], start))
        header = f"Revision: {revision(original)} | Total lines: {len(lines)}\n"
        return header + selected[:MAX_RESULT] + ("\n[truncated: request smaller line ranges]" if len(selected) > MAX_RESULT else ""), False
    if name == "create_file":
        data = args["text"].encode()
        if len(data) > MAX_FILE:
            raise ValueError("Content exceeds the 1 MiB limit.")
        with path.open("xb") as f:
            f.write(data)
        return f"Created {args['path']}", False
    original = read(path)
    if name == "write_file":
        if args["revision"] != revision(original):
            raise ValueError("The file changed. Read it again for the current revision.")
        updated = args["text"].encode("utf-8")
    else:
        old = args["old"]
        if not old or original.count(old) != 1:
            raise ValueError("The old text must occur exactly once. Read a smaller range and preserve indentation.")
        updated = original.replace(old, args["new"], 1).encode("utf-8")
    if len(updated) > MAX_FILE:
        raise ValueError("Result exceeds the 1 MiB limit.")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(updated)
            f.flush()
            temp.chmod(stat.S_IMODE(path.stat().st_mode))
            if read(path) != original:
                raise ValueError("File changed while preparing the edit. Read it again.")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return f"Updated {args['path']}", False


def dispatch(root, request, allowed_file):
    method = request["method"]
    params = request.get("params", {})
    if method == "initialize":
        return {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                "serverInfo": {"name": "strata-workspace", "version": "1.0"}}
    if method == "ping":
        return {}
    available = [tool for tool in TOOLS if allowed_file is None or tool[0] in {"read_file", "replace_text", "write_file"}]
    if method == "tools/list":
        scope = f"File: {allowed_file}." if allowed_file else f"Workspace: {root}."
        return {"tools": [{"name": name, "description": f"{desc} {scope}",
                           "inputSchema": {"type": "object", "required": list(fields),
                                           "properties": {k: {"type": t} for k, t in fields.items()},
                                           "additionalProperties": False}}
                          for name, desc, fields in available]}
    if method == "tools/call":
        try:
            name, args = params["name"], params.get("arguments", {})
            if allowed_file is not None and (name not in {"read_file", "replace_text", "write_file"}
                                             or path_in(root, args["path"]) != allowed_file):
                raise ValueError(f"This server handles only {allowed_file}.")
            content, error = call(root, name, args)
        except (ValueError, TypeError, OSError, KeyError, AttributeError) as exc:
            content, error = str(exc), True
        return {"content": [{"type": "text", "text": content}], "isError": error}
    raise KeyError(method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--file", help="Expose read and edit tools for just this existing file.")
    options = parser.parse_args()
    root = options.workspace.resolve(strict=True)
    if not root.is_dir() or root == Path.home().resolve() or root == Path("/"):
        parser.error("Select a project directory.")
    allowed_file = path_in(root, options.file) if options.file else None
    if allowed_file is not None and not allowed_file.is_file():
        parser.error("--file must identify an existing file in the workspace.")
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON object.")
            if "id" not in request:
                continue
            response = {"jsonrpc": "2.0", "id": request["id"]}
            try:
                response["result"] = dispatch(root, request, allowed_file)
            except KeyError:
                response["error"] = {"code": -32601, "message": "Unknown method"}
        except (ValueError, TypeError):
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid request"}}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
