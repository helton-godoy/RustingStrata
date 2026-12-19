#!/usr/bin/env python3
"""Supervisiona sessões OpenCode v2 e retoma falhas de contexto com checkpoint."""
import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


def new_id(prefix):
    return prefix + uuid.uuid4().hex


class Unavailable(RuntimeError):
    """Falha transitória de transporte ou do servidor."""


class Api:
    def __init__(self, url, username=None, password=None):
        self.url = url.rstrip("/")
        self.headers = {"Accept": "application/json"}
        if password is not None:
            token = base64.b64encode(f"{username or 'opencode'}:{password}".encode()).decode()
            self.headers["Authorization"] = "Basic " + token

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        headers = dict(self.headers)
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        # As operações POST usadas aqui têm IDs estáveis ou são interrupções repetíveis.
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return json.load(response)
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    raise RuntimeError(f"OpenCode retornou HTTP {exc.code} em {path}") from exc
                if attempt == 2:
                    raise Unavailable(f"OpenCode retornou HTTP {exc.code} em {path}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise Unavailable(f"OpenCode indisponível em {path}") from None
            time.sleep(0.5 * (attempt + 1))

    def messages(self, session, query="order=desc&limit=100"):
        return self.request("GET", f"/api/session/{session}/message?{query}")["data"]

    def active(self, session):
        return session in self.request("GET", "/api/session/active")["data"]


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix=".continuity-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def context_error(error):
    if not isinstance(error, dict):
        return False
    message = str(error.get("message", "")).lower()
    return any(s in message for s in (
        "prompt is too long", "context length", "context window", "context size",
        "maximum context", "exceeds the available context", "context_length_exceeded",
    ))


def classify(messages, prompt_id=None):
    """Mensagens chegam em ordem decrescente. Ignora resultados anteriores ao prompt."""
    if prompt_id and not any(m.get("id") == prompt_id for m in messages):
        # O prompt pode ter saído da página após muitas ferramentas.
        # O chamador consulta a página de usuários para resolver essa situação.
        return "pending"
    outcome = None
    for m in messages:
        kind = m.get("type")
        if kind == "user" and (not prompt_id or m.get("id") == prompt_id):
            break
        if kind == "compaction" and m.get("status") == "failed":
            return "recover"
        if kind in ("assistant", "idle") and context_error(m.get("error")):
            return "recover"
        if kind == "assistant" and m.get("finish") == "length":
            return "recover"
        if kind == "assistant" and m.get("error"):
            return "failed"
        if kind == "idle":
            outcome = outcome or m.get("outcome")
        if kind == "assistant" or (kind == "compaction" and m.get("status") == "completed"):
            if not outcome:
                return "pending"
            break
        # O OpenCode pode emitir idle/succeeded depois de uma compactação falha.
    return {"succeeded": "success", "failed": "failed", "interrupted": "failed"}.get(outcome, "pending")


def git_snapshot(directory):
    result = []
    for args in (["status", "--short"], ["diff", "--stat"], ["diff", "--cached", "--stat"]):
        try:
            p = subprocess.run(["git", "-C", directory, *args], capture_output=True,
                               text=True, timeout=10, check=False)
            if p.returncode == 0 and p.stdout.strip():
                result.append(p.stdout.strip()[:2500])
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "\n".join(result)[:5000] or "Sem alterações identificadas ou diretório fora do Git."


def checkpoint(api, session, directory, original):
    recent = api.messages(session)
    first_users = api.messages(session, "type=user&order=asc&limit=20")
    recent_users = api.messages(session, "type=user&order=desc&limit=8")
    user_texts = []
    seen = set()
    for m in first_users[:1] + list(reversed(recent_users)):
        if m.get("id") not in seen:
            seen.add(m.get("id"))
            user_texts.append(str(m.get("text", ""))[:1800])
    summaries = [m.get("summary", "") for m in recent
                 if m.get("type") == "compaction" and m.get("status") == "completed"]
    notes = []
    for m in reversed(recent[:35]):
        if m.get("type") == "assistant":
            for part in m.get("content", []):
                if part.get("type") == "text":
                    notes.append(str(part.get("text", ""))[:400])
                elif part.get("type") == "tool":
                    state = part.get("state", {})
                    inputs = state.get("input", {})
                    # Registra apenas referências úteis, evitando argumentos e saídas completos.
                    refs = {k: str(inputs[k])[:300] for k in ("filePath", "path", "directory", "command")
                            if k in inputs}
                    notes.append(f"Ferramenta {part.get('name')}: {state.get('status')} {json.dumps(refs, ensure_ascii=False)}")
    try:
        with (Path(directory) / ".opencode/continuity.md").open(encoding="utf-8") as f:
            project_notes = f.read(2200)
    except (OSError, UnicodeError):
        project_notes = ""
    sections = [
        "Retome a tarefa de programação em português do Brasil após uma falha de contexto.",
        f"Sessão anterior: {session}. Diretório: {directory}.",
        "Confira os arquivos e o estado atual antes de editar. Não repita operações com efeitos externos sem verificar seu resultado. "
        "Se houver uma ferramenta interrompida, verifique seu efeito antes de prosseguir. Execute os testes pertinentes e informe o resultado.",
        "Objetivo inicial: " + (original or (user_texts[0] if user_texts else "Não registrado."))[:2200],
        "Solicitações do usuário registradas:\n" + "\n---\n".join(user_texts[-3:])[-2200:],
        "Último resumo concluído:\n" + (str(summaries[0])[:2200] if summaries else "Indisponível."),
        "Notas do projeto, a confirmar nos arquivos atuais:\n" + (project_notes or "Indisponíveis."),
        "Atividade recente, possivelmente incompleta:\n" + "\n".join(notes)[-1800:],
        "Estado Git no checkpoint:\n" + git_snapshot(directory)[:1600],
    ]
    return "\n\n".join(sections)


def run(api, path, state, poll, max_recoveries, timeout=0, stall_seconds=120):
    deadline = time.monotonic() + timeout if timeout else None
    delay = 2
    while True:
        remaining = deadline - time.monotonic() if deadline else 0
        if deadline and remaining <= 0:
            raise RuntimeError("Tempo de supervisão esgotado; o estado foi preservado.")
        try:
            return supervise(api, path, state, poll, max_recoveries, remaining, stall_seconds)
        except Unavailable as exc:
            print(f"{exc}. Nova tentativa em {delay}s.", file=sys.stderr, flush=True)
            time.sleep(min(delay, max(0, deadline - time.monotonic())) if deadline else delay)
            delay = min(delay * 2, 30)


def supervise(api, path, state, poll, max_recoveries, timeout=0, stall_seconds=120):
    deadline = time.monotonic() + timeout if timeout else None
    last_idle = None
    idle_since = None
    while True:
        if deadline and time.monotonic() >= deadline:
            raise RuntimeError("Tempo de supervisão esgotado; o estado foi preservado.")
        phase = state["phase"]
        sid = state["session"]
        if phase == "create":
            body = {"id": sid, "location": {"directory": state["directory"]},
                    "title": "Continuidade de programação"}
            body.update(state.get("session_options", {}))
            if state.get("previous"):
                body["metadata"] = {"continuityPreviousSession": state["previous"]}
            api.request("POST", "/api/session", body)
            state["phase"] = "prompt"
            save_state(path, state)
        elif phase == "prompt":
            api.request("POST", f"/api/session/{sid}/prompt",
                        {"id": state["prompt_id"], "text": state["prompt"]})
            state["phase"] = "monitor"
            save_state(path, state)
            print(f"Sessão {sid} iniciada.", flush=True)
        elif phase == "recover":
            previous = state["previous"]
            api.request("POST", f"/api/session/{previous}/interrupt")
            if api.active(previous):
                time.sleep(poll)
                continue
            # O prompt foi salvo antes da interrupção para permitir retomada após queda.
            state["phase"] = "create"
            save_state(path, state)
        elif phase == "monitor":
            messages = api.messages(sid)
            if api.active(sid):
                last_idle = None
                idle_since = None
                time.sleep(poll)
                continue
            anchor = state.get("prompt_id")
            if anchor and not any(m.get("id") == anchor for m in messages):
                users = api.messages(sid, "type=user&order=desc&limit=100")
                if any(m.get("id") == anchor for m in users):
                    # Sessão nova pertence ao supervisor. A última página já é posterior ao prompt.
                    messages = messages + [{"type": "user", "id": anchor}]
            result = classify(messages, anchor)
            if result == "pending" and stall_seconds and (messages or anchor):
                # Um processo interrompido pode deixar a sessão sem evento idle.
                signature = (sid, tuple((m.get("id"), m.get("type")) for m in messages[:3]))
                if signature != last_idle:
                    last_idle, idle_since = signature, time.monotonic()
                elif time.monotonic() - idle_since >= stall_seconds:
                    result = "recover"
                    print(f"Sessão {sid} sem atividade e sem conclusão; preparando checkpoint.", flush=True)
            if result == "success":
                state["phase"] = "done"
                save_state(path, state)
                print(f"Sessão {sid} concluída.", flush=True)
                return
            if result == "failed":
                raise RuntimeError(f"Sessão {sid} falhou por motivo diferente de contexto. Consulte os logs.")
            if result == "recover":
                if state["recoveries"] >= max_recoveries:
                    raise RuntimeError("Limite de retomadas atingido; estado preservado para inspeção.")
                info = api.request("GET", f"/api/session/{sid}")["data"]
                state["session_options"] = {
                    k: info[k] for k in ("agent", "model", "permissions") if k in info
                }
                prompt = checkpoint(api, sid, state["directory"], state.get("original", ""))
                if not state.get("original"):
                    users = api.messages(sid, "type=user&order=asc&limit=1")
                    if users:
                        state["original"] = str(users[0].get("text", ""))[:2200]
                state.update(phase="recover", previous=sid, session=new_id("ses"),
                             prompt_id=new_id("msg_"), prompt=prompt,
                             recoveries=state["recoveries"] + 1)
                save_state(path, state)
                print(f"Continuidade interrompida em {sid}; preparando nova sessão.", flush=True)
            else:
                time.sleep(poll)
        elif phase == "done":
            print(f"Sessão {sid} já concluída.", flush=True)
            return
        else:
            raise RuntimeError(f"Fase desconhecida: {phase}")



def follow_rustingstrata_job(binary, url, job_id, poll, timeout):
    """Observe a server job without starting an OpenCode writer for its project."""
    deadline = time.monotonic() + timeout if timeout else None
    reported = None
    while deadline is None or time.monotonic() < deadline:
        query = subprocess.run(
            [binary, "agent-jobs", "--url", url, "list"],
            check=True, capture_output=True, text=True, timeout=35,
        )
        jobs = json.loads(query.stdout)["jobs"]
        job = next((item for item in jobs if item["id"] == job_id), None)
        if job is None:
            raise RuntimeError(f"Tarefa não encontrada: {job_id}")
        current = (job["status"], job["message"])
        if current != reported:
            print(f"{current[0]} · {current[1]}", flush=True)
            reported = current
        if job["status"] == "completed":
            return
        if job["status"] in {"paused", "blocked", "cancelled"}:
            raise RuntimeError(f"Tarefa {job_id} ficou em {job['status']}. Consulte o servidor.")
        time.sleep(poll)
    raise RuntimeError(f"Tempo de acompanhamento esgotado para {job_id}.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:4096")
    parser.add_argument("--directory", default=".")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task", help="Inicia uma tarefa nova")
    group.add_argument("--session", help="Supervisiona uma sessão existente")
    group.add_argument("--server-job", help="Acompanha tarefa persistente do RustingStrata sem criar sessão de edição OpenCode")
    parser.add_argument("--rustingstrata-url", default="http://127.0.0.1:8080")
    parser.add_argument("--rustingstrata-bin", default="rustingstrata")
    parser.add_argument("--state", type=Path, help="Arquivo de estado persistente")
    parser.add_argument("--max-recoveries", type=int, default=2)
    parser.add_argument("--poll", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=0, help="Limite em segundos, 0 sem limite")
    parser.add_argument("--stall-seconds", type=float, default=120,
                        help="Tempo sem atividade e sem conclusão para retomar; 0 desativa")
    args = parser.parse_args()
    if args.poll <= 0 or args.max_recoveries < 0 or args.timeout < 0 or args.stall_seconds < 0:
        parser.error("Intervalos e limites inválidos.")
    if args.server_job:
        follow_rustingstrata_job(args.rustingstrata_bin, args.rustingstrata_url, args.server_job, args.poll, args.timeout)
        return
    directory = str(Path(args.directory).resolve())
    digest = hashlib.sha256(directory.encode()).hexdigest()[:20]
    root = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
    path = args.state or root / "rustingstrata/opencode" / (digest + ".json")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    api = Api(args.url, os.environ.get("OPENCODE_SERVER_USERNAME"),
              os.environ.get("OPENCODE_SERVER_PASSWORD"))
    lock_fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            if args.task or args.session:
                raise RuntimeError("Estado já existe. Use outro --state para iniciar uma supervisão.")
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["directory"] != directory or state["url"] != args.url.rstrip("/"):
                raise RuntimeError("Diretório ou servidor difere do estado salvo.")
        else:
            state = {"directory": directory, "url": args.url.rstrip("/"), "recoveries": 0}
            if args.task:
                state.update(phase="create", session=new_id("ses"), prompt_id=new_id("msg_"),
                             prompt=args.task, original=args.task)
            elif args.session:
                if not args.session.startswith("ses"):
                    raise RuntimeError("ID de sessão inválido.")
                info = api.request("GET", f"/api/session/{args.session}")["data"]
                if info["location"]["directory"] != directory:
                    raise RuntimeError("A sessão pertence a outro diretório.")
                state.update(phase="monitor", session=args.session,
                             session_options={k: info[k] for k in ("agent", "model", "permissions") if k in info})
            else:
                parser.error("Informe --task, --session ou um estado existente.")
            save_state(path, state)
        print(f"Estado: {path}", flush=True)
        run(api, path, state, args.poll, args.max_recoveries, args.timeout, args.stall_seconds)
    except BlockingIOError:
        raise RuntimeError("Outro supervisor já usa este estado.") from None
    finally:
        os.close(lock_fd)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Supervisão interrompida; estado preservado.", file=sys.stderr)
        sys.exit(130)
