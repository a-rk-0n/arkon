#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Zero-Dependency Native ARM64 Client & Stdio MCP Proxy for RISE Physical RISC-V Runners MCP.

Connects to RISE's official physical RISC-V allocation service:
  https://riseriscvrunnerappqdvknz9s-mcp.functions.fnc.fr-par.scw.cloud/mcp
  Docs: https://ci.riseproject.dev/docs/mcp.html

Capabilities:
  - RFC 7591 Dynamic OAuth Client Registration + RFC 7636 PKCE (S256) loopback GitHub login (`--login`)
  - Automatic `refresh_token` rotation (stored outside git in `~/.config/rise-riscv-mcp/auth.json`, never printed)
  - Streamable HTTP MCP JSON-RPC + SSE (`text/event-stream`) parser for 90s `allocate` progress streams
  - All 6 RISE MCP tools: `list_configs`, `allocate`, `status`, `keepalive`, `release`, `list_machines`
  - Isolated ephemeral OpenSSH (`ssh.exe -F <temp>/ssh_config`) that NEVER touches `~/.ssh/` and enforces
    strict Windows `icacls` user-only permissions on the one-time private key, wiping it on `release`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RISE_ISSUER = os.environ.get(
    "RISE_MCP_ISSUER",
    "https://riseriscvrunnerappqdvknz9s-mcp.functions.fnc.fr-par.scw.cloud",
).rstrip("/")
RISE_MCP_URL = f"{RISE_ISSUER}/mcp"
AUTH_DIR = Path(os.environ.get("RISE_MCP_CONFIG_DIR", Path.home() / ".config" / "rise-riscv-mcp"))
AUTH_FILE = AUTH_DIR / "auth.json"
DEFAULT_CONFIG = "scaleway/scaleway-em-rv1"


def _b64url_nopad(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _restrict_file_acl(path: Path) -> None:
    if os.name == "nt":
        user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
        if user:
            subprocess.run(
                ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(R,W)"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    else:
        os.chmod(path, 0o600)


def _load_auth() -> Dict[str, Any]:
    if not AUTH_FILE.is_file():
        return {}
    try:
        return json.loads(AUTH_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_auth(data: Dict[str, Any]) -> None:
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    tmp = AUTH_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _restrict_file_acl(tmp)
    tmp.replace(AUTH_FILE)
    _restrict_file_acl(AUTH_FILE)


def check_service_health(timeout: float = 15.0) -> Dict[str, Any]:
    req_h = urllib.request.Request(f"{RISE_ISSUER}/health", headers={"User-Agent": "arkon-rise-mcp/1.0"})
    with urllib.request.urlopen(req_h, timeout=timeout) as r:
        health_txt = r.read().decode("utf-8", errors="replace").strip()
    req_m = urllib.request.Request(
        f"{RISE_ISSUER}/.well-known/oauth-authorization-server",
        headers={"User-Agent": "arkon-rise-mcp/1.0"},
    )
    with urllib.request.urlopen(req_m, timeout=timeout) as r:
        meta = json.loads(r.read().decode("utf-8"))
    return {
        "health": health_txt,
        "issuer": meta.get("issuer"),
        "registration_endpoint": meta.get("registration_endpoint"),
        "authorization_endpoint": meta.get("authorization_endpoint"),
        "token_endpoint": meta.get("token_endpoint"),
        "pkce_s256": "S256" in meta.get("code_challenge_methods_supported", []),
    }


def ensure_registered_client(auth: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    st = dict(auth if auth is not None else _load_auth())
    if st.get("client_id") and st.get("issuer") == RISE_ISSUER:
        return st
    payload = json.dumps(
        {
            "client_name": "Arkon RISC-V 64 Silicon Verifier (ARM64)",
            "redirect_uris": ["http://127.0.0.1/cb"],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{RISE_ISSUER}/oauth/register",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "arkon-rise-mcp/1.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        reg = json.loads(resp.read().decode("utf-8"))
    st["issuer"] = RISE_ISSUER
    st["client_id"] = reg["client_id"]
    st["client_id_issued_at"] = reg.get("client_id_issued_at", int(time.time()))
    _save_auth(st)
    return st


def interactive_oauth_login(open_browser: bool = True, wait_sec: int = 300) -> Dict[str, Any]:
    st = ensure_registered_client()
    client_id = st["client_id"]
    verifier = _b64url_nopad(secrets.token_bytes(32))
    challenge = _b64url_nopad(hashlib.sha256(verifier.encode("ascii")).digest())
    state_tok = _b64url_nopad(secrets.token_bytes(24))

    captured: Dict[str, str] = {}

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/cb":
                self.send_response(404)
                self.end_headers()
                return
            qs = urllib.parse.parse_qs(parsed.query)
            for k in ("code", "state", "error", "error_description"):
                if k in qs and qs[k]:
                    captured[k] = qs[k][0]
            ok = ("code" in captured) and (captured.get("state") == state_tok)
            body = (
                "<html><body style='font-family:sans-serif;padding:2rem'>"
                + (
                    "<h2>RISE RISC-V Runners MCP connected!</h2><p>You can close this tab and return to Antigravity.</p>"
                    if ok
                    else "<h2>RISE OAuth sign-in failed.</h2><p>Check the terminal output.</p>"
                )
                + "</body></html>"
            ).encode("utf-8")
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = httpd.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/cb"

    auth_qs = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "state": state_tok,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "resource": RISE_MCP_URL,
        }
    )
    authorize_url = f"{RISE_ISSUER}/oauth/authorize?{auth_qs}"
    print(json.dumps({"event": "rise_oauth_authorize_url", "url": authorize_url, "timeout_sec": wait_sec}), flush=True)
    if open_browser:
        try:
            webbrowser.open(authorize_url)
        except Exception:
            pass

    httpd.timeout = 1.0
    deadline = time.time() + wait_sec
    try:
        while time.time() < deadline and not captured:
            httpd.handle_request()
    finally:
        httpd.server_close()

    if "error" in captured:
        raise RuntimeError(f"RISE OAuth error: {captured.get('error')}: {captured.get('error_description', '')}")
    if "code" not in captured:
        raise TimeoutError(f"Timed out waiting {wait_sec}s for RISE GitHub OAuth callback.")
    if captured.get("state") != state_tok:
        raise RuntimeError("OAuth state mismatch on callback.")

    form = urllib.parse.urlencode(
        {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": captured["code"],
            "redirect_uri": redirect_uri,
            "code_verifier": verifier,
            "resource": RISE_MCP_URL,
        }
    ).encode("utf-8")
    treq = urllib.request.Request(
        f"{RISE_ISSUER}/oauth/token",
        data=form,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": "arkon-rise-mcp/1.0"},
    )
    with urllib.request.urlopen(treq, timeout=20) as resp:
        tok = json.loads(resp.read().decode("utf-8"))

    now = int(time.time())
    st["access_token"] = tok["access_token"]
    if tok.get("refresh_token"):
        st["refresh_token"] = tok["refresh_token"]
    st["expires_at"] = now + int(tok.get("expires_in", 3600)) - 60
    st["authenticated_at"] = now
    _save_auth(st)
    return {"authenticated": True, "issuer": RISE_ISSUER, "expires_at": st["expires_at"]}


def get_valid_access_token() -> str:
    env_tok = os.environ.get("RISE_RISCV_RUNNER_TOKEN", "").strip()
    if env_tok:
        return env_tok
    st = _load_auth()
    now = int(time.time())
    if st.get("access_token") and int(st.get("expires_at", 0)) > now:
        return str(st["access_token"])
    if st.get("refresh_token") and st.get("client_id"):
        form = urllib.parse.urlencode(
            {
                "grant_type": "refresh_token",
                "client_id": st["client_id"],
                "refresh_token": st["refresh_token"],
                "resource": RISE_MCP_URL,
            }
        ).encode("utf-8")
        treq = urllib.request.Request(
            f"{RISE_ISSUER}/oauth/token",
            data=form,
            method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": "arkon-rise-mcp/1.0"},
        )
        with urllib.request.urlopen(treq, timeout=20) as resp:
            tok = json.loads(resp.read().decode("utf-8"))
        st["access_token"] = tok["access_token"]
        if tok.get("refresh_token"):
            st["refresh_token"] = tok["refresh_token"]
        st["expires_at"] = now + int(tok.get("expires_in", 3600)) - 60
        _save_auth(st)
        return str(st["access_token"])
    raise RuntimeError(
        "RISE MCP is not authenticated yet. Run `python -B mcp/rise_riscv_mcp.py --login` once to sign in with GitHub."
    )


def parse_mcp_http_body(content_type: str, raw_bytes: bytes, target_id: int) -> Dict[str, Any]:
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if "text/event-stream" in content_type.lower() or text.startswith("event:") or text.startswith("data:"):
        last_msg: Optional[Dict[str, Any]] = None
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                payload = line[5:].strip()
                if not payload:
                    continue
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    if obj.get("id") == target_id and ("result" in obj or "error" in obj):
                        return obj
                    if "result" in obj or "error" in obj:
                        last_msg = obj
        if last_msg is not None:
            return last_msg
        raise RuntimeError(f"No JSON-RPC result frame found in SSE response ({len(raw_bytes)} bytes)")
    return json.loads(text)


class RiseRiscvMCPClient:
    def __init__(self, access_token: Optional[str] = None) -> None:
        self._override_token = access_token
        self._rpc_id = 0

    def _token(self) -> str:
        return self._override_token if self._override_token else get_valid_access_token()

    def rpc(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 150.0) -> Dict[str, Any]:
        self._rpc_id += 1
        req_id = self._rpc_id
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            RISE_MCP_URL,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._token()}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "User-Agent": "arkon-rise-mcp/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "application/json")
            raw = resp.read()
        msg = parse_mcp_http_body(ctype, raw, req_id)
        if "error" in msg:
            raise RuntimeError(f"RISE MCP RPC error on {method}: {msg['error']}")
        return msg.get("result", {})

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None, timeout: float = 150.0) -> Dict[str, Any]:
        res = self.rpc("tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout)
        if res.get("isError"):
            raise RuntimeError(f"RISE MCP tool `{name}` failed: {res.get('content')}")
        if isinstance(res.get("structuredContent"), dict):
            return res["structuredContent"]
        for item in res.get("content", []):
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    return json.loads(item["text"])
                except Exception:
                    return {"text": item["text"]}
        return res

    def list_configs(self) -> Dict[str, Any]:
        return self.call_tool("list_configs", {}, timeout=30.0)

    def list_machines(self) -> Dict[str, Any]:
        return self.call_tool("list_machines", {}, timeout=30.0)

    def allocate(self, config: str = DEFAULT_CONFIG) -> Dict[str, Any]:
        return self.call_tool("allocate", {"config": config}, timeout=160.0)

    def status(self, machine_id: str) -> Dict[str, Any]:
        return self.call_tool("status", {"machine_id": machine_id}, timeout=30.0)

    def keepalive(self, machine_id: str, minutes: int = 30) -> Dict[str, Any]:
        return self.call_tool("keepalive", {"machine_id": machine_id, "minutes": int(minutes)}, timeout=30.0)

    def release(self, machine_id: str) -> Dict[str, Any]:
        return self.call_tool("release", {"machine_id": machine_id}, timeout=30.0)


class IsolatedSSHBundle:
    """Materializes a RISE one-time SSH bundle in an isolated temp folder (`0` writes to `~/.ssh/`)."""

    def __init__(self, machine_id: str, conn: Dict[str, Any], base_temp: Optional[Path] = None) -> None:
        self.machine_id = machine_id
        root = base_temp if base_temp is not None else Path(tempfile.gettempdir())
        self.workdir = root / f"rise_rv64_ssh_{machine_id}_{os.getpid()}"
        self.workdir.mkdir(parents=True, exist_ok=True)

        ssh_bin = shutil.which("ssh") or r"C:\WINDOWS\System32\OpenSSH\ssh.EXE"
        self.ssh_exe = str(Path(ssh_bin))
        ssh_posix = Path(self.ssh_exe).as_posix()

        self.key_path = self.workdir / "id_agent"
        priv = conn["private_key"]
        if not priv.endswith("\n"):
            priv += "\n"
        self.key_path.write_bytes(priv.encode("utf-8"))
        _restrict_file_acl(self.key_path)

        self.known_hosts_path = self.workdir / "known_hosts"
        kh = conn["known_hosts"]
        if not kh.endswith("\n"):
            kh += "\n"
        self.known_hosts_path.write_bytes(kh.encode("utf-8"))

        jb_host = conn["jumpbox"]
        jb_port = int(conn.get("jumpbox_port", 22))
        user = conn.get("user", "runner")
        key_p = self.key_path.as_posix()
        kh_p = self.known_hosts_path.as_posix()
        port_flag = f" -p {jb_port}" if jb_port != 22 else ""

        # Quote executable and file paths safely for Windows OpenSSH ProxyCommand
        proxy_cmd = (
            f'"{ssh_posix}" -i "{key_p}" -o IdentitiesOnly=yes '
            f'-o "UserKnownHostsFile={kh_p}" -o StrictHostKeyChecking=yes'
            f"{port_flag} -W %h:%p jump@{jb_host}"
        )
        cfg_text = (
            f"Host {machine_id}\n"
            f"  User {user}\n"
            f'  IdentityFile "{key_p}"\n'
            f"  IdentitiesOnly yes\n"
            f'  UserKnownHostsFile "{kh_p}"\n'
            f"  StrictHostKeyChecking yes\n"
            f"  ServerAliveInterval 45\n"
            f"  ProxyCommand {proxy_cmd}\n"
        )
        self.config_path = self.workdir / "ssh_config"
        self.config_path.write_text(cfg_text, encoding="utf-8")

    def run_ssh(self, remote_script: str, timeout: float = 900.0) -> subprocess.CompletedProcess[str]:
        lf_bytes = remote_script.replace("\r\n", "\n").encode("utf-8")
        pr = subprocess.run(
            [self.ssh_exe, "-F", str(self.config_path), self.machine_id, "bash -s"],
            input=lf_bytes,
            capture_output=True,
            timeout=timeout,
        )
        return subprocess.CompletedProcess(
            args=pr.args,
            returncode=pr.returncode,
            stdout=pr.stdout.decode("utf-8", errors="replace"),
            stderr=pr.stderr.decode("utf-8", errors="replace"),
        )

    def cleanup(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


def run_stdio_mcp_proxy() -> None:
    client = RiseRiscvMCPClient()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}
        if req_id is None:
            continue
        try:
            res = client.rpc(method, params, timeout=165.0)
            out = {"jsonrpc": "2.0", "id": req_id, "result": res}
        except Exception as e:
            out = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(e)}}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description="RISE Physical RISC-V Runners MCP Client & Stdio Proxy")
    ap.add_argument("--health", action="store_true", help="Verify RISE MCP server health & OAuth metadata")
    ap.add_argument("--login", action="store_true", help="Run 1-time GitHub OAuth PKCE sign-in in browser")
    ap.add_argument("--no-open-browser", action="store_true", help="Print OAuth URL without calling webbrowser.open")
    ap.add_argument("--auth-status", action="store_true", help="Check local token presence (never prints secrets)")
    ap.add_argument("--list-configs", action="store_true", help="Call list_configs on RISE MCP")
    ap.add_argument("--list-machines", action="store_true", help="Call list_machines on RISE MCP")
    ap.add_argument("--release-all", action="store_true", help="Release any active RISC-V machines")
    ap.add_argument("--mcp", action="store_true", help="Run stdio MCP JSON-RPC proxy")
    args = ap.parse_args()

    if args.mcp:
        run_stdio_mcp_proxy()
        return 0
    if args.health:
        print(json.dumps(check_service_health(), indent=2))
        return 0
    if args.auth_status:
        st = _load_auth()
        now = int(time.time())
        print(
            json.dumps(
                {
                    "auth_file_exists": AUTH_FILE.is_file(),
                    "has_client_id": bool(st.get("client_id")),
                    "has_refresh_token": bool(st.get("refresh_token")),
                    "access_token_valid": bool(st.get("access_token") and int(st.get("expires_at", 0)) > now),
                },
                indent=2,
            )
        )
        return 0
    if args.login:
        res = interactive_oauth_login(open_browser=not args.no_open_browser)
        print(json.dumps(res, indent=2))
        return 0

    client = RiseRiscvMCPClient()
    if args.list_configs:
        print(json.dumps(client.list_configs(), indent=2))
        return 0
    if args.list_machines:
        print(json.dumps(client.list_machines(), indent=2))
        return 0
    if args.release_all:
        ms = client.list_machines().get("machines", [])
        released = [client.release(m["machine_id"]) for m in ms]
        print(json.dumps({"released_count": len(released), "released": released}, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
