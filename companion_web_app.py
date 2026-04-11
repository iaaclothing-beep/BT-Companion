#!/usr/bin/env python3
"""
Application web Companion : 100 % en local sur la machine (127.0.0.1, sans cloud).
Accueil (profils + modèles), éditeur BT, session « modèle » sans trace cognitive.

  python companion_web_app.py
  python companion_web_app.py --port 8765 --no-browser

Profils : profiles/ · Modèles publiés : models/ · BT de base : companion_ui/default-behavior-tree.json

Actions BT : « shell:… » si COMPANION_EXEC_BT_ACTIONS=1 ; « calendar_win:15 » (minutes) pour
ouvrir un .ics (Calendrier Windows) si COMPANION_WIN_CALENDAR n’est pas à 0 (défaut actif).
"""
from __future__ import annotations

import argparse
import json
import os
import mimetypes
import uuid
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
UI_ROOT = ROOT / "companion_ui"
PROFILES_DIR = ROOT / "profiles"
MODELS_DIR = ROOT / "models"
BT_PROJECT = ROOT / "bt" / "behavior-tree.json"
DEFAULT_BT_FILE = UI_ROOT / "default-behavior-tree.json"


def _load_pipeline():
    import sys

    oargv = sys.argv[:]
    sys.argv = [str(ROOT / "companion_web_app.py"), "--text"]
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "companion_pipeline", ROOT / "05_pipeline_windows_mac.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.argv = oargv


def _default_bt_nodes() -> dict:
    if DEFAULT_BT_FILE.exists():
        try:
            data = json.loads(DEFAULT_BT_FILE.read_text(encoding="utf-8"))
            n = (data or {}).get("nodes") or {}
            if n:
                return n
        except (json.JSONDecodeError, OSError):
            pass
    if BT_PROJECT.exists():
        try:
            data = json.loads(BT_PROJECT.read_text(encoding="utf-8"))
            nodes = (data or {}).get("nodes") or {}
            if nodes:
                return nodes
        except (json.JSONDecodeError, OSError):
            pass
    return {
        "root": {
            "id": "root",
            "name": "Racine",
            "type": "selector",
            "keywords": [],
            "response": "",
            "conditions": [],
            "parent": None,
            "children": ["feuille_accueil"],
            "actions": [],
            "keywordActions": [],
            "confirmNext": None,
            "conversationMove": "",
        },
        "feuille_accueil": {
            "id": "feuille_accueil",
            "name": "Accueil",
            "type": "leaf",
            "keywords": [],
            "response": "Bonjour. Décrivez votre arbre dans l’éditeur à droite, puis testez ici.",
            "conditions": [],
            "parent": "root",
            "children": [],
            "actions": [],
            "keywordActions": [],
            "confirmNext": None,
            "conversationMove": "ecoute_question",
        },
    }


def _iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _safe_join_under(root: Path, rel: str) -> Path | None:
    p = (root / rel.lstrip("/")).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError:
        return None
    return p


class CompanionAppHandler(BaseHTTPRequestHandler):
    _nlp = None
    _owl = None
    _pipe = None

    @classmethod
    def ensure_models(cls):
        if cls._pipe is not None:
            return
        cls._pipe = _load_pipeline()
        cls._nlp = cls._pipe.NLPProcessor()
        cls._owl = cls._pipe.OWLResolver()

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, code: int, body: dict):
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._cors()
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, code: int, data: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, rel_path: str):
        path = _safe_join_under(UI_ROOT, rel_path)
        if not path or not path.is_file():
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        mime, _ = mimetypes.guess_type(str(path))
        mime = mime or "application/octet-stream"
        data = path.read_bytes()
        self._send_bytes(200, data, mime)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path or "/"

        if path == "/api/health":
            self._send_json(200, {"ok": True, "service": "companion_web_app"})
            return

        if path == "/api/bt/project":
            if BT_PROJECT.exists():
                try:
                    self._send_json(200, {"ok": True, "data": json.loads(BT_PROJECT.read_text(encoding="utf-8"))})
                except json.JSONDecodeError as e:
                    self._send_json(500, {"ok": False, "error": "invalid_project_json", "detail": str(e)})
            else:
                self._send_json(200, {"ok": True, "data": {"nodes": _default_bt_nodes()}})
            return

        if path == "/api/starter-bt":
            self._send_json(200, {"ok": True, "nodes": _default_bt_nodes()})
            return

        if path == "/api/models":
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            out = []
            for f in sorted(MODELS_DIR.glob("*.json")):
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                    out.append(
                        {
                            "id": d.get("id") or f.stem,
                            "displayName": d.get("displayName", f.stem),
                            "updatedAt": d.get("updatedAt", ""),
                        }
                    )
                except (json.JSONDecodeError, OSError):
                    continue
            self._send_json(200, {"ok": True, "models": out})
            return

        if path.startswith("/api/models/"):
            mid = path[len("/api/models/") :].strip("/")
            if not mid or "/" in mid:
                self._send_json(400, {"ok": False, "error": "invalid_id"})
                return
            fp = MODELS_DIR / f"{mid}.json"
            if not fp.is_file():
                self._send_json(404, {"ok": False, "error": "not_found"})
                return
            try:
                self._send_json(200, {"ok": True, "model": json.loads(fp.read_text(encoding="utf-8"))})
            except json.JSONDecodeError as e:
                self._send_json(500, {"ok": False, "error": "invalid_model", "detail": str(e)})
            return

        if path == "/api/profiles":
            PROFILES_DIR.mkdir(parents=True, exist_ok=True)
            out = []
            for f in sorted(PROFILES_DIR.glob("*.json")):
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                    d["_file"] = f.name
                    out.append(
                        {
                            "id": d.get("id") or f.stem,
                            "displayName": d.get("displayName", f.stem),
                            "notes": d.get("notes", ""),
                            "updatedAt": d.get("updatedAt", ""),
                        }
                    )
                except (json.JSONDecodeError, OSError):
                    continue
            self._send_json(200, {"ok": True, "profiles": out})
            return

        if path.startswith("/api/profiles/"):
            pid = path[len("/api/profiles/") :].strip("/")
            if not pid or "/" in pid:
                self._send_json(400, {"ok": False, "error": "invalid_id"})
                return
            fp = PROFILES_DIR / f"{pid}.json"
            if not fp.is_file():
                self._send_json(404, {"ok": False, "error": "not_found"})
                return
            try:
                self._send_json(200, {"ok": True, "profile": json.loads(fp.read_text(encoding="utf-8"))})
            except json.JSONDecodeError as e:
                self._send_json(500, {"ok": False, "error": "invalid_profile", "detail": str(e)})
            return

        if path in ("/", "/index.html"):
            self._send_file("index.html")
            return
        if path == "/editor.html":
            self._send_file("editor.html")
            return
        if path.startswith("/"):
            rel = path.lstrip("/")
            if rel and ".." not in rel:
                self._send_file(rel)
                return

        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path or "/"

        try:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln else b"{}"
            body = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self._send_json(400, {"ok": False, "error": "invalid_json", "detail": str(e)})
            return

        if path == "/api/simulate":
            phrase = (body.get("phrase") or "").strip()
            bt = body.get("bt") or {}
            pending = body.get("pending")
            if isinstance(pending, dict):
                pending = {
                    "from_id": pending.get("from_id") or pending.get("fromId"),
                    "target_id": pending.get("target_id") or pending.get("targetId"),
                }
            if not phrase:
                self._send_json(400, {"ok": False, "error": "phrase_required"})
                return
            if not isinstance(bt, dict) or not (bt.get("nodes") or {}):
                self._send_json(400, {"ok": False, "error": "bt.nodes_required"})
                return
            try:
                self.ensure_models()
            except Exception as e:
                self._send_json(
                    500,
                    {
                        "ok": False,
                        "error": "init_models",
                        "detail": str(e),
                    },
                )
                return
            want_trace = body.get("includeTrace", True)
            trace: list | None = [] if want_trace else None
            bt_sess = body.get("bt_session")
            if not isinstance(bt_sess, dict):
                bt_sess = None
            try:
                out = self._pipe.simulate_trainer_turn(
                    phrase,
                    bt,
                    nlp_processor=self._nlp,
                    owl_resolver=self._owl,
                    pending=pending,
                    trace=trace,
                    bt_session=bt_sess,
                )
                self._pipe.execute_calendar_win_actions(out.get("actions"), phrase)
                _shell = os.environ.get("COMPANION_EXEC_BT_ACTIONS", "").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                self._pipe.execute_bt_actions(out.get("actions"), enabled=_shell)
            except Exception as e:
                self._send_json(
                    500,
                    {
                        "ok": False,
                        "error": "simulate",
                        "detail": str(e),
                        "trace": trace or [],
                    },
                )
                return
            self._send_json(200, {"ok": True, **out})
            return

        if path == "/api/models":
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            mid = str(uuid.uuid4())
            name = (body.get("displayName") or "Modèle").strip() or "Modèle"
            bt_in = body.get("behaviorTree") or {}
            nodes = (bt_in.get("nodes") or {}) if isinstance(bt_in, dict) else {}
            if not nodes:
                self._send_json(400, {"ok": False, "error": "behaviorTree.nodes_required"})
                return
            mod = {
                "id": mid,
                "displayName": name,
                "createdAt": _iso_now(),
                "updatedAt": _iso_now(),
                "behaviorTree": {"nodes": nodes},
            }
            (MODELS_DIR / f"{mid}.json").write_text(
                json.dumps(mod, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self._send_json(200, {"ok": True, "model": mod})
            return

        if path == "/api/profiles":
            PROFILES_DIR.mkdir(parents=True, exist_ok=True)
            pid = str(uuid.uuid4())
            name = (body.get("displayName") or "Profil").strip() or "Profil"
            notes = (body.get("notes") or "").strip()
            use_project = bool(body.get("seedFromProject"))
            nodes = _default_bt_nodes()
            if use_project and BT_PROJECT.exists():
                try:
                    nodes = json.loads(BT_PROJECT.read_text(encoding="utf-8")).get("nodes") or nodes
                except (json.JSONDecodeError, OSError):
                    pass
            prof = {
                "id": pid,
                "displayName": name,
                "notes": notes,
                "createdAt": _iso_now(),
                "updatedAt": _iso_now(),
                "behaviorTree": {"nodes": nodes},
            }
            (PROFILES_DIR / f"{pid}.json").write_text(
                json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self._send_json(200, {"ok": True, "profile": prof})
            return

        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_PUT(self):
        parsed = urlparse(self.path)
        path = parsed.path or "/"

        if not path.startswith("/api/profiles/"):
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        pid = path[len("/api/profiles/") :].strip("/")
        if not pid or "/" in pid:
            self._send_json(400, {"ok": False, "error": "invalid_id"})
            return

        try:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln else b"{}"
            body = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self._send_json(400, {"ok": False, "error": "invalid_json", "detail": str(e)})
            return

        fp = PROFILES_DIR / f"{pid}.json"
        if not fp.is_file():
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        try:
            existing = json.loads(fp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {"id": pid}

        if "displayName" in body:
            existing["displayName"] = str(body["displayName"] or "").strip() or existing.get("displayName", "Profil")
        if "notes" in body:
            existing["notes"] = str(body.get("notes") or "")
        if "behaviorTree" in body and isinstance(body["behaviorTree"], dict):
            existing["behaviorTree"] = body["behaviorTree"]
        existing["id"] = pid
        existing["updatedAt"] = _iso_now()
        fp.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        self._send_json(200, {"ok": True, "profile": existing})

        if body.get("syncToProjectFile"):
            nodes = (existing.get("behaviorTree") or {}).get("nodes") or {}
            if nodes:
                BT_PROJECT.parent.mkdir(parents=True, exist_ok=True)
                BT_PROJECT.write_text(
                    json.dumps({"nodes": nodes}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path or "/"
        if not path.startswith("/api/profiles/"):
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        pid = path[len("/api/profiles/") :].strip("/")
        if not pid or "/" in pid:
            self._send_json(400, {"ok": False, "error": "invalid_id"})
            return
        fp = PROFILES_DIR / f"{pid}.json"
        if not fp.is_file():
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        try:
            fp.unlink()
        except OSError as e:
            self._send_json(500, {"ok": False, "error": "delete_failed", "detail": str(e)})
            return
        self._send_json(200, {"ok": True, "id": pid})


def run_server(host: str, port: int, open_browser: bool) -> None:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not UI_ROOT.is_dir():
        raise FileNotFoundError(f"Dossier interface manquant : {UI_ROOT}")

    url = f"http://{host}:{port}/"
    httpd = ThreadingHTTPServer((host, port), CompanionAppHandler)
    print(
        f"\nCompanion — interface web (local uniquement)\n  {url}\n"
        f"  Profils : {PROFILES_DIR}\n"
        f"  Modèles : {MODELS_DIR}\n"
        f"  Ctrl+C pour arrêter.\n"
    )
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception as e:
            print("(Navigateur non lancé automatiquement : %s)" % e)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt.")
    finally:
        httpd.server_close()


def main():
    ap = argparse.ArgumentParser(description="Companion — application web (profils + BT + pipeline)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="Ne pas ouvrir le navigateur")
    args = ap.parse_args()
    run_server(args.host, args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
