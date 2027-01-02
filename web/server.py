import base64
import contextvars
import hashlib
import io
import json
import os
import secrets
import sys
import threading
import time
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional

warnings.filterwarnings("ignore", message=".*`probability` parameter was deprecated.*", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, auc, confusion_matrix, f1_score, roc_curve
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, learning_curve, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Ensure project root and c-granules are on sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
CGRAN_DIR = os.path.join(os.path.dirname(ROOT_DIR), "c-granules", "summary", "code")
if os.path.isdir(CGRAN_DIR) and CGRAN_DIR not in sys.path:
    sys.path.insert(0, CGRAN_DIR)

FOLLOWUP_DIR = os.path.join(ROOT_DIR, "ergr_revised", "ERGR_consolidated_revised", "code", "followup")
if os.path.isdir(FOLLOWUP_DIR) and FOLLOWUP_DIR not in sys.path:
    sys.path.insert(0, FOLLOWUP_DIR)

try:
    import granules as cgran
except Exception:
    cgran = None

try:
    import interactive as cgran_inter
except Exception:
    cgran_inter = None

load_dotenv(os.path.join(ROOT_DIR, ".env"))

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

DATA_DIR = os.path.join(ROOT_DIR, "DATA")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
HISTORY_FILE = os.path.join(ROOT_DIR, ".experiment_history.json")

app = FastAPI(title="Granula Web", version="1.0.0")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ─── Optional Password Gate (controlled by APP_PASSWORD in .env) ───────────
APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()
_AUTH_TOKEN = hashlib.sha256(f"granula-session:{APP_PASSWORD}".encode("utf-8")).hexdigest() if APP_PASSWORD else ""

_LOGIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Granula Web — Login</title>
  <style>
    body { margin:0; height:100vh; display:flex; align-items:center; justify-content:center;
      background:#0b1120; color:#f1f5f9; font-family:'Segoe UI',system-ui,sans-serif; }
    .box { width:min(360px,90vw); background:#111827; border:1px solid #334155; border-radius:12px;
      padding:24px; box-shadow:0 20px 50px rgba(0,0,0,0.55); display:flex; flex-direction:column; gap:12px; }
    h1 { font-size:18px; color:#38bdf8; margin:0; }
    p { font-size:12px; color:#94a3b8; margin:0; }
    input { padding:10px 12px; border-radius:8px; border:1px solid #334155; background:#1e293b; color:#f1f5f9; font-size:14px; }
    button { padding:10px; border-radius:8px; border:none; background:#6366f1; color:#fff; font-weight:600; cursor:pointer; font-size:14px; }
    button:hover { filter:brightness(1.1); }
    .err { color:#fca5a5; font-size:12px; }
  </style>
</head>
<body>
  <form class="box" method="post" action="/login">
    <h1>⬡ Granula Web</h1>
    <p>Enter access password to continue.</p>
    {ERROR}
    <input type="password" name="password" placeholder="Password" autofocus required />
    <button type="submit">Sign in</button>
  </form>
</body>
</html>"""


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if path in ("/login", "/logout", "/favicon.ico"):
        return await call_next(request)

    if APP_PASSWORD and request.cookies.get("granula_auth") != _AUTH_TOKEN:
        if path.startswith("/api/"):
            return JSONResponse(status_code=401, content={"detail": "Authentication required."})
        return RedirectResponse(url="/login", status_code=302)

    sid = request.cookies.get("granula_sid")
    new_sid = False
    if not sid:
        sid = secrets.token_urlsafe(24)
        new_sid = True
    state = _get_or_create_session(sid)
    token = _current_ws.set(state)
    try:
        response = await call_next(request)
    finally:
        _current_ws.reset(token)
    if new_sid:
        response.set_cookie("granula_sid", sid, httponly=True, samesite="lax")
    return response


@app.get("/login")
def login_page():
    if not APP_PASSWORD:
        return RedirectResponse(url="/", status_code=302)
    return HTMLResponse(_LOGIN_HTML.replace("{ERROR}", ""))


@app.post("/login")
def login_submit(password: str = Form(...)):
    if not APP_PASSWORD or password == APP_PASSWORD:
        sid = secrets.token_urlsafe(24)
        _create_fresh_session(sid)
        resp = RedirectResponse(url="/", status_code=302)
        # Session cookies (no max_age) — cleared when the browser is closed
        resp.set_cookie("granula_auth", _AUTH_TOKEN, httponly=True, samesite="lax")
        resp.set_cookie("granula_sid", sid, httponly=True, samesite="lax")
        return resp
    return HTMLResponse(_LOGIN_HTML.replace("{ERROR}", '<div class="err">Invalid password. Please try again.</div>'), status_code=401)


@app.get("/logout")
def logout(request: Request):
    sid = request.cookies.get("granula_sid")
    if sid:
        _delete_session(sid)
    resp = RedirectResponse(url="/login", status_code=302)
    resp.delete_cookie("granula_auth")
    resp.delete_cookie("granula_sid")
    return resp

# ─── In-memory Workspace State ──────────────────────────────────────────────

class WorkspaceState:
    def __init__(self):
        self.next_id: int = 1
        self.datasets: Dict[int, Dict[str, Any]] = {}
        self.logs: List[str] = []
        self.history: List[Dict[str, Any]] = self._load_history()
        self.ai_messages: List[Dict[str, Any]] = []

    def _load_history(self) -> List[Dict[str, Any]]:
        if os.path.exists(HISTORY_FILE):
            try:
                with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return data if isinstance(data, list) else []
            except Exception:
                return []
        return []

    def log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.logs.append(line)
        if len(self.logs) > 500:
            self.logs = self.logs[-500:]

    def add_history(self, entry: Dict[str, Any]):
        entry.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
        self.history.append(entry)
        try:
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(self.history[-200:], f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    @staticmethod
    def _compute_hash(df: pd.DataFrame) -> str:
        try:
            raw = df.to_csv(index=False).encode("utf-8", errors="ignore")
            return hashlib.sha256(raw).hexdigest()[:16]
        except Exception:
            return ""

    def add_dataset(self, name: str, df: pd.DataFrame, parent_id: Optional[int] = None, kind: str = "dataset") -> int:
        ds_id = self.next_id
        self.next_id += 1
        parent = self.datasets.get(parent_id) if parent_id is not None else None
        if parent:
            siblings = sum(1 for e in self.datasets.values() if e.get("parent_id") == parent_id)
            x = parent["x"] + 235
            y = parent["y"] + siblings * 112
        else:
            root_count = sum(1 for e in self.datasets.values() if e.get("parent_id") is None)
            x = 50 + (root_count % 3) * 260
            y = 50 + (root_count // 3) * 140
        clean_df = df.reset_index(drop=True)
        self.datasets[ds_id] = {
            "id": ds_id,
            "name": name,
            "df": clean_df,
            "content_hash": self._compute_hash(clean_df),
            "parent_id": parent_id,
            "kind": kind,
            "x": x,
            "y": y,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.log(f"Loaded/created dataset #{ds_id}: {name} ({df.shape[0]} rows x {df.shape[1]} cols)")
        return ds_id

    def add_model_node(self, name: str, parent_id: int, metrics: Dict[str, Any], parent_ids: Optional[List[int]] = None) -> int:
        ds_id = self.next_id
        self.next_id += 1
        all_parents = parent_ids if parent_ids else [parent_id]
        parent = self.datasets.get(parent_id)
        if parent:
            siblings = sum(1 for e in self.datasets.values() if e.get("parent_id") == parent_id)
            x = parent["x"] + 235
            y = parent["y"] + siblings * 112
        else:
            x, y = 300, 60
        self.datasets[ds_id] = {
            "id": ds_id,
            "name": name,
            "df": None,
            "parent_id": parent_id,
            "parent_ids": all_parents,
            "kind": "model",
            "metrics": metrics,
            "x": x,
            "y": y,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.log(f"Created model node #{ds_id}: {name} (parents {all_parents})")
        return ds_id

    def resolve_id(self, dataset_id: Optional[int]) -> tuple:
        if dataset_id is not None:
            if dataset_id in self.datasets:
                return dataset_id, ""
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
        ds_only = [k for k, v in self.datasets.items() if v.get("df") is not None]
        if not ds_only:
            raise HTTPException(status_code=400, detail="No datasets loaded in workspace.")
        newest = max(ds_only)
        return newest, f"default: latest dataset '{self.datasets[newest]['name']}' (ID={newest})"


_SESSION_TTL = 86400  # 24h idle cleanup
_sessions_lock = threading.Lock()
_sessions: Dict[str, WorkspaceState] = {}
_session_last_seen: Dict[str, float] = {}
_default_ws = WorkspaceState()
_current_ws: contextvars.ContextVar[WorkspaceState] = contextvars.ContextVar("current_ws", default=_default_ws)


def _prune_sessions_locked(now: float) -> None:
    stale = [sid for sid, ts in _session_last_seen.items() if now - ts > _SESSION_TTL]
    for sid in stale:
        _sessions.pop(sid, None)
        _session_last_seen.pop(sid, None)


def _create_fresh_session(sid: str) -> WorkspaceState:
    now = time.time()
    with _sessions_lock:
        _prune_sessions_locked(now)
        state = WorkspaceState()
        _sessions[sid] = state
        _session_last_seen[sid] = now
        return state


def _get_or_create_session(sid: str) -> WorkspaceState:
    now = time.time()
    with _sessions_lock:
        _prune_sessions_locked(now)
        state = _sessions.get(sid)
        if state is None:
            state = WorkspaceState()
            _sessions[sid] = state
        _session_last_seen[sid] = now
        return state


def _delete_session(sid: str) -> None:
    with _sessions_lock:
        state = _sessions.pop(sid, None)
        _session_last_seen.pop(sid, None)
    if state is not None:
        with _jobs_lock:
            for j in _jobs.values():
                if j["owner"] is state and j["status"] == "running":
                    j["cancel_event"].set()


class _SessionWorkspaceProxy:
    def __getattr__(self, name: str):
        return getattr(_current_ws.get(), name)

    def __setattr__(self, name: str, value: Any):
        setattr(_current_ws.get(), name, value)

    def __delattr__(self, name: str):
        delattr(_current_ws.get(), name)


ws = _SessionWorkspaceProxy()

# ─── Session-Isolated Background Jobs (prevents reverse-proxy 504 timeouts) ──

_JOB_TTL = 3600  # keep completed job payloads for 1h
_JOB_ORPHAN_TIMEOUT = 30.0  # auto-cancel if browser stops polling for 30s
_MAX_CONCURRENT_JOBS = 2  # protect container CPU/RAM in Coolify
_jobs_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}
_current_job_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("current_job_id", default=None)
_job_progress_range: contextvars.ContextVar[tuple] = contextvars.ContextVar("job_progress_range", default=(0.0, 100.0))


class _JobCancelled(Exception):
    """Raised cooperatively inside a worker thread when cancelled or orphaned."""


def _job_progress(pct: float, message: str) -> None:
    jid = _current_job_id.get()
    if not jid:
        return
    lo, hi = _job_progress_range.get()
    mapped = lo + (max(0.0, min(100.0, float(pct))) / 100.0) * (hi - lo)
    now = time.time()
    with _jobs_lock:
        j = _jobs.get(jid)
        if not j or j["status"] != "running":
            raise _JobCancelled("Job no longer active.")
        if j["cancel_event"].is_set():
            raise _JobCancelled("Cancelled by user.")
        if now - j.get("last_poll_at", now) > _JOB_ORPHAN_TIMEOUT:
            j["cancel_event"].set()
            raise _JobCancelled("Auto-cancelled: browser stopped polling.")
        j["progress_pct"] = max(int(j.get("progress_pct", 0)), max(0, min(99, int(round(mapped)))))
        j["progress_msg"] = message
        j["updated_at"] = now


def _prune_jobs_locked(now: float) -> None:
    stale = [jid for jid, j in _jobs.items() if j["status"] != "running" and now - j["updated_at"] > _JOB_TTL]
    for jid in stale:
        _jobs.pop(jid, None)


class JobStartReq(BaseModel):
    task: str
    payload: Dict[str, Any] = {}


@app.post("/api/jobs/start")
def start_job(req: JobStartReq):
    task = (req.task or "").strip()
    dispatch = {
        "automl-report": lambda p: automl_report(RstReq(**p)),
        "compare-all": lambda p: cgran_compare_all(CGranEnsembleReq(**p)),
        "interactivity-study": lambda p: cgran_interactivity_study(CGranEnsembleReq(**p)),
        "radius-sweep": lambda p: cgran_radius_sweep(CGranEnsembleReq(**p)),
        "cgran-ensemble": lambda p: cgran_ensemble(CGranEnsembleReq(**p)),
        "noise-test": lambda p: run_noise_test(RstReq(**p)),
    }
    if task not in dispatch:
        raise HTTPException(status_code=400, detail=f"Unknown background task: '{task}'.")

    owner_ws = _current_ws.get()
    payload = dict(req.payload or {})
    dedup_key = f"{task}:{json.dumps(payload, sort_keys=True, default=str)}"
    now = time.time()
    with _jobs_lock:
        _prune_jobs_locked(now)
        for existing in _jobs.values():
            if existing["owner"] is owner_ws and existing["status"] == "running" and existing.get("dedup_key") == dedup_key:
                existing["last_poll_at"] = now
                return {"job_id": existing["job_id"], "status": "running", "task": task, "reused": True}
        active_global = sum(1 for j in _jobs.values() if j["status"] == "running" and not j["cancel_event"].is_set())
        if active_global >= _MAX_CONCURRENT_JOBS:
            raise HTTPException(
                status_code=429,
                detail=f"Server is busy ({active_global}/{_MAX_CONCURRENT_JOBS} heavy jobs running). Please wait a moment and try again."
            )
        job_id = secrets.token_urlsafe(12)
        _jobs[job_id] = {
            "job_id": job_id,
            "task": task,
            "dedup_key": dedup_key,
            "owner": owner_ws,
            "status": "running",
            "started_at": now,
            "updated_at": now,
            "last_poll_at": now,
            "cancel_event": threading.Event(),
            "progress_pct": 2,
            "progress_msg": "Initializing task…",
            "result": None,
            "error": None,
        }

    fn = dispatch[task]

    def _worker():
        token = _current_ws.set(owner_ws)
        jtoken = _current_job_id.set(job_id)
        try:
            res = fn(payload)
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "done"
                    _jobs[job_id]["progress_pct"] = 100
                    _jobs[job_id]["progress_msg"] = "Complete"
                    _jobs[job_id]["result"] = res
                    _jobs[job_id]["updated_at"] = time.time()
        except _JobCancelled as jc:
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "cancelled"
                    _jobs[job_id]["error"] = str(jc)
                    _jobs[job_id]["updated_at"] = time.time()
        except HTTPException as he:
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "error"
                    _jobs[job_id]["error"] = str(he.detail)
                    _jobs[job_id]["updated_at"] = time.time()
        except Exception as exc:
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "error"
                    _jobs[job_id]["error"] = str(exc)
                    _jobs[job_id]["updated_at"] = time.time()
        finally:
            _current_job_id.reset(jtoken)
            _current_ws.reset(token)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return {"job_id": job_id, "status": "running", "task": task}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    owner_ws = _current_ws.get()
    with _jobs_lock:
        j = _jobs.get(job_id)
        if not j or j["owner"] is not owner_ws:
            return {"cancelled": False}
        if j["status"] == "running":
            j["cancel_event"].set()
            j["status"] = "cancelled"
            j["error"] = "Cancelled by user."
            j["updated_at"] = time.time()
            return {"cancelled": True}
        return {"cancelled": False}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    owner_ws = _current_ws.get()
    with _jobs_lock:
        j = _jobs.get(job_id)
        if not j or j["owner"] is not owner_ws:
            raise HTTPException(status_code=404, detail="Job not found.")
        j["last_poll_at"] = time.time()
        elapsed = round(time.time() - j["started_at"], 1)
        pct = int(j.get("progress_pct", 0))
        msg = j.get("progress_msg", "")
        eta_s = None
        if j["status"] == "running" and pct >= 6 and elapsed >= 1.0:
            eta_s = max(1, int(round(elapsed * (100.0 - pct) / pct)))
        status = j["status"]
        if status == "running":
            return {"job_id": job_id, "task": j["task"], "status": "running", "elapsed_s": elapsed, "progress_pct": pct, "progress_msg": msg, "eta_s": eta_s}
        if status in ("error", "cancelled"):
            return {"job_id": job_id, "task": j["task"], "status": status, "elapsed_s": elapsed, "error": j["error"]}
        return {"job_id": job_id, "task": j["task"], "status": "done", "elapsed_s": elapsed, "progress_pct": 100, "progress_msg": "Complete", "result": j["result"]}

# ─── Helpers ────────────────────────────────────────────────────────────────

def _ensure_named_columns(df: pd.DataFrame) -> pd.DataFrame:
    """If columns are missing/numeric-only (no real attribute names), name them a1, a2, ..., d."""
    if df.shape[1] == 0:
        return df
    cols = [str(c).strip() for c in df.columns]
    no_header = all(
        c == "" or c.startswith("Unnamed:") or pd.to_numeric(pd.Series([c]), errors="coerce").notna().iloc[0]
        for c in cols
    )
    if no_header:
        df.columns = [f"a{i + 1}" for i in range(df.shape[1] - 1)] + ["d"]
    return df


def parse_table_bytes(content: bytes, filename: str) -> pd.DataFrame:
    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Empty file.")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError("No data rows found.")
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".csv":
        df_csv = pd.read_csv(io.StringIO("\n".join(lines)))
        return _ensure_named_columns(df_csv)
    # Try whitespace-separated (standard Granula .dat format)
    first = lines[0]
    sep = "," if "," in first else (";" if ";" in first else r"\s+")
    try:
        df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, engine="python")
        # Detect header row if first row is mostly non-numeric strings while second row is numeric
        if len(df) > 1:
            row0_num = pd.to_numeric(df.iloc[0], errors="coerce").notna().mean()
            row1_num = pd.to_numeric(df.iloc[1], errors="coerce").notna().mean()
            if row0_num < 0.3 and row1_num > 0.7:
                df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=0, engine="python")
            else:
                df.columns = [f"a{i + 1}" for i in range(df.shape[1] - 1)] + ["d"]
        return _ensure_named_columns(df)
    except Exception as e:
        raise ValueError(f"Could not parse file '{filename}': {e}")


def prepare_xy(df: pd.DataFrame):
    if df is None:
        raise HTTPException(status_code=400, detail="Selected node is a model result, not a dataset. Please select a dataset node first.")
    if df.shape[1] < 2:
        raise ValueError("Dataset must have at least 1 feature column and 1 decision column.")
    X_df = df.iloc[:, :-1].copy()
    y_raw = df.iloc[:, -1].astype(str).values
    for c in X_df.columns:
        if not pd.api.types.is_numeric_dtype(X_df[c]):
            X_df[c] = LabelEncoder().fit_transform(X_df[c].astype(str))
    X = X_df.fillna(X_df.median(numeric_only=True)).fillna(0).values.astype(float)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le, list(X_df.columns)


def get_classifier(clf_name: str):
    name = (clf_name or "random forest").strip().lower()
    mapping = {
        "random forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "rf": RandomForestClassifier(n_estimators=100, random_state=42),
        "extra trees": ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=42),
        "extratrees": ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=42),
        "et": ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=42),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)),
        "lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)),
        "svm": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "decision tree": DecisionTreeClassifier(random_state=42),
        "dt": DecisionTreeClassifier(random_state=42),
        "gradient boosting": GradientBoostingClassifier(random_state=42),
        "gb": GradientBoostingClassifier(random_state=42),
        "naive bayes": GaussianNB(),
        "nb": GaussianNB(),
    }
    eps_aliases = {
        "eps-811": ("811", 0.15, "EPS-811"),
        "811": ("811", 0.15, "EPS-811"),
        "eps-813": ("813", 0.17, "EPS-813"),
        "813": ("813", 0.17, "EPS-813"),
        "eps-815": ("815", 0.30, "EPS-815"),
        "815": ("815", 0.30, "EPS-815"),
        "eps-904": ("904", 0.15, "EPS-904"),
        "904": ("904", 0.15, "EPS-904"),
        "eps-9v-dist": ("9v-dist", 0.40, "EPS-9v-dist"),
        "9v-dist": ("9v-dist", 0.40, "EPS-9v-dist"),
        "eps-8v-fisher": ("8v-fisher", None, "EPS-8v-fisher"),
        "8v-fisher": ("8v-fisher", None, "EPS-8v-fisher"),
    }
    if name in eps_aliases:
        from web.epsilon_classifiers import EpsilonWeightedClassifier
        var, d_eps, label = eps_aliases[name]
        return label, EpsilonWeightedClassifier(variant=var, eps=d_eps)
    return name, mapping.get(name, RandomForestClassifier(n_estimators=100, random_state=42))


_plot_lock = threading.Lock()


def fig_to_base64(fig, facecolor: str = "#ffffff") -> str:
    buf = io.BytesIO()
    with _plot_lock:
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=facecolor)
        plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def style_dark_ax(ax, fig):
    """Academic light publication-ready plot style matching ERGR_revised.tex palette."""
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")
    ax.tick_params(colors="#334155", labelsize=8)
    ax.xaxis.label.set_color("#183848")
    ax.yaxis.label.set_color("#183848")
    ax.title.set_color("#183848")
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")


def serialize_ds_summary(entry: Dict[str, Any]) -> Dict[str, Any]:
    df: Optional[pd.DataFrame] = entry.get("df")
    if df is None:
        return {
            "id": entry["id"],
            "name": entry["name"],
            "rows": 0,
            "cols": 0,
            "features": 0,
            "classes": 0,
            "parent_id": entry["parent_id"],
            "parent_ids": entry.get("parent_ids") or ([entry["parent_id"]] if entry.get("parent_id") else []),
            "kind": entry["kind"],
            "metrics": entry.get("metrics"),
            "x": entry["x"],
            "y": entry["y"],
            "created_at": entry["created_at"],
        }
    dec_col = df.columns[-1]
    return {
        "id": entry["id"],
        "name": entry["name"],
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "features": int(df.shape[1] - 1),
        "classes": int(df[dec_col].nunique()) if df.shape[1] >= 1 else 0,
        "content_hash": entry.get("content_hash", ""),
        "parent_id": entry["parent_id"],
        "kind": entry["kind"],
        "metrics": entry.get("metrics"),
        "x": entry["x"],
        "y": entry["y"],
        "created_at": entry["created_at"],
    }


# ─── Request Models ─────────────────────────────────────────────────────────

class LoadFileReq(BaseModel):
    filename: str

class RenameReq(BaseModel):
    name: str

class PositionReq(BaseModel):
    x: float
    y: float

class SplitReq(BaseModel):
    test_size: float = 0.3

class SampleReq(BaseModel):
    fraction: Optional[float] = 0.5
    count: Optional[int] = None
    stratified: bool = True
    random_state: int = 42

class SelectAttrsReq(BaseModel):
    columns: List[str]
    decision_col: Optional[str] = None

class FilterReq(BaseModel):
    class_value: str

class MergeReq(BaseModel):
    dataset_id_1: int
    dataset_id_2: int

class PreprocessReq(BaseModel):
    method: str = "minmax"
    bins: int = 5

class OutliersReq(BaseModel):
    contamination: float = 0.05

class GranulateReq(BaseModel):
    gran_type: str = "standard"
    radius: float = 0.5
    bins: int = 5

class CGranReq(BaseModel):
    dataset_id: Optional[int] = None
    mode: str = "I-GUARD"
    radius: float = 0.7
    seed: int = 42
    shared: bool = False

class CGranEnsembleReq(BaseModel):
    train_dataset_id: Optional[int] = None
    test_dataset_id: Optional[int] = None
    mode: str = "I-GUARD"
    radius: float = 0.7
    n_seeds: int = 50
    memory: bool = True
    csg_variant: str = "CSG"

class TrainTestReq(BaseModel):
    dataset_id: Optional[int] = None
    clf_name: str = "random forest"
    test_size: float = 0.3

class CrossValReq(BaseModel):
    dataset_id: Optional[int] = None
    clf_name: str = "random forest"
    k: int = 5

class LooReq(BaseModel):
    dataset_id: Optional[int] = None
    clf_name: str = "random forest"
    sample_size: Optional[int] = None
    random_state: int = 42

class BenchmarkReq(BaseModel):
    dataset_id: Optional[int] = None
    test_size: float = 0.3

class ClassifyPairReq(BaseModel):
    train_dataset_id: int
    test_dataset_id: int
    clf_name: str = "random forest"

class WhatIfReq(BaseModel):
    dataset_id: Optional[int] = None
    clf_name: str = "random forest"
    values: Optional[Dict[str, float]] = None

class RstReq(BaseModel):
    dataset_id: Optional[int] = None

class DecisionRulesReq(BaseModel):
    dataset_id: Optional[int] = None
    method: str = "lem2"
    bins: int = 5
    max_len: int = 4
    max_rules: int = 1000
    timeout_s: float = 8.0

class ClassifyWithRulesReq(BaseModel):
    rules_node_id: int
    test_dataset_id: int

class ChatReq(BaseModel):
    message: str


# ─── Routes: Static & General ───────────────────────────────────────────────

@app.get("/")
def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


def _is_metadata_file(filename: str) -> bool:
    low = filename.lower()
    return (
        low.endswith("-type.txt")
        or low.endswith("_type.txt")
        or low.endswith("_info.txt")
        or low.endswith("_info_description.txt")
        or low.endswith("_opis.txt")
        or low.endswith("-opis.txt")
        or low.endswith("_desc.txt")
        or low.endswith("-desc.txt")
        or low.startswith("sample_")
    )


def _find_metadata_for(filename: str) -> str:
    base = os.path.splitext(os.path.basename(filename))[0]
    candidates = [
        f"{base}-type.txt",
        f"{base}_type.txt",
        f"{base}_info.txt",
        f"{base}_info_description.txt",
        f"{base}_opis.txt",
        f"{base}-opis.txt",
        f"{base}_desc.txt",
        f"{base}-desc.txt",
    ]
    parts = []
    for cand in candidates:
        p = os.path.join(DATA_DIR, cand)
        if os.path.isfile(p):
            try:
                txt = open(p, "r", encoding="utf-8", errors="replace").read().strip()
                if txt:
                    parts.append(f"[{cand}]\n{txt}")
            except Exception:
                pass
    return "\n\n".join(parts)


@app.get("/api/data-files")
def list_data_files():
    if not os.path.isdir(DATA_DIR):
        return {"files": []}
    files = sorted(
        f for f in os.listdir(DATA_DIR)
        if os.path.isfile(os.path.join(DATA_DIR, f))
        and f.lower().endswith((".dat", ".csv", ".txt"))
        and not _is_metadata_file(f)
    )
    return {"files": files}


@app.get("/api/logs")
def get_logs(last_n: int = Query(100, ge=1, le=500)):
    return {"logs": ws.logs[-last_n:]}


@app.get("/api/history")
def get_history():
    return {"history": ws.history[-100:]}


# ─── Routes: Datasets & Workspace ───────────────────────────────────────────

@app.get("/api/datasets")
def list_datasets():
    return {"datasets": [serialize_ds_summary(e) for e in ws.datasets.values()]}


@app.post("/api/datasets/load")
def load_dataset(req: LoadFileReq):
    fname = os.path.basename(req.filename)
    if _is_metadata_file(fname):
        raise HTTPException(status_code=400, detail=f"'{fname}' is a metadata/type file, not a dataset.")
    path = os.path.join(DATA_DIR, fname)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"File '{req.filename}' not found in DATA/.")
    with open(path, "rb") as f:
        df = parse_table_bytes(f.read(), req.filename)
    ds_id = ws.add_dataset(req.filename, df)
    meta = _find_metadata_for(fname)
    if meta:
        ws.datasets[ds_id]["meta_info"] = meta
        ws.log(f"Attached metadata/type info to dataset #{ds_id}: {fname}")
    return serialize_ds_summary(ws.datasets[ds_id])


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    content = await file.read()
    try:
        df = parse_table_bytes(content, file.filename or "upload.csv")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    ds_id = ws.add_dataset(file.filename or "upload.csv", df)
    return serialize_ds_summary(ws.datasets[ds_id])


@app.get("/api/datasets/{ds_id}")
def get_dataset(ds_id: int, limit: int = Query(100, ge=1, le=500)):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df: pd.DataFrame = entry["df"]
    num_df = df.select_dtypes(include=[np.number])
    stats = {}
    if not num_df.empty:
        desc = num_df.describe().T.round(4)
        stats = desc[["mean", "std", "min", "50%", "max"]].to_dict(orient="index")
    dec_col = df.columns[-1]
    class_counts = df[dec_col].astype(str).value_counts().to_dict()
    return {
        **serialize_ds_summary(entry),
        "columns": [str(c) for c in df.columns],
        "preview": df.head(limit).fillna("").astype(str).to_dict(orient="records"),
        "stats": stats,
        "class_counts": class_counts,
        "meta_info": entry.get("meta_info", ""),
    }


@app.delete("/api/datasets/{ds_id}")
def delete_dataset(ds_id: int):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    name = ws.datasets.pop(ds_id)["name"]
    ws.log(f"Deleted dataset #{ds_id}: {name}")
    return {"deleted": ds_id}


@app.post("/api/datasets/{ds_id}/rename")
def rename_dataset(ds_id: int, req: RenameReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    ws.datasets[ds_id]["name"] = req.name.strip() or ws.datasets[ds_id]["name"]
    return serialize_ds_summary(ws.datasets[ds_id])


@app.post("/api/datasets/{ds_id}/position")
def update_position(ds_id: int, req: PositionReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    ws.datasets[ds_id]["x"] = max(0, int(req.x))
    ws.datasets[ds_id]["y"] = max(0, int(req.y))
    return {"id": ds_id, "x": ws.datasets[ds_id]["x"], "y": ws.datasets[ds_id]["y"]}


@app.get("/api/datasets/{ds_id}/export")
def export_dataset(ds_id: int):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    csv_bytes = entry["df"].to_csv(index=False).encode("utf-8")
    fname = f"{os.path.splitext(entry['name'])[0]}.csv"
    return Response(content=csv_bytes, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.post("/api/datasets/{ds_id}/split")
def split_dataset(ds_id: int, req: SplitReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df = entry["df"]
    train_df, test_df = train_test_split(df, test_size=req.test_size, random_state=42)
    base = os.path.splitext(entry["name"])[0]
    tr_id = ws.add_dataset(f"{base}_train", train_df, parent_id=ds_id, kind="split")
    te_id = ws.add_dataset(f"{base}_test", test_df, parent_id=ds_id, kind="split")
    return {"train": serialize_ds_summary(ws.datasets[tr_id]), "test": serialize_ds_summary(ws.datasets[te_id])}


@app.post("/api/datasets/{ds_id}/sample")
def sample_dataset(ds_id: int, req: SampleReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df = entry["df"]
    total = len(df)
    if total == 0:
        raise HTTPException(status_code=400, detail="Dataset is empty.")
    if req.count is not None:
        n_target = max(1, min(int(req.count), total))
        label = f"{n_target}rows"
    else:
        frac = max(0.01, min(1.0, float(req.fraction or 0.5)))
        n_target = max(1, min(int(round(total * frac)), total))
        label = f"{int(round(frac * 100))}p"
    if n_target == total:
        sampled = df.sample(frac=1.0, random_state=req.random_state).reset_index(drop=True)
    else:
        y_col = df.iloc[:, -1].astype(str)
        vc = y_col.value_counts()
        can_strat = bool(req.stratified) and len(vc) > 1 and int(vc.min()) >= 2 and n_target >= len(vc)
        if can_strat:
            idx, _ = train_test_split(
                np.arange(total), train_size=n_target, stratify=y_col.values, random_state=req.random_state
            )
            sampled = df.iloc[np.sort(idx)].reset_index(drop=True)
        else:
            sampled = df.sample(n=n_target, random_state=req.random_state).reset_index(drop=True)
    new_id = ws.add_dataset(f"{entry['name']}_sample_{label}", sampled, parent_id=ds_id, kind="derived")
    ws.log(f"Sampled {n_target}/{total} rows from #{ds_id} {entry['name']} -> #{new_id}")
    return serialize_ds_summary(ws.datasets[new_id])


@app.post("/api/datasets/{ds_id}/select-attributes")
def select_attributes(ds_id: int, req: SelectAttrsReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df = entry["df"]
    if df is None:
        raise HTTPException(status_code=400, detail="Selected node does not contain a dataset.")
    existing = [str(c) for c in df.columns]
    col_map = {str(c): c for c in df.columns}
    chosen: List[str] = []
    seen = set()
    for c in req.columns:
        cs = str(c)
        if cs in col_map and cs not in seen:
            chosen.append(cs)
            seen.add(cs)
    if req.decision_col is not None:
        ds_col = str(req.decision_col)
        if ds_col not in col_map:
            raise HTTPException(status_code=400, detail=f"Decision column '{ds_col}' not found.")
        chosen = [c for c in chosen if c != ds_col] + [ds_col]
    if len(chosen) < 2:
        raise HTTPException(status_code=400, detail="Select at least 1 conditional attribute and 1 decision attribute.")
    sub_df = df[[col_map[c] for c in chosen]].copy()
    new_id = ws.add_dataset(f"{entry['name']}_attrs_{len(chosen)-1}+d", sub_df, parent_id=ds_id, kind="derived")
    ws.datasets[new_id]["selected_columns"] = chosen
    ws.datasets[new_id]["decision_col"] = chosen[-1]
    ws.log(f"Selected/reordered {len(chosen)} columns (decision='{chosen[-1]}') from #{ds_id} -> #{new_id}")
    return serialize_ds_summary(ws.datasets[new_id])


@app.post("/api/datasets/{ds_id}/dedup")
def dedup_dataset(ds_id: int):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    clean = entry["df"].drop_duplicates()
    removed = len(entry["df"]) - len(clean)
    new_id = ws.add_dataset(f"{entry['name']}_dedup", clean, parent_id=ds_id, kind="derived")
    return {"removed_duplicates": int(removed), "dataset": serialize_ds_summary(ws.datasets[new_id])}


@app.post("/api/datasets/{ds_id}/filter")
def filter_dataset(ds_id: int, req: FilterReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df = entry["df"]
    filtered = df[df.iloc[:, -1].astype(str) == req.class_value]
    new_id = ws.add_dataset(f"{entry['name']}_cls_{req.class_value}", filtered, parent_id=ds_id, kind="derived")
    return serialize_ds_summary(ws.datasets[new_id])


@app.post("/api/datasets/{ds_id}/balance")
def balance_dataset(ds_id: int):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df = entry["df"]
    dec_col = df.columns[-1]
    counts = df[dec_col].value_counts()
    max_n = int(counts.max())
    parts = [df[df[dec_col] == cls].sample(n=max_n, replace=True, random_state=42) for cls in counts.index]
    balanced = pd.concat(parts, ignore_index=True)
    new_id = ws.add_dataset(f"{entry['name']}_balanced", balanced, parent_id=ds_id, kind="derived")
    return serialize_ds_summary(ws.datasets[new_id])


@app.post("/api/datasets/merge")
def merge_datasets(req: MergeReq):
    if req.dataset_id_1 not in ws.datasets or req.dataset_id_2 not in ws.datasets:
        raise HTTPException(status_code=404, detail="One or both datasets not found.")
    e1, e2 = ws.datasets[req.dataset_id_1], ws.datasets[req.dataset_id_2]
    merged = pd.concat([e1["df"], e2["df"]], ignore_index=True)
    new_id = ws.add_dataset(f"merged_{e1['id']}_{e2['id']}", merged, parent_id=e1["id"], kind="derived")
    return serialize_ds_summary(ws.datasets[new_id])


@app.post("/api/datasets/{ds_id}/preprocess")
def preprocess_dataset(ds_id: int, req: PreprocessReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df = entry["df"].copy()
    X_df = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").fillna(0)
    y_col = df.iloc[:, -1]
    method = req.method.lower()
    prep_meta = None
    if method == "minmax":
        scaler = MinMaxScaler().fit(X_df)
        X_new = pd.DataFrame(scaler.transform(X_df), columns=X_df.columns)
        prep_meta = {"method": "minmax", "scaler": scaler, "columns": list(X_df.columns), "source_name": f"{entry['name']}_minmax"}
    elif method == "zscore":
        scaler = StandardScaler().fit(X_df)
        X_new = pd.DataFrame(scaler.transform(X_df), columns=X_df.columns)
        prep_meta = {"method": "zscore", "scaler": scaler, "columns": list(X_df.columns), "source_name": f"{entry['name']}_zscore"}
    elif method == "discretize":
        bins = max(2, min(20, req.bins))
        X_new = pd.DataFrame(index=X_df.index)
        edges_map = {}
        for c in X_df.columns:
            vals, edges = pd.cut(X_df[c], bins=bins, labels=False, retbins=True, duplicates="drop")
            X_new[c] = vals.fillna(0).astype(int)
            # Extend outer edges to -inf/+inf so out-of-range test values map cleanly
            if len(edges) >= 2:
                edges = np.array(edges, dtype=float)
                edges[0] = -np.inf
                edges[-1] = np.inf
            edges_map[c] = edges
        prep_meta = {"method": "discretize", "bin_edges": edges_map, "columns": list(X_df.columns), "bins": bins, "source_name": f"{entry['name']}_discretize"}
    else:
        raise HTTPException(status_code=400, detail="method must be 'minmax', 'zscore', or 'discretize'")
    X_new[df.columns[-1]] = y_col.values
    new_id = ws.add_dataset(f"{entry['name']}_{method}", X_new, parent_id=ds_id, kind="preprocessed")
    ws.datasets[new_id]["prep_pipeline"] = prep_meta
    return serialize_ds_summary(ws.datasets[new_id])


@app.post("/api/datasets/{ds_id}/outliers")
def remove_outliers(ds_id: int, req: OutliersReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    X, _, _, _ = prepare_xy(entry["df"])
    cont = max(0.01, min(0.5, req.contamination))
    preds = IsolationForest(contamination=cont, random_state=42).fit_predict(X)
    clean_df = entry["df"].iloc[preds == 1].reset_index(drop=True)
    removed = int((preds == -1).sum())
    new_id = ws.add_dataset(f"{entry['name']}_clean", clean_df, parent_id=ds_id, kind="preprocessed")
    return {"removed_outliers": removed, "dataset": serialize_ds_summary(ws.datasets[new_id])}


@app.post("/api/datasets/{ds_id}/granulate")
def granulate_dataset(ds_id: int, req: GranulateReq):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df = entry["df"].copy()
    feat_cols = list(df.columns[:-1])
    dec_col = df.columns[-1]
    X_df = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    y_col = df[dec_col].values
    bins = max(2, min(15, req.bins))

    # Assign each row to a discrete granule key, then aggregate each granule
    # using the MEAN of its original continuous feature values (centroid) so
    # the granulated training set stays in the SAME scale/units as test data.
    bin_keys = pd.DataFrame(index=X_df.index)
    for c in feat_cols:
        bin_keys[c] = pd.cut(X_df[c], bins=bins, labels=False, duplicates="drop").fillna(0).astype(int)

    work = X_df.copy()
    work[dec_col] = y_col
    group_cols = [f"__g_{i}" for i in range(len(feat_cols))]
    for gc, c in zip(group_cols, feat_cols):
        work[gc] = bin_keys[c].values

    if req.gran_type == "cd":
        agg_dict = {c: "mean" for c in feat_cols}
        res_df = work.groupby(group_cols + [dec_col], as_index=False).agg(agg_dict)
        res_df = res_df[feat_cols + [dec_col]]
    else:
        agg_dict = {c: "mean" for c in feat_cols}
        agg_dict[dec_col] = lambda s: s.value_counts().index[0]
        res_df = work.groupby(group_cols, as_index=False).agg(agg_dict)
        res_df = res_df[feat_cols + [dec_col]]

    new_id = ws.add_dataset(f"{entry['name']}_gran_{req.gran_type}", res_df, parent_id=ds_id, kind="granulated")
    return {
        "original_rows": int(len(df)),
        "granulated_rows": int(len(res_df)),
        "reduction_pct": round(100.0 * (1 - len(res_df) / max(1, len(df))), 2),
        "dataset": serialize_ds_summary(ws.datasets[new_id]),
    }


@app.post("/api/cgran/granulate")
def cgran_granulate(req: CGranReq):
    if cgran is None:
        raise HTTPException(status_code=500, detail="c-granules module not available.")
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    df = entry["df"]
    feat_cols = list(df.columns[:-1])
    dec_col = df.columns[-1]
    X, y, le, _ = prepare_xy(df)
    k = int(len(le.classes_))
    X_sc, _ = cgran.scale(X, X)
    env = cgran.Environment(X_sc, y, k)
    mode = req.mode.upper()
    valid_modes = ("STD", "CD", "HOM", "I-NOV", "I-REL", "I-GUARD", "I-ADAPT", "I-CM", "I-LISTEN")
    if mode not in valid_modes:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
    r_val = req.radius if mode in ("STD", "CD") else None
    if mode in ("I-ADAPT", "I-CM", "I-LISTEN") and cgran_inter is not None:
        ienv = cgran_inter.Interactive(X_sc, y, k)
        refl = ienv.reflect_new(mode, seed=req.seed, shared=req.shared, trace=True)
    else:
        import inspect
        if "shared" in inspect.signature(env.reflect).parameters:
            refl = env.reflect(mode, seed=req.seed, r=r_val, trace=True, shared=req.shared)
        else:
            refl = env.reflect(mode, seed=req.seed, r=r_val, trace=True)

    # Map prototypes back to original feature scale
    lo = X.min(axis=0)
    span = X.max(axis=0) - lo
    z_orig = refl.z * np.where(span > 0, span, 1.0) + lo
    res_df = pd.DataFrame(z_orig, columns=feat_cols)
    res_df[dec_col] = [str(le.classes_[int(i)]) for i in refl.labels]
    new_id = ws.add_dataset(f"{entry['name']}_cgran_{mode}", res_df, parent_id=ds_id, kind="granulated")

    # Coverage trace plot (supports both granules.py and interactive.py event schemas)
    steps = []
    cov = []
    cum_fresh = 0
    for idx_e, e in enumerate(refl.events, 1):
        steps.append(e.get("step", idx_e))
        if "covered" in e:
            cov.append(100.0 * e["covered"] / max(1, len(X)))
        else:
            cum_fresh += len(e.get("fresh", []))
            cov.append(100.0 * min(len(X), cum_fresh) / max(1, len(X)))
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    style_dark_ax(ax, fig)
    ax.plot(steps, cov, color="#38bdf8", linewidth=2)
    ax.fill_between(steps, cov, color="#38bdf8", alpha=0.15)
    ax.set_xlabel("Granule step")
    ax.set_ylabel("Universe covered (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")
    ax.set_title(f"c-Granules {mode} Coverage Trace — {entry['name']}")

    m = {kk: (round(float(vv), 4) if isinstance(vv, (int, float, np.floating, np.integer)) else vv) for kk, vv in refl.measures.items()}
    return {
        "mode": mode,
        "dataset": serialize_ds_summary(ws.datasets[new_id]),
        "measures": m,
        "plot_png": fig_to_base64(fig),
        "note": note,
    }


@app.post("/api/cgran/ensemble")
def cgran_ensemble(req: CGranEnsembleReq):
    if cgran is None:
        raise HTTPException(status_code=500, detail="c-granules module not available.")
    if req.train_dataset_id is not None and req.test_dataset_id is not None:
        if req.train_dataset_id not in ws.datasets or req.test_dataset_id not in ws.datasets:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        tr_entry = ws.datasets[req.train_dataset_id]
        te_entry = ws.datasets[req.test_dataset_id]
        X_tr, y_tr, le, _ = prepare_xy(tr_entry["df"])
        X_te, y_te_raw, _, _ = prepare_xy(te_entry["df"])
        min_c = min(X_tr.shape[1], X_te.shape[1])
        X_tr, X_te = X_tr[:, :min_c], X_te[:, :min_c]
        try:
            y_te = le.transform(te_entry["df"].iloc[:, -1].astype(str).values)
        except Exception:
            y_te = y_te_raw
        parents = [req.train_dataset_id, req.test_dataset_id]
        parent_primary = req.test_dataset_id
        ds_label = f"{tr_entry['name']} → {te_entry['name']}"
    else:
        ds_id, _ = ws.resolve_id(req.train_dataset_id or req.test_dataset_id)
        entry = ws.datasets[ds_id]
        X, y, le, _ = prepare_xy(entry["df"])
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
        parents = [ds_id]
        parent_primary = ds_id
        ds_label = f"{entry['name']} (70/30 split)"

    mode = req.mode.upper()
    valid_modes = ("STD", "CD", "HOM", "I-NOV", "I-REL", "I-GUARD", "I-ADAPT", "I-CM", "I-LISTEN")
    if mode not in valid_modes:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
    n_seeds = max(2, min(50, int(req.n_seeds)))
    seeds = [42 + i * 17 for i in range(n_seeds)]
    r_val = req.radius if mode in ("STD", "CD") else None
    csg_var = (req.csg_variant or "CSG").upper()
    use_mem = req.memory or (csg_var == "CSG-M")
    use_bal = (csg_var == "CSG-B")
    use_eps = (csg_var == "CSG-EPS")

    X_tr_sc, X_te_sc = cgran.scale(X_tr, X_te)
    k = int(len(le.classes_))
    if mode in ("I-ADAPT", "I-CM", "I-LISTEN") and cgran_inter is not None:
        env = cgran_inter.Interactive(X_tr_sc, y_tr, k)
    else:
        env = cgran.Environment(X_tr_sc, y_tr, k)

    if use_bal or use_eps or mode in ("I-ADAPT", "I-CM", "I-LISTEN"):
        base_l, tr_l, holder, refl_measures = [], [], [], []
        t0 = time.time()
        for sd in seeds:
            if mode in ("I-ADAPT", "I-CM", "I-LISTEN") and cgran_inter is not None:
                R = env.reflect_new(mode, sd, shared=True)
            else:
                R = env.reflect(mode, sd, r=r_val)
            refl_measures.append(R.measures)
            if use_eps:
                s_te = (np.abs(X_te_sc[:, None, :] - R.z[None, :, :]) <= np.float32(cgran.EPS)).mean(axis=2)
                idx_te = np.argsort(-s_te, axis=1, kind="stable")[:, :min(9, len(R.z))]
                w_te = np.take_along_axis(s_te, idx_te, axis=1) + 1e-6
                te_nei = (idx_te, w_te)
                s_tr = (np.abs(env.x[:, None, :] - R.z[None, :, :]) <= np.float32(cgran.EPS)).mean(axis=2)
                idx_tr = np.argsort(-s_tr, axis=1, kind="stable")[:, :min(9, len(R.z))]
                w_tr = np.take_along_axis(s_tr, idx_tr, axis=1) + 1e-6
                tr_nei = (idx_tr, w_tr)
            else:
                te_nei = cgran.neighbors(X_te_sc, R, use_mem)
                tr_nei = cgran.neighbors(env.x, R, use_mem)
            sup_fn = cgran_inter.balanced_support if (use_bal and cgran_inter is not None) else cgran.supports
            base_l.append(sup_fn(te_nei, R.labels, k))
            tr_l.append(sup_fn(tr_nei, R.labels, k))
            holder.append((R, te_nei))
        P = np.asarray(base_l); trP = np.asarray(tr_l)
        h = trP.argmax(2); total = cgran.vote(h, k); sumprob = trP.sum(0)
        sup_fn = cgran_inter.balanced_support if (use_bal and cgran_inter is not None) else cgran.supports
        meta = np.asarray([
            sup_fn(nei, cgran.choose(total - (h[j, :, None] == np.arange(k)), sumprob - trP[j])[R.centers], k).argmax(1)
            for j, (R, nei) in enumerate(holder)
        ])
        res = cgran.aggregate(P, meta)
        timings = {"total_s": time.time() - t0}
    else:
        P, meta, res, refl_measures, timings = cgran.committee(env, X_te_sc, mode, use_mem, seeds, r=r_val)

    # Individual committee member accuracies
    member_accs = [round(float(accuracy_score(y_te, P[i].argmax(1))), 4) for i in range(len(seeds))]
    rules = []
    for rname, preds in res.items():
        rules.append({
            "rule": rname,
            "accuracy": round(float(accuracy_score(y_te, preds)), 4),
            "f1_weighted": round(float(f1_score(y_te, preds, average="weighted", zero_division=0)), 4),
        })
    rules.sort(key=lambda x: x["accuracy"], reverse=True)
    best_rule = rules[0]
    cm = confusion_matrix(y_te, res[best_rule["rule"]]).tolist()

    # Plot: individual members (or summary min/mean/max when >15 seeds) vs ensemble rules
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    style_dark_ax(ax, fig)
    if len(seeds) <= 15:
        labels = [f"M{i+1}" for i in range(len(seeds))] + [r["rule"] for r in rules]
        vals = member_accs + [r["accuracy"] for r in rules]
        cols_bar = ["#64748b"] * len(seeds) + ["#38bdf8", "#22c55e", "#c084fc", "#f59e0b"][:len(rules)]
    else:
        labels = ["Min (M)", "Mean (M)", "Max (M)"] + [r["rule"] for r in rules]
        vals = [min(member_accs), float(np.mean(member_accs)), max(member_accs)] + [r["accuracy"] for r in rules]
        cols_bar = ["#64748b", "#94a3b8", "#cbd5e1"] + ["#38bdf8", "#22c55e", "#c084fc", "#f59e0b"][:len(rules)]
    bars = ax.bar(labels, vals, color=cols_bar)
    lo, hi = min(vals), max(vals)
    margin = max(0.03, (hi - lo) * 0.25)
    ax.set_ylim(max(0.0, lo - margin), min(1.03, hi + margin))
    ax.axhline(float(np.mean(member_accs)), color="#94a3b8", linestyle="--", linewidth=1, label=f"Mean member ({np.mean(member_accs)*100:.1f}%)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v*100:.1f}%", ha="center", va="bottom", color="#183848", fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.grid(True, axis="y", linestyle="--", alpha=0.25, color="#64748b")
    ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8)
    ax.set_title(f"ERGR Ensemble ({mode}, {n_seeds} seeds, mem={req.memory}) — {ds_label}")
    plot_png = fig_to_base64(fig)

    avg_measures = {
        "n_proto": round(float(np.mean([m["n_proto"] for m in refl_measures])), 1),
        "reduction": round(float(np.mean([m["reduction"] for m in refl_measures])), 4),
        "purity": round(float(np.mean([m["purity"] for m in refl_measures])), 4),
        "overlap": round(float(np.mean([m["overlap"] for m in refl_measures])), 4),
        "expanded": round(float(np.mean([m["expanded"] for m in refl_measures])), 4),
        "repaired": round(float(np.mean([m["repaired"] for m in refl_measures])), 4),
        "mean_radius": round(float(np.mean([m["mean_radius"] for m in refl_measures])), 4),
    }

    # Iteration-by-iteration cumulative committee accuracy (t = 1..n_seeds) for ALL 4 rules
    iter_history = []
    for t in range(1, len(seeds) + 1):
        p_sub = P[:t]
        m_sub = meta[:t]
        mean_t = p_sub.mean(0)
        avg_t = round(float(accuracy_score(y_te, mean_t.argmax(1))), 4)
        obs_t = cgran.vote(p_sub.argmax(2), p_sub.shape[2])
        pl_t = round(float(accuracy_score(y_te, cgran.choose(obs_t, mean_t))), 4)
        poss_t = p_sub / np.maximum(p_sub.max(2, keepdims=True), 1e-12)
        poss_s_t = round(float(accuracy_score(y_te, cgran.choose(poss_t.sum(0), mean_t))), 4)
        pred_meta_t = cgran.vote(m_sub, p_sub.shape[2])
        spa_t = round(float(accuracy_score(y_te, cgran.choose(2 * obs_t - pred_meta_t, obs_t, mean_t))), 4)
        iter_history.append({"iter": t, "member": member_accs[t - 1], "AVG": avg_t, "PL": pl_t, "POSS_S": poss_s_t, "SPA": spa_t})

    fig_it, ax_it = plt.subplots(figsize=(8.4, 3.9))
    style_dark_ax(ax_it, fig_it)
    xs = [h["iter"] for h in iter_history]
    me = max(1, len(xs) // 10)
    ax_it.plot(xs, [h["member"] for h in iter_history], "o:", markevery=me, markersize=4.5, markerfacecolor="none", markeredgecolor="#64748b", markeredgewidth=0.9, linewidth=0.9, color="#64748b", alpha=0.75, label="Member (Mt)")
    ax_it.plot(xs, [h["AVG"] for h in iter_history], "s-", markevery=me, markersize=4.8, markerfacecolor="none", markeredgecolor="#38bdf8", markeredgewidth=1.1, linewidth=1.2, color="#38bdf8", label="AVG")
    ax_it.plot(xs, [h["PL"] for h in iter_history], "^-", markevery=me, markersize=5.0, markerfacecolor="none", markeredgecolor="#22c55e", markeredgewidth=1.1, linewidth=1.2, color="#22c55e", label="PL (majority)")
    ax_it.plot(xs, [h["POSS_S"] for h in iter_history], "D-", markevery=me, markersize=4.6, markerfacecolor="none", markeredgecolor="#c084fc", markeredgewidth=1.1, linewidth=1.2, color="#c084fc", label="POSS-S")
    ax_it.plot(xs, [h["SPA"] for h in iter_history], "v-", markevery=me, markersize=5.0, markerfacecolor="none", markeredgecolor="#f59e0b", markeredgewidth=1.1, linewidth=1.2, color="#f59e0b", label="SPA")
    all_it = [h[k] for h in iter_history for k in ("member", "AVG", "PL", "POSS_S", "SPA")]
    lo_it, hi_it = min(all_it), max(all_it)
    m_it = max(0.02, (hi_it - lo_it) * 0.2)
    ax_it.set_ylim(max(0.0, lo_it - m_it), min(1.03, hi_it + m_it))
    step_x = max(1, len(xs) // 10)
    ax_it.set_xticks(xs[::step_x] if len(xs) > 15 else xs)
    ax_it.set_xlabel("Committee iteration (number of granule reflections)")
    ax_it.set_ylabel("Accuracy")
    ax_it.grid(True, linestyle="--", alpha=0.25, color="#64748b")
    ax_it.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax_it.set_title(f"Iteration-by-Iteration Committee Effect ({mode}) — {ds_label}")
    iter_plot_png = fig_to_base64(fig_it)

    result = {
        "dataset": ds_label,
        "classifier": f"ERGR-{mode} ({best_rule['rule']})",
        "mode": mode,
        "n_seeds": n_seeds,
        "memory": req.memory,
        "accuracy": best_rule["accuracy"],
        "f1_weighted": best_rule["f1_weighted"],
        "best_rule": best_rule["rule"],
        "rules": rules,
        "member_accuracies": member_accs,
        "iteration_history": iter_history,
        "avg_measures": avg_measures,
        "timings_ms": round(timings["total_s"] * 1000, 1),
        "confusion_matrix": cm,
        "classes": [str(c) for c in le.classes_],
        "plot_png": plot_png,
        "iter_plot_png": iter_plot_png,
    }
    ws.add_model_node(f"ERGR-{mode} ({best_rule['rule']})", parent_primary, result, parent_ids=parents)
    ws.add_history({"action": "cgran_ensemble", "dataset": ds_label, "mode": mode, "best_rule": best_rule["rule"], "accuracy": best_rule["accuracy"]})
    return result


def _full_data_baseline(X_tr_sc, y_tr, X_te_sc, y_te, k: int):
    """Apples-to-apples baseline using c-granules similarity k-NN on full ungranulated training data."""
    from sklearn.metrics import balanced_accuracy_score
    s = cgran.similarity(X_te_sc, X_tr_sc, None)
    idx = np.argsort(-s, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
    w = np.take_along_axis(s, idx, axis=1) ** 2 + 1e-6
    probs = ((y_tr[idx][:, :, None] == np.arange(k)[None, None, :]) * w[:, :, None]).sum(1)
    preds = probs.argmax(1)
    return float(accuracy_score(y_te, preds)), float(balanced_accuracy_score(y_te, preds))


@app.post("/api/cgran/compare-all")
def cgran_compare_all(req: CGranEnsembleReq):
    if cgran is None:
        raise HTTPException(status_code=500, detail="c-granules module not available.")
    ds_id, note = ws.resolve_id(req.train_dataset_id or req.test_dataset_id)
    entry = ws.datasets[ds_id]
    X, y, le, _ = prepare_xy(entry["df"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    X_tr_sc, X_te_sc = cgran.scale(X_tr, X_te)
    env = cgran.Environment(X_tr_sc, y_tr, int(len(le.classes_)))
    n_seeds = max(2, min(50, int(req.n_seeds)))
    seeds = [42 + i * 17 for i in range(n_seeds)]
    modes = ["STD", "CD", "HOM", "I-NOV", "I-REL", "I-GUARD", "I-ADAPT", "I-CM", "I-LISTEN"]

    rows = []
    iter_curves = {}
    prob_streams = {}
    for mi, m in enumerate(modes):
        _job_progress(5 + 75 * mi / len(modes), f"Evaluating {m} ({mi + 1}/{len(modes)}, {n_seeds} seeds)…")
        r_val = req.radius if m in ("STD", "CD") else None
        if m in ("I-ADAPT", "I-CM", "I-LISTEN") and cgran_inter is not None:
            ienv = cgran_inter.Interactive(X_tr_sc, y_tr, int(len(le.classes_)))
            k_c = int(len(le.classes_))
            b_l, t_l, holder, refl_measures = [], [], [], []
            t0 = time.time()
            for sd in seeds:
                R = ienv.reflect_new(m, sd, shared=True)
                refl_measures.append(R.measures)
                te_n = cgran.neighbors(X_te_sc, R, req.memory)
                tr_n = cgran.neighbors(ienv.x, R, req.memory)
                b_l.append(cgran.supports(te_n, R.labels, k_c))
                t_l.append(cgran.supports(tr_n, R.labels, k_c))
                holder.append((R, te_n))
            P = np.asarray(b_l); trP = np.asarray(t_l)
            h = trP.argmax(2); total = cgran.vote(h, k_c); sumprob = trP.sum(0)
            meta = np.asarray([cgran.supports(nei, cgran.choose(total - (h[j, :, None] == np.arange(k_c)), sumprob - trP[j])[R.centers], k_c).argmax(1) for j, (R, nei) in enumerate(holder)])
            res = cgran.aggregate(P, meta)
            timings = {"total_s": time.time() - t0}
        else:
            P, meta, res, refl_measures, timings = cgran.committee(env, X_te_sc, m, req.memory, seeds, r=r_val)
        prob_streams[m] = P
        avg_acc = round(float(accuracy_score(y_te, res["AVG"])), 4)
        pl_acc = round(float(accuracy_score(y_te, res["PL"])), 4)
        spa_acc = round(float(accuracy_score(y_te, res["SPA"])), 4)
        poss_acc = round(float(accuracy_score(y_te, res["POSS-S"])), 4)
        best_acc = max(avg_acc, pl_acc, spa_acc, poss_acc)
        red = round(float(np.mean([x["reduction"] for x in refl_measures])) * 100.0, 1)
        pur = round(float(np.mean([x["purity"] for x in refl_measures])) * 100.0, 1)
        n_proto = round(float(np.mean([x["n_proto"] for x in refl_measures])), 1)
        # Cumulative AVG accuracy iteration by iteration (t = 1..n_seeds)
        iter_curves[m] = [round(float(accuracy_score(y_te, P[:t].mean(0).argmax(1))), 4) for t in range(1, n_seeds + 1)]
        rows.append({
            "mode": m,
            "AVG": avg_acc,
            "PL": pl_acc,
            "POSS_S": poss_acc,
            "SPA": spa_acc,
            "best": best_acc,
            "reduction_pct": red,
            "purity_pct": pur,
            "n_proto": n_proto,
            "time_ms": round(timings["total_s"] * 1000, 1),
        })

    # Large, clear 2-panel comparison chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    style_dark_ax(ax1, fig)
    style_dark_ax(ax2, fig)
    x = np.arange(len(modes))
    w = 0.2
    ax1.bar(x - 1.5*w, [r["AVG"] for r in rows], width=w, color="#38bdf8", label="AVG")
    ax1.bar(x - 0.5*w, [r["PL"] for r in rows], width=w, color="#22c55e", label="PL")
    ax1.bar(x + 0.5*w, [r["POSS_S"] for r in rows], width=w, color="#c084fc", label="POSS-S")
    ax1.bar(x + 1.5*w, [r["SPA"] for r in rows], width=w, color="#f59e0b", label="SPA")
    all_a = [r[k] for r in rows for k in ("AVG", "PL", "POSS_S", "SPA")]
    lo_a, hi_a = min(all_a), max(all_a)
    pad_a = max(0.03, (hi_a - lo_a) * 0.2)
    ax1.set_ylim(max(0.0, lo_a - pad_a), min(1.03, hi_a + pad_a))
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=8, rotation=24, ha="right")
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.25, color="#64748b")
    ax1.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8)
    ax1.set_title(f"Accuracy across All {len(modes)} Granulation Methods")

    ax2.bar(x - 0.18, [r["reduction_pct"] for r in rows], width=0.35, color="#38bdf8", label="Reduction (%)")
    ax2.bar(x + 0.18, [r["purity_pct"] for r in rows], width=0.35, color="#22c55e", label="Purity (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=8, rotation=24, ha="right")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Percent (%)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.25, color="#64748b")
    ax2.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8)
    ax2.set_title("Reduction (%) vs Purity (%)")
    fig.suptitle(f"All Granulation Methods Comparison ({n_seeds} seeds) — {entry['name']}", color="#183848", fontsize=12, fontweight="bold")
    plot_png = fig_to_base64(fig)

    best_row = max(rows, key=lambda r: r["best"])

    # Dedicated iteration-by-iteration comparison chart: Random (STD/CD dashed) vs Interactive (solid)
    fig_ic, ax_ic = plt.subplots(figsize=(11.8, 4.4))
    style_dark_ax(ax_ic, fig_ic)
    xs_ic = list(range(1, n_seeds + 1))
    palette = {
        "STD": ("#94a3b8", "--", "o"),
        "CD": ("#f59e0b", "--", "s"),
        "HOM": ("#38bdf8", "-", "^"),
        "I-NOV": ("#c084fc", "-", "D"),
        "I-REL": ("#2dd4bf", "-", "v"),
        "I-GUARD": ("#22c55e", "-", "P"),
        "I-ADAPT": ("#facc15", "-", "h"),
        "I-CM": ("#fb7185", "-", "X"),
        "I-LISTEN": ("#4ade80", "-", "*"),
    }
    all_ic = []
    mark_every = max(1, n_seeds // 8)
    for m in modes:
        curve = iter_curves[m]
        all_ic.extend(curve)
        col, ls, mk = palette.get(m, ("#38bdf8", "-", "o"))
        ax_ic.plot(xs_ic, curve, linestyle=ls, marker=mk, markevery=mark_every, markersize=5.0, markerfacecolor="none", markeredgecolor=col, markeredgewidth=1.1, linewidth=1.15, color=col, alpha=0.92, label=f"{m} (final {curve[-1]*100:.1f}%)")
    if all_ic:
        lo_ic, hi_ic = min(all_ic), max(all_ic)
        pad_ic = max(0.02, (hi_ic - lo_ic) * 0.15)
        ax_ic.set_ylim(max(0.0, lo_ic - pad_ic), min(1.03, hi_ic + pad_ic))
    ax_ic.set_xlabel("Committee iteration (number of granule reflections)")
    ax_ic.set_ylabel("Cumulative AVG Accuracy")
    ax_ic.grid(True, linestyle="--", alpha=0.25, color="#64748b")
    ax_ic.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax_ic.set_title(f"Ensemble of Random Granules (dashed) vs Interactive Ensembles (solid) — {entry['name']}")
    iter_compare_png = fig_to_base64(fig_ic)

    # 3rd chart: CD Ensemble + Hybrid (CD + Interactive) Ensembles iteration by iteration
    full_acc, _ = _full_data_baseline(X_tr_sc, y_tr, X_te_sc, y_te, int(len(le.classes_)))
    ax_ic.axhline(full_acc, linestyle=":", linewidth=1.6, color="#183848", alpha=0.85, label=f"Full data ({full_acc*100:.1f}%)")
    ax_ic.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8.0, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig_cd, ax_cd = plt.subplots(figsize=(11.8, 4.4))
    style_dark_ax(ax_cd, fig_cd)
    P_cd = prob_streams["CD"]
    hybrids = [
        ("CD (baseline)", P_cd, "#f59e0b", "--"),
        ("CD + HOM", 0.5 * (P_cd + prob_streams["HOM"]), "#38bdf8", "-"),
        ("CD + I-NOV", 0.5 * (P_cd + prob_streams["I-NOV"]), "#c084fc", "-"),
        ("CD + I-REL", 0.5 * (P_cd + prob_streams["I-REL"]), "#2dd4bf", "-"),
        ("CD + I-GUARD", 0.5 * (P_cd + prob_streams["I-GUARD"]), "#22c55e", "-"),
        ("CD + I-ADAPT", 0.5 * (P_cd + prob_streams["I-ADAPT"]), "#facc15", "-"),
        ("CD + I-CM", 0.5 * (P_cd + prob_streams["I-CM"]), "#fb7185", "-"),
        ("CD + I-LISTEN", 0.5 * (P_cd + prob_streams["I-LISTEN"]), "#4ade80", "-"),
    ]
    all_cd = [full_acc]
    for label, Ph, col, ls in hybrids:
        curve = [round(float(accuracy_score(y_te, Ph[:t].mean(0).argmax(1))), 4) for t in range(1, n_seeds + 1)]
        all_cd.extend(curve)
        ax_cd.plot(xs_ic, curve, linestyle=ls, linewidth=1.6, color=col, label=f"{label} (final {curve[-1]*100:.1f}%)")
    ax_cd.axhline(full_acc, linestyle=":", linewidth=1.6, color="#183848", alpha=0.85, label=f"Full data ({full_acc*100:.1f}%)")
    if all_cd:
        lo_c, hi_c = min(all_cd), max(all_cd)
        pad_c = max(0.02, (hi_c - lo_c) * 0.15)
        ax_cd.set_ylim(max(0.0, lo_c - pad_c), min(1.03, hi_c + pad_c))
    ax_cd.set_xlabel("Committee iteration (number of granule reflections)")
    ax_cd.set_ylabel("Cumulative AVG Accuracy")
    ax_cd.grid(True, linestyle="--", alpha=0.25, color="#64748b")
    ax_cd.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax_cd.set_title(f"CD Ensemble vs CD + Interactive Hybrids — {entry['name']}")
    cd_hybrid_png = fig_to_base64(fig_cd)

    result = {
        "dataset": entry["name"],
        "best_mode": best_row["mode"],
        "best_accuracy": best_row["best"],
        "accuracy": best_row["best"],
        "f1_weighted": best_row["best"],
        "rows": rows,
        "plot_png": plot_png,
        "iter_compare_png": iter_compare_png,
        "cd_hybrid_png": cd_hybrid_png,
        "is_compare_all": True,
        "note": note,
    }
    ws.add_model_node(f"Compare Gran. ({best_row['mode']})", ds_id, result)
    ws.add_history({"action": "cgran_compare_all", "dataset": entry["name"], "best_mode": best_row["mode"], "accuracy": best_row["best"]})
    return result


def _reflect_interactive(env, base_mode: str, i_mode: str, seed: int, r: Optional[float] = None):
    """Run base granulation (STD, CD, or HOM) with optional interactive mechanism:
    i_mode in ('NONE', 'NOV', 'GUARD'). Reuses env.M, env.opp, env.fixed, env.hom.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(env.n)
    covered = np.zeros(env.n, bool)
    zz, yy, qq = [], [], []
    fixed = env.fixed(base_mode, r) if base_mode in ("STD", "CD") else None
    for i in perm:
        g = fixed[i] if fixed is not None else env.hom[i]
        fresh = g[~covered[g]]
        if not len(fresh):
            continue
        crng = np.random.default_rng(np.random.SeedSequence([seed, int(i), 991]))
        weights = crng.exponential(1, len(g))
        orig = (env.x[g] * weights[:, None]).sum(0) / weights.sum()
        z = cgran.arr(orig)
        if i_mode in ("NOV", "GUARD"):
            weights = weights * np.where(covered[g], 0.2, 1.0)
            z = cgran.arr((env.x[g] * weights[:, None]).sum(0) / weights.sum())
            if i_mode == "GUARD":
                cand = cgran.arr([z, env.x[fresh].mean(0), env.x[i], orig])
                own = cgran.similarity(env.x[fresh], cand).mean(0)
                opp = env.opp[i]
                other = cgran.similarity(env.x[opp], cand).max(0) if len(opp) else np.zeros(len(cand))
                value = own - 0.5 * np.maximum(0, other - own + 0.05)
                best = int(value.argmax())
                if value[best] - value[0] > 0.025:
                    z = cand[best]
        labs = env.y[g]
        hist = np.bincount(labs, minlength=env.k)
        label = int(hist.argmax())
        if hist[env.y[i]] == hist.max():
            label = int(env.y[i])
        diff = np.abs(env.x[fresh] - z)
        q = (diff <= np.float32(cgran.EPS)).mean(0).astype(np.float32)
        zz.append(z); yy.append(label); qq.append(q)
        covered[g] = True
        if covered.all():
            break
    z_arr = cgran.arr(zz)
    y_arr = np.asarray(yy, dtype=int)
    q_arr = cgran.arr(qq)
    red = 1.0 - len(z_arr) / max(1, env.n)
    return cgran.Reflection(z_arr, y_arr, np.zeros(len(z_arr), dtype=int), q_arr, {"n_proto": len(z_arr), "reduction": red}, [])


@app.post("/api/cgran/interactivity-study")
def cgran_interactivity_study(req: CGranEnsembleReq):
    from sklearn.metrics import balanced_accuracy_score
    if cgran is None:
        raise HTTPException(status_code=500, detail="c-granules module not available.")
    ds_id, note = ws.resolve_id(req.train_dataset_id or req.test_dataset_id)
    entry = ws.datasets[ds_id]
    X, y, le, _ = prepare_xy(entry["df"])
    k = int(len(le.classes_))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    X_tr_sc, X_te_sc = cgran.scale(X_tr, X_te)
    env = cgran.Environment(X_tr_sc, y_tr, k)
    n_seeds = max(3, min(15, int(req.n_seeds)))
    seeds = [42 + i * 17 for i in range(n_seeds)]

    def eval_ensemble(base_mode: str, i_mode: str, r_val: Optional[float]):
        P_list, reds = [], []
        for s in seeds:
            R = _reflect_interactive(env, base_mode, i_mode, s, r=r_val)
            P_list.append(cgran.predict(X_te_sc, R, k, memory=req.memory))
            reds.append(R.measures["reduction"])
        P = np.asarray(P_list)
        single_ba = float(balanced_accuracy_score(y_te, P[0].argmax(1)))
        ens_ba = float(balanced_accuracy_score(y_te, P.mean(0).argmax(1)))
        red = float(np.mean(reds))
        return {
            "single_ba": round(single_ba, 4),
            "ens_ba": round(ens_ba, 4),
            "reduction_pct": round(red * 100.0, 1),
            "combined": round(ens_ba * red, 4),
        }

    # 1. HOM vs ALL interactive & CSG-B variants (bar chart)
    def eval_new_mode(mode_name: str, use_bal: bool = False):
        ienv = cgran_inter.Interactive(X_tr_sc, y_tr, k)
        P_list, reds = [], []
        for s in seeds:
            R = ienv.reflect_new(mode_name, s, shared=True)
            if use_bal:
                nei = cgran.neighbors(X_te_sc, R, memory=req.memory)
                P_list.append(cgran_inter.balanced_support(nei, R.labels, k))
            else:
                P_list.append(cgran.predict(X_te_sc, R, k, memory=req.memory))
            reds.append(R.measures["reduction"])
        P = np.asarray(P_list)
        single_ba = float(balanced_accuracy_score(y_te, P[0].argmax(1)))
        ens_ba = float(balanced_accuracy_score(y_te, P.mean(0).argmax(1)))
        red = float(np.mean(reds))
        return {"single_ba": round(single_ba, 4), "ens_ba": round(ens_ba, 4), "reduction_pct": round(red * 100.0, 1), "combined": round(ens_ba * red, 4)}

    def eval_hom_b():
        P_list, reds = [], []
        for s in seeds:
            R = _reflect_interactive(env, "HOM", "NONE", s, r=None)
            nei = cgran.neighbors(X_te_sc, R, memory=req.memory)
            P_list.append(cgran_inter.balanced_support(nei, R.labels, k))
            reds.append(R.measures["reduction"])
        P = np.asarray(P_list)
        single_ba = float(balanced_accuracy_score(y_te, P[0].argmax(1)))
        ens_ba = float(balanced_accuracy_score(y_te, P.mean(0).argmax(1)))
        red = float(np.mean(reds))
        return {"single_ba": round(single_ba, 4), "ens_ba": round(ens_ba, 4), "reduction_pct": round(red * 100.0, 1), "combined": round(ens_ba * red, 4)}

    hom_rows = [
        {"label": "HOM", **eval_ensemble("HOM", "NONE", None)},
        {"label": "I-NOV", **eval_ensemble("HOM", "NOV", None)},
        {"label": "I-GUARD", **eval_ensemble("HOM", "GUARD", None)},
    ]
    if cgran_inter is not None:
        hom_rows.extend([
            {"label": "HOM-B", **eval_hom_b()},
            {"label": "I-ADAPT", **eval_new_mode("I-ADAPT", False)},
            {"label": "I-CM", **eval_new_mode("I-CM", False)},
            {"label": "I-LISTEN", **eval_new_mode("I-LISTEN", False)},
            {"label": "I-LISTEN-B", **eval_new_mode("I-LISTEN", True)},
        ])

    fig1, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.4))
    for ax in (ax1, ax2, ax3):
        style_dark_ax(ax, fig1)
        ax.grid(True, axis="y", linestyle="--", alpha=0.22, color="#64748b")
    xl = [r["label"] for r in hom_rows]
    cols_h = ["#94a3b8", "#c084fc", "#22c55e", "#60a5fa", "#f59e0b", "#fb7185", "#2dd4bf", "#4ade80"][:len(hom_rows)]
    ax1.bar(xl, [r["ens_ba"] for r in hom_rows], color=cols_h)
    ax1.set_title("HOM: Ensemble Balanced Acc")
    ax1.set_ylim(max(0, min(r["ens_ba"] for r in hom_rows) - 0.08), min(1.03, max(r["ens_ba"] for r in hom_rows) + 0.06))
    ax2.bar(xl, [r["reduction_pct"] for r in hom_rows], color=cols_h)
    ax2.set_title("HOM: Reduction (%)")
    rv_h = [r["reduction_pct"] for r in hom_rows]
    if rv_h:
        p_r = max(2.0, (max(rv_h) - min(rv_h)) * 0.35)
        ax2.set_ylim(max(0.0, min(rv_h) - p_r), min(105.0, max(rv_h) + p_r))
    ax3.bar(xl, [r["combined"] for r in hom_rows], color=cols_h)
    ax3.set_title("HOM: Combined (BalAcc × Red)")
    cv_h = [r["combined"] for r in hom_rows]
    if cv_h:
        p_c = max(0.02, (max(cv_h) - min(cv_h)) * 0.35)
        ax3.set_ylim(max(0.0, min(cv_h) - p_c), min(1.03, max(cv_h) + p_c))
    for ax in (ax1, ax2, ax3):
        ax.tick_params(axis="x", rotation=28, labelsize=8)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
    fig1.suptitle(f"HOM Base vs All Interactive & CSG-B Variants ({n_seeds}-seed ensemble) — {entry['name']}", color="#183848", fontsize=12, fontweight="bold")
    hom_png = fig_to_base64(fig1)

    # 2. CD and STD per-radius comparison with NOV and GUARD
    radii = [0.25, 0.45, 0.65, 0.85]
    def make_radius_chart(base_mode: str):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.6, 4.0))
        for ax in (ax_a, ax_b, ax_c):
            style_dark_ax(ax, fig)
            ax.grid(True, linestyle="--", alpha=0.22, color="#64748b")
            ax.set_xlabel("Radius r")
        styles = [
            (f"{base_mode} (base)", "NONE", False, "#94a3b8", "--", "o"),
            (f"{base_mode} + NOV", "NOV", False, "#c084fc", "-", "^"),
            (f"{base_mode} + GUARD", "GUARD", False, "#22c55e", "-", "s"),
            (f"{base_mode} + CM", "CM", False, "#fb7185", "-", "P"),
            (f"{base_mode}-B (CSG-B)", "NONE", True, "#60a5fa", "-", "D"),
        ]
        if base_mode == "CD":
            styles.extend([
                ("CD + LISTEN", "LISTEN", False, "#2dd4bf", "-", "v"),
                ("CD + LISTEN-B", "LISTEN", True, "#4ade80", "-", "*"),
            ])
        from web.extend_ergr_study import reflect_fixed_interactive
        summary = []
        for lbl, im, use_bal, col, ls, mk in styles:
            bas, reds, combs = [], [], []
            for rv in radii:
                if im in ("CM", "LISTEN") and cgran_inter is not None:
                    ienv = cgran_inter.Interactive(X_tr_sc, y_tr, k)
                    P_l, r_l = [], []
                    for s in seeds:
                        R = reflect_fixed_interactive(ienv, base_mode, im, s, rv)
                        if use_bal:
                            nei = cgran.neighbors(X_te_sc, R, memory=req.memory)
                            P_l.append(cgran_inter.balanced_support(nei, R.labels, k))
                        else:
                            P_l.append(cgran.predict(X_te_sc, R, k, memory=req.memory))
                        r_l.append(R.measures["reduction"])
                    P_a = np.asarray(P_l)
                    eb = float(balanced_accuracy_score(y_te, P_a.mean(0).argmax(1)))
                    rd = float(np.mean(r_l))
                    res = {"single_ba": round(float(balanced_accuracy_score(y_te, P_a[0].argmax(1))), 4), "ens_ba": round(eb, 4), "reduction_pct": round(rd * 100.0, 1), "combined": round(eb * rd, 4)}
                elif use_bal and cgran_inter is not None:
                    P_l, r_l = [], []
                    for s in seeds:
                        R = _reflect_interactive(env, base_mode, im, s, r=rv)
                        nei = cgran.neighbors(X_te_sc, R, memory=req.memory)
                        P_l.append(cgran_inter.balanced_support(nei, R.labels, k))
                        r_l.append(R.measures["reduction"])
                    P_a = np.asarray(P_l)
                    eb = float(balanced_accuracy_score(y_te, P_a.mean(0).argmax(1)))
                    rd = float(np.mean(r_l))
                    res = {"single_ba": round(float(balanced_accuracy_score(y_te, P_a[0].argmax(1))), 4), "ens_ba": round(eb, 4), "reduction_pct": round(rd * 100.0, 1), "combined": round(eb * rd, 4)}
                else:
                    res = eval_ensemble(base_mode, im, rv)
                bas.append(res["ens_ba"]); reds.append(res["reduction_pct"]); combs.append(res["combined"])
                summary.append({"variant": lbl, "radius": rv, **res})
            kw = dict(linestyle=ls, marker=mk, markersize=5.2, markerfacecolor="none", markeredgecolor=col, markeredgewidth=1.1, linewidth=1.2, color=col, label=lbl)
            ax_a.plot(radii, bas, **kw)
            ax_b.plot(radii, reds, **kw)
            ax_c.plot(radii, combs, **kw)
        ax_a.set_title(f"{base_mode}: Ensemble Balanced Acc")
        ax_b.set_title(f"{base_mode}: Reduction (%)")
        ax_c.set_title(f"{base_mode}: Combined (BalAcc × Red)")
        ax_c.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.suptitle(f"{base_mode} Base vs Interactive ({base_mode}+NOV / {base_mode}+GUARD) across Radii — {entry['name']}", color="#183848", fontsize=12, fontweight="bold")
        return fig_to_base64(fig), summary

    cd_png, cd_rows = make_radius_chart("CD")
    std_png, std_rows = make_radius_chart("STD")

    result = {
        "is_interactivity_study": True,
        "dataset": entry["name"],
        "n_seeds": n_seeds,
        "hom_rows": hom_rows,
        "cd_rows": cd_rows,
        "std_rows": std_rows,
        "plots": {"hom": hom_png, "cd": cd_png, "std": std_png},
        "note": note,
    }
    ws.add_model_node("Interactivity Study", ds_id, result)
    return result


@app.post("/api/cgran/radius-sweep")
def cgran_radius_sweep(req: CGranEnsembleReq):
    from sklearn.metrics import balanced_accuracy_score
    if cgran is None:
        raise HTTPException(status_code=500, detail="c-granules module not available.")
    ds_id, note = ws.resolve_id(req.train_dataset_id or req.test_dataset_id)
    entry = ws.datasets[ds_id]
    X, y, le, _ = prepare_xy(entry["df"])
    k = int(len(le.classes_))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    X_tr_sc, X_te_sc = cgran.scale(X_tr, X_te)
    env = cgran.Environment(X_tr_sc, y_tr, k)

    radii = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95]
    fixed_modes = ["STD", "CD"]
    palette = {
        "STD": ("#38bdf8", "--", "o"),
        "CD": ("#f59e0b", "-", "s"),
    }

    rows = []
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.6))
    for ax in (ax1, ax2, ax3):
        style_dark_ax(ax, fig)
        ax.grid(True, linestyle="--", alpha=0.22, color="#64748b")
        ax.set_xlabel("Radius r")

    # Compare ONLY comparable fixed-radius methods (STD vs CD) across radii.
    # Adaptive homogeneous-derived methods (HOM, I-NOV, I-REL, I-GUARD) are
    # compared fairly as ensembles in 'Compare ALL 6 Granulations'.
    total_steps = len(fixed_modes) * len(radii)
    step_i = 0
    for m in fixed_modes:
        b_accs, reds, combs = [], [], []
        for r_val in radii:
            step_i += 1
            _job_progress(5 + 85 * step_i / total_steps, f"Sweeping {m} at r={r_val:.2f} ({step_i}/{total_steps})…")
            refl = env.reflect(m, seed=42, r=r_val)
            preds = cgran.predict(X_te_sc, refl, k, memory=req.memory).argmax(1)
            ba = round(float(balanced_accuracy_score(y_te, preds)), 4)
            red = round(float(refl.measures["reduction"]), 4)
            comb = round(ba * red, 4)
            b_accs.append(ba)
            reds.append(red * 100.0)
            combs.append(comb)
            rows.append({
                "mode": m,
                "radius": r_val,
                "balanced_accuracy": ba,
                "reduction_pct": round(red * 100.0, 1),
                "combined": comb,
                "n_proto": int(refl.measures["n_proto"]),
            })
        col, ls, mk = palette[m]
        kw = dict(linestyle=ls, marker=mk, markersize=5.5, markerfacecolor="none", markeredgecolor=col, markeredgewidth=1.15, linewidth=1.2, color=col, label=m)
        ax1.plot(radii, b_accs, **kw)
        ax2.plot(radii, reds, **kw)
        ax3.plot(radii, combs, **kw)

    _, full_bal = _full_data_baseline(X_tr_sc, y_tr, X_te_sc, y_te, k)
    ax1.axhline(full_bal, linestyle=":", linewidth=1.6, color="#183848", alpha=0.85, label=f"Full data ({full_bal*100:.1f}%)")
    ax1.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=7.5, loc="lower right")
    ax1.set_title("1. Balanced Accuracy (STD vs CD)")
    ax1.set_ylabel("Balanced Accuracy")
    ax2.set_title("2. Object Reduction (%)")
    ax2.set_ylabel("Reduction (%)")
    ax3.set_title("3. Combined Score (BalAcc × Red)")
    ax3.set_ylabel("BalAcc × Reduction")
    ax3.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(f"Fixed-Radius Granulation Sweep (STD vs CD) — {entry['name']}", color="#183848", fontsize=13, fontweight="bold")
    plot_png = fig_to_base64(fig)

    best_bal = max(rows, key=lambda x: x["balanced_accuracy"])
    best_red = max(rows, key=lambda x: x["reduction_pct"])
    best_comb = max(rows, key=lambda x: x["combined"])
    rows.sort(key=lambda x: x["combined"], reverse=True)
    result = {
        "is_radius_sweep": True,
        "dataset": entry["name"],
        "best_balanced": best_bal,
        "best_reduction": best_red,
        "best_combined": best_comb,
        "rows": rows,
        "plot_png": plot_png,
        "note": note,
    }
    ws.add_model_node(f"Radius Sweep ({best_comb['mode']} r={best_comb['radius']})", ds_id, result)
    return result


@app.get("/api/workspace/export")
def export_workspace():
    items = []
    for e in ws.datasets.values():
        df = e.get("df")
        if df is not None:
            clean_df = df.where(pd.notnull(df), None)
            cols = [str(c) for c in clean_df.columns]
            rows = clean_df.values.tolist()
        else:
            cols, rows = [], []
        items.append({
            "id": e["id"],
            "name": e["name"],
            "parent_id": e["parent_id"],
            "parent_ids": e.get("parent_ids") or ([e["parent_id"]] if e.get("parent_id") else []),
            "kind": e["kind"],
            "metrics": e.get("metrics"),
            "x": e["x"],
            "y": e["y"],
            "created_at": e.get("created_at"),
            "columns": cols,
            "rows": rows,
        })
    payload = {"datasets": items}
    fname = f"granula-workspace-{datetime.now().strftime('%Y-%m-%d_%H-%M')}.json"
    return Response(
        content=json.dumps(payload, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/workspace/import")
def import_workspace(payload: Dict[str, Any]):
    items = payload.get("datasets", [])
    if not isinstance(items, list):
        raise HTTPException(status_code=400, detail="Invalid workspace JSON format.")
    ws.datasets.clear()
    max_id = 0
    for item in items:
        ds_id = int(item.get("id", max_id + 1))
        max_id = max(max_id, ds_id)
        cols = item.get("columns", [])
        rows = item.get("rows", [])
        df = pd.DataFrame(rows, columns=cols) if (item.get("kind") != "model" and cols) else None
        ws.datasets[ds_id] = {
            "id": ds_id,
            "name": item.get("name", f"DS-{ds_id}"),
            "df": df,
            "parent_id": item.get("parent_id"),
            "parent_ids": item.get("parent_ids") or ([item["parent_id"]] if item.get("parent_id") else []),
            "kind": item.get("kind", "dataset"),
            "metrics": item.get("metrics"),
            "x": int(item.get("x", 60)),
            "y": int(item.get("y", 60)),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    ws.next_id = max_id + 1
    ws.log(f"Imported workspace with {len(ws.datasets)} node(s).")
    return {"imported": len(ws.datasets)}


# ─── Routes: ML & Evaluation ────────────────────────────────────────────────

@app.post("/api/ml/train-test")
def run_train_test(req: TrainTestReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    X, y, le, _ = prepare_xy(entry["df"])
    clf_label, clf = get_classifier(req.clf_name)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=req.test_size, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    acc = round(float(accuracy_score(y_te, y_pred)), 4)
    f1 = round(float(f1_score(y_te, y_pred, average="weighted", zero_division=0)), 4)
    cm = confusion_matrix(y_te, y_pred).tolist()
    ws.add_history({"action": "train_test", "dataset": entry["name"], "clf": clf_label, "accuracy": acc, "f1": f1, "test_size": req.test_size})
    ws.log(f"Train/Test {clf_label} on {entry['name']}: acc={acc}, f1={f1}")
    result = {"dataset": entry["name"], "classifier": clf_label, "test_size": req.test_size, "accuracy": acc, "f1_weighted": f1, "confusion_matrix": cm, "classes": [str(c) for c in le.classes_], "note": note}
    ws.add_model_node(f"TT: {clf_label}", ds_id, result)
    return result


@app.post("/api/ml/cross-val")
def run_cross_val(req: CrossValReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    X, y, _, _ = prepare_xy(entry["df"])
    k = max(2, min(10, req.k))
    clf_label, _ = get_classifier(req.clf_name)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    accs, f1s = [], []
    for tr, te in skf.split(X, y):
        _, clf = get_classifier(req.clf_name)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="weighted", zero_division=0))
    res = {
        "dataset": entry["name"],
        "classifier": clf_label,
        "k": k,
        "mean_accuracy": round(float(np.mean(accs)), 4),
        "std_accuracy": round(float(np.std(accs)), 4),
        "mean_f1": round(float(np.mean(f1s)), 4),
        "fold_accuracies": [round(float(a), 4) for a in accs],
        "note": note,
    }
    ws.add_history({"action": "cross_val", "dataset": entry["name"], "clf": clf_label, "k": k, "accuracy": res["mean_accuracy"], "f1": res["mean_f1"]})
    ws.add_model_node(f"CV-{k}: {clf_label}", ds_id, res)
    return res


@app.post("/api/ml/loo")
def run_loo(req: LooReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    orig_df = entry["df"]
    total_rows = int(len(orig_df))
    used_ds_id = ds_id
    sampled_from = None
    LOO_MAX_SAFE = 250

    if total_rows > LOO_MAX_SAFE:
        if req.sample_size is None:
            raise HTTPException(
                status_code=400,
                detail=f"Dataset has {total_rows} rows (safe LOO limit is {LOO_MAX_SAFE}). Specify sample_size (e.g. 200) to randomly sample a safe subset."
            )
        n_sub = max(10, min(int(req.sample_size), LOO_MAX_SAFE))
        y_col = orig_df.iloc[:, -1].astype(str)
        vc = y_col.value_counts()
        can_strat = len(vc) > 1 and int(vc.min()) >= 2 and n_sub >= len(vc)
        if can_strat:
            idx, _ = train_test_split(
                np.arange(total_rows), train_size=n_sub, stratify=y_col.values, random_state=req.random_state
            )
            sub_df = orig_df.iloc[np.sort(idx)].reset_index(drop=True)
        else:
            sub_df = orig_df.sample(n=n_sub, random_state=req.random_state).reset_index(drop=True)
        used_ds_id = ws.add_dataset(f"{entry['name']}_loo_{n_sub}", sub_df, parent_id=ds_id, kind="derived")
        sampled_from = total_rows
        X, y, _, _ = prepare_xy(sub_df)
        note = (note + " | " if note else "") + f"Sampled {n_sub}/{total_rows} rows (seed={req.random_state}) as safe LOO subset #{used_ds_id}."
    else:
        X, y, _, _ = prepare_xy(orig_df)

    clf_label, _ = get_classifier(req.clf_name)
    loo = LeaveOneOut()
    y_true, y_pred = [], []
    for tr, te in loo.split(X):
        _, clf = get_classifier(req.clf_name)
        clf.fit(X[tr], y[tr])
        y_true.append(y[te[0]])
        y_pred.append(clf.predict(X[te])[0])
    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    f1 = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4)
    ws.add_history({"action": "loo", "dataset": ws.datasets[used_ds_id]["name"], "clf": clf_label, "accuracy": acc, "f1": f1})
    result = {
        "dataset": ws.datasets[used_ds_id]["name"],
        "classifier": clf_label,
        "accuracy": acc,
        "f1_weighted": f1,
        "used_rows": int(len(X)),
        "sampled_from": sampled_from,
        "note": note,
    }
    ws.add_model_node(f"LOO: {clf_label}", used_ds_id, result)
    return result


@app.post("/api/ml/benchmark")
def run_benchmark(req: BenchmarkReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    X, y, _, _ = prepare_xy(entry["df"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=req.test_size, random_state=42)
    clf_names = ["random forest", "extra trees", "logistic regression", "svm", "knn", "decision tree", "gradient boosting", "naive bayes", "eps-811", "eps-813", "eps-815", "eps-904", "eps-9v-dist", "eps-8v-fisher"]
    results = []
    for name in clf_names:
        t0 = time.time()
        _, clf = get_classifier(name)
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        results.append({
            "classifier": name,
            "accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "f1_weighted": round(float(f1_score(y_te, pred, average="weighted", zero_division=0)), 4),
            "time_ms": round((time.time() - t0) * 1000, 1),
        })
    # Also benchmark CSG family classifiers directly in Benchmark & AutoML
    if cgran is not None:
        X_tr_sc, X_te_sc = cgran.scale(X_tr, X_te)
        k_cls = int(len(np.unique(y)))
        for csg_name in ("csg", "csg-b", "csg-eps"):
            t0 = time.time()
            if csg_name == "csg-eps":
                sim = (np.abs(X_te_sc[:, None, :] - X_tr_sc[None, :, :]) <= np.float32(cgran.EPS)).mean(axis=2)
                idx_n = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
                w_n = np.take_along_axis(sim, idx_n, axis=1) + 1e-6
            else:
                sim = cgran.similarity(X_te_sc, X_tr_sc, None)
                idx_n = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
                w_n = np.take_along_axis(sim, idx_n, axis=1) ** 2 + 1e-6
            if csg_name == "csg-b" and cgran_inter is not None:
                pred = cgran_inter.balanced_support((idx_n, w_n), y_tr, k_cls).argmax(1)
            else:
                pred = cgran.supports((idx_n, w_n), y_tr, k_cls).argmax(1)
            results.append({
                "classifier": csg_name.upper(),
                "accuracy": round(float(accuracy_score(y_te, pred)), 4),
                "f1_weighted": round(float(f1_score(y_te, pred, average="weighted", zero_division=0)), 4),
                "time_ms": round((time.time() - t0) * 1000, 1),
            })
    results.sort(key=lambda r: r["accuracy"], reverse=True)
    ws.add_history({"action": "benchmark", "dataset": entry["name"], "best": results[0]["classifier"], "accuracy": results[0]["accuracy"]})
    res = {"dataset": entry["name"], "test_size": req.test_size, "results": results, "note": note}
    ws.add_model_node(f"Benchmark ({results[0]['classifier']})", ds_id, {"accuracy": results[0]["accuracy"], "f1_weighted": results[0]["f1_weighted"], "results": results})
    return res


@app.post("/api/ml/classify-pair")
def classify_pair(req: ClassifyPairReq):
    if req.train_dataset_id not in ws.datasets or req.test_dataset_id not in ws.datasets:
        raise HTTPException(status_code=404, detail="One or both datasets not found.")
    tr_entry = ws.datasets[req.train_dataset_id]
    te_entry = ws.datasets[req.test_dataset_id]
    if tr_entry.get("df") is None or te_entry.get("df") is None:
        raise HTTPException(status_code=400, detail="Both selections must be dataset nodes, not model nodes.")
    tr_df_use = tr_entry["df"]
    te_df_use = te_entry["df"]
    attr_align_notes = []
    tr_cols_str = [str(c) for c in tr_df_use.columns]
    te_cols_str = [str(c) for c in te_df_use.columns]
    if tr_cols_str != te_cols_str:
        te_map = {str(c): c for c in te_df_use.columns}
        if all(c in te_map for c in tr_cols_str):
            te_df_use = te_df_use[[te_map[c] for c in tr_cols_str]].copy()
            msg_align = f"Auto-Attribute Alignment: aligned test #{te_entry['id']} columns & decision target ('{tr_cols_str[-1]}') to match training #{tr_entry['id']} ({len(tr_cols_str) - 1} attrs + target)."
            attr_align_notes.append(msg_align)
            ws.log(f"[AUTO-ATTR-ALIGN] {msg_align}")

    X_tr, y_tr, le, _ = prepare_xy(tr_df_use)
    X_te, y_te_raw, _, _ = prepare_xy(te_df_use)
    # Align feature columns count if needed
    min_cols = min(X_tr.shape[1], X_te.shape[1])
    X_tr, X_te = X_tr[:, :min_cols], X_te[:, :min_cols]
    # Encode test labels using train LabelEncoder when possible
    te_labels = te_df_use.iloc[:, -1].astype(str).values
    try:
        y_te = le.transform(te_labels)
    except Exception:
        y_te = y_te_raw
    # Intelligent preprocessing alignment: if training set descended from fitted
    # preprocessing steps that the test set does NOT already share, transform
    # each test object using the exact fitted parameters from training!
    def _prep_chain(ds_id: int):
        chain = []
        cur = ds_id
        seen = set()
        while cur is not None and cur in ws.datasets and cur not in seen:
            seen.add(cur)
            meta = ws.datasets[cur].get("prep_pipeline")
            if meta:
                chain.append((cur, meta))
            cur = ws.datasets[cur].get("parent_id")
        chain.reverse()
        return chain

    tr_chain = _prep_chain(req.train_dataset_id)
    te_ids_in_chain = {cid for cid, _ in _prep_chain(req.test_dataset_id)}
    applied_steps = list(attr_align_notes)
    if tr_chain and X_tr.shape[1] == X_te.shape[1]:
        te_cols = list(te_entry["df"].columns[:-1])[:min_cols]
        for step_id, meta in tr_chain:
            if step_id in te_ids_in_chain:
                continue
            m = meta.get("method")
            if m in ("minmax", "zscore") and "scaler" in meta:
                scaler = meta["scaler"]
                if getattr(scaler, "n_features_in_", min_cols) == min_cols:
                    X_te = scaler.transform(X_te)
                    label = "MinMaxScaler" if m == "minmax" else "StandardScaler (Z-Score)"
                    applied_steps.append(f"Applied fitted {label} from #{step_id} ({meta.get('source_name', m)}) to test objects.")
            elif m == "discretize" and "bin_edges" in meta:
                edges_map = meta["bin_edges"]
                src_cols = meta.get("columns", [])
                if len(src_cols) >= min_cols:
                    X_te_new = np.zeros_like(X_te, dtype=float)
                    for i in range(min_cols):
                        edges = edges_map.get(src_cols[i])
                        if edges is not None and len(edges) >= 2:
                            X_te_new[:, i] = pd.cut(X_te[:, i], bins=edges, labels=False, include_lowest=True)
                        else:
                            X_te_new[:, i] = X_te[:, i]
                    X_te = np.nan_to_num(X_te_new, nan=0.0)
                    applied_steps.append(f"Applied fitted Discretizer ({meta.get('bins', 5)} bins) from #{step_id} ({meta.get('source_name', m)}) to test objects.")
    if applied_steps:
        ws.log(f"[AUTO-PREPROCESS] Aligned test #{te_entry['id']} to train #{tr_entry['id']}: " + "; ".join(applied_steps))

    clf_key = (req.clf_name or "random forest").strip().lower()
    if clf_key in ("lem2", "covering", "exhaustive", "dtree", "mlem2", "granule"):
        from web.decision_rules import classify_with_rules
        clf_label = f"RULES-{clf_key.upper()}"
        try:
            rr = classify_with_rules(tr_df_use, te_df_use, method=clf_key, bins=5, max_len=4, max_rules=1000, timeout_s=8.0)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        pred_labels = rr["y_pred_labels"]
        y_pred = np.array([
            int(np.where(le.classes_ == lbl)[0][0]) if lbl in le.classes_ else 0
            for lbl in pred_labels
        ], dtype=int)
        applied_steps.append(
            f"Rule classifier {clf_key.upper()}: {rr['n_rules']} rules (avg len {rr['avg_length']}), "
            f"unmatched {rr['unmatched_count']}/{len(pred_labels)} ({rr['unmatched_pct']}%, fallback='{rr['majority_fallback']}')."
        )
    elif clf_key in ("csg", "csg-b", "csg-eps") and cgran is not None:
        clf_label = clf_key.upper()
        X_tr_sc, X_te_sc = cgran.scale(X_tr, X_te)
        k_cls = int(len(le.classes_))
        if clf_key == "csg-eps":
            sim = (np.abs(X_te_sc[:, None, :] - X_tr_sc[None, :, :]) <= np.float32(cgran.EPS)).mean(axis=2)
            idx_n = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
            w_n = np.take_along_axis(sim, idx_n, axis=1) + 1e-6
        else:
            sim = cgran.similarity(X_te_sc, X_tr_sc, None)
            idx_n = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
            w_n = np.take_along_axis(sim, idx_n, axis=1) ** 2 + 1e-6
        if clf_key == "csg-b" and cgran_inter is not None:
            probs = cgran_inter.balanced_support((idx_n, w_n), y_tr, k_cls)
        else:
            probs = cgran.supports((idx_n, w_n), y_tr, k_cls)
        y_pred = probs.argmax(1)
    else:
        clf_label, clf = get_classifier(req.clf_name)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
    acc = round(float(accuracy_score(y_te, y_pred)), 4)
    f1 = round(float(f1_score(y_te, y_pred, average="weighted", zero_division=0)), 4)
    cm = confusion_matrix(y_te, y_pred).tolist()
    def _root_ancestor(ds_id: int) -> int:
        cur = ds_id
        seen = set()
        while cur in ws.datasets and cur not in seen:
            seen.add(cur)
            p = ws.datasets[cur].get("parent_id")
            if p is None or p not in ws.datasets:
                break
            cur = p
        return cur

    def _is_ancestor(maybe_anc: int, target: int) -> bool:
        cur = ws.datasets.get(target, {}).get("parent_id")
        seen = set()
        while cur is not None and cur in ws.datasets and cur not in seen:
            if cur == maybe_anc:
                return True
            seen.add(cur)
            cur = ws.datasets[cur].get("parent_id")
        return False

    def _lineage(ds_id: int) -> List[int]:
        """Return lineage from ds_id up to its root ancestor."""
        path = []
        cur = ds_id
        seen = set()
        while cur is not None and cur in ws.datasets and cur not in seen:
            path.append(cur)
            seen.add(cur)
            cur = ws.datasets[cur].get("parent_id")
        return path

    def _from_opposite_split_branches(a: int, b: int) -> bool:
        """True if a and b descend from two DIFFERENT 'split' children of the same parent."""
        lin_a = _lineage(a)
        lin_b = _lineage(b)
        set_b = set(lin_b)
        for node_id in lin_a:
            if node_id in set_b:
                idx_a = lin_a.index(node_id)
                idx_b = lin_b.index(node_id)
                if idx_a > 0 and idx_b > 0:
                    child_a = lin_a[idx_a - 1]
                    child_b = lin_b[idx_b - 1]
                    if (
                        child_a != child_b
                        and ws.datasets.get(child_a, {}).get("kind") == "split"
                        and ws.datasets.get(child_b, {}).get("kind") == "split"
                    ):
                        return True
                return False
        return False

    warnings_list = []
    same_hash = (
        tr_entry.get("content_hash")
        and tr_entry.get("content_hash") == te_entry.get("content_hash")
    )
    if req.train_dataset_id == req.test_dataset_id:
        warnings_list.append({
            "severity": "critical",
            "title": "Self-evaluation (Data Leakage)",
            "detail": "Training and test datasets are identical! Accuracy is artificially inflated.",
        })
    elif same_hash:
        warnings_list.append({
            "severity": "critical",
            "title": "Identical Dataset Loaded Twice (Content Hash Match)",
            "detail": f"#{tr_entry['id']} ({tr_entry['name']}) and #{te_entry['id']} ({te_entry['name']}) contain identical data (same SHA-256 fingerprint).",
        })
    elif _is_ancestor(req.train_dataset_id, req.test_dataset_id) or _is_ancestor(req.test_dataset_id, req.train_dataset_id):
        warnings_list.append({
            "severity": "high",
            "title": "Ancestor / Descendant Leakage",
            "detail": "One dataset was derived directly from the other. Results may reflect memorization instead of generalization.",
        })
    elif _root_ancestor(req.train_dataset_id) == _root_ancestor(req.test_dataset_id):
        if not _from_opposite_split_branches(req.train_dataset_id, req.test_dataset_id):
            warnings_list.append({
                "severity": "medium",
                "title": "Shared Source Dataset",
                "detail": "Training and test sets originate from the same root dataset outside a clean Split in Two operation. Verify there is no preprocessing-before-split leakage.",
            })

    # Check exact row overlap between train and test
    try:
        tr_rows = set(map(tuple, tr_entry["df"].astype(str).values))
        te_rows = set(map(tuple, te_entry["df"].astype(str).values))
        overlap = len(tr_rows & te_rows)
        if overlap > 0 and req.train_dataset_id != req.test_dataset_id:
            pct = round(100.0 * overlap / max(1, len(te_rows)), 1)
            warnings_list.append({
                "severity": "high" if pct >= 20 else "medium",
                "title": f"Row Overlap Detected ({overlap} rows, {pct}%)",
                "detail": f"{overlap} identical row(s) appear in both training and test sets.",
            })
    except Exception:
        pass

    result = {
        "dataset": f"{tr_entry['name']} → {te_entry['name']}",
        "train_dataset": tr_entry["name"],
        "test_dataset": te_entry["name"],
        "classifier": clf_label,
        "accuracy": acc,
        "f1_weighted": f1,
        "confusion_matrix": cm,
        "classes": [str(c) for c in le.classes_],
        "warnings": warnings_list,
        "auto_preprocessing": applied_steps,
        "note": f"Trained on #{tr_entry['id']} ({tr_entry['name']}), tested on #{te_entry['id']} ({te_entry['name']}).",
    }
    if warnings_list:
        ws.log(f"[LEAKAGE MONITOR] {len(warnings_list)} warning(s) on Classify #{tr_entry['id']} -> #{te_entry['id']}")
    ws.add_history({"action": "classify_pair", "train": tr_entry["name"], "test": te_entry["name"], "clf": clf_label, "accuracy": acc, "f1": f1})
    ws.log(f"Classify {clf_label}: {tr_entry['name']} -> {te_entry['name']}: acc={acc}, f1={f1}")
    ws.add_model_node(f"Classify: {clf_label}", req.test_dataset_id, result, parent_ids=[req.train_dataset_id, req.test_dataset_id])
    return result


@app.post("/api/ml/whatif")
def run_whatif(req: WhatIfReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    X, y, le, cols = prepare_xy(entry["df"])
    clf_label, clf = get_classifier(req.clf_name)
    clf.fit(X, y)
    ranges = []
    vec = []
    for i, c in enumerate(cols):
        col_vals = X[:, i]
        mn, mx, avg = float(np.min(col_vals)), float(np.max(col_vals)), float(np.mean(col_vals))
        val = float(req.values.get(c, avg)) if req.values and c in req.values else avg
        vec.append(val)
        ranges.append({"feature": c, "min": round(mn, 4), "max": round(mx, 4), "mean": round(avg, 4), "value": round(val, 4)})
    x_in = np.array([vec])
    pred_idx = int(clf.predict(x_in)[0])
    pred_label = str(le.classes_[pred_idx])
    probs = {}
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(x_in)[0]
        probs = {str(le.classes_[i]): round(float(p[i]), 4) for i in range(len(le.classes_))}
    return {"dataset": entry["name"], "classifier": clf_label, "prediction": pred_label, "probabilities": probs, "features": ranges, "note": note}


@app.post("/api/ml/rfe")
def run_rfe(req: RstReq):
    from sklearn.feature_selection import RFE
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    X, y, _, cols = prepare_xy(entry["df"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    est = RandomForestClassifier(n_estimators=50, random_state=42)
    n_total = len(cols)
    curve = []
    step_counts = sorted(set([1, max(1, n_total // 4), max(1, n_total // 2), max(1, (3 * n_total) // 4), n_total]))
    ranking_out = []
    for k in step_counts:
        rfe = RFE(est, n_features_to_select=k).fit(X_tr, y_tr)
        acc = float(accuracy_score(y_te, rfe.predict(X_te)))
        curve.append({"n_features": int(k), "accuracy": round(acc, 4)})
        if k == min(step_counts):
            ranking_out = [{"feature": c, "rank": int(r)} for c, r in sorted(zip(cols, rfe.ranking_), key=lambda p: p[1])]
    fig, ax = plt.subplots(figsize=(7, 4))
    style_dark_ax(ax, fig)
    ax.plot([c["n_features"] for c in curve], [c["accuracy"] for c in curve], "o-", color="#38bdf8", linewidth=2)
    ax.set_xlabel("Number of Selected Features")
    ax.set_ylabel("Test Accuracy")
    ax.set_title(f"RFE Incremental Accuracy — {entry['name']}")
    return {"dataset": entry["name"], "curve": curve, "ranking": ranking_out[:20], "plot_png": fig_to_base64(fig), "note": note}


@app.post("/api/ml/noise-test")
def run_noise_test(req: RstReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    X, y, _, _ = prepare_xy(entry["df"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    stds = np.std(X_tr, axis=0)
    levels = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5]
    rng = np.random.default_rng(42)
    noisy_sets = [X_te + rng.normal(0, 1, X_te.shape) * stds * lv for lv in levels]

    clf_names = ["random forest", "extra trees", "logistic regression", "svm", "knn", "decision tree", "gradient boosting", "naive bayes", "eps-811", "eps-813", "eps-815", "eps-904", "eps-9v-dist", "eps-8v-fisher"]
    colors = ["#38bdf8", "#22c55e", "#f59e0b", "#c084fc", "#ef4444", "#2dd4bf", "#fb7185"]

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    style_dark_ax(ax, fig)
    ranking = []
    all_accs = []
    for idx, name in enumerate(clf_names):
        _job_progress(5 + 80 * idx / max(1, len(clf_names)), f"Noise stress test: {name} ({idx + 1}/{len(clf_names)})…")
        _, clf = get_classifier(name)
        clf.fit(X_tr, y_tr)
        accs = [round(float(accuracy_score(y_te, clf.predict(Xn))), 4) for Xn in noisy_sets]
        all_accs.extend(accs)
        clean_acc = accs[0]
        noisy_avg = round(float(np.mean(accs[1:])), 4)
        drop = round(clean_acc - accs[-1], 4)
        retention = round(100.0 * (accs[-1] / max(1e-6, clean_acc)), 1)
        ranking.append({
            "classifier": name,
            "clean_accuracy": clean_acc,
            "noisy_avg_accuracy": noisy_avg,
            "worst_accuracy": accs[-1],
            "drop": drop,
            "retention_pct": retention,
        })
        ax.plot(levels, accs, "o-", color=colors[idx % len(colors)], linewidth=2, markersize=4, label=f"{name} (avg {noisy_avg*100:.1f}%)")

    ranking.sort(key=lambda r: r["noisy_avg_accuracy"], reverse=True)
    # Also include CSG family in Noise Stress Test (both standalone and AutoML)
    if cgran is not None:
        X_tr_sc, _ = cgran.scale(X_tr, X_tr)
        lo_s = X_tr.min(axis=0)
        span_s = np.where((X_tr.max(axis=0) - lo_s) > 0, X_tr.max(axis=0) - lo_s, 1.0)
        k_cls = int(len(np.unique(y)))
        csg_colors = {"CSG": "#facc15", "CSG-B": "#a3e635", "CSG-EPS": "#f472b6"}
        for csg_name in ("CSG", "CSG-B", "CSG-EPS"):
            accs = []
            for Xn in noisy_sets:
                Xn_sc = cgran.arr(np.where((X_tr.max(axis=0) - lo_s) > 0, (Xn - lo_s) / span_s, 0))
                if csg_name == "CSG-EPS":
                    sim = (np.abs(Xn_sc[:, None, :] - X_tr_sc[None, :, :]) <= np.float32(cgran.EPS)).mean(axis=2)
                    idx_n = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
                    w_n = np.take_along_axis(sim, idx_n, axis=1) + 1e-6
                else:
                    sim = cgran.similarity(Xn_sc, X_tr_sc, None)
                    idx_n = np.argsort(-sim, axis=1, kind="stable")[:, :min(9, len(X_tr_sc))]
                    w_n = np.take_along_axis(sim, idx_n, axis=1) ** 2 + 1e-6
                if csg_name == "CSG-B" and cgran_inter is not None:
                    pred = cgran_inter.balanced_support((idx_n, w_n), y_tr, k_cls).argmax(1)
                else:
                    pred = cgran.supports((idx_n, w_n), y_tr, k_cls).argmax(1)
                accs.append(round(float(accuracy_score(y_te, pred)), 4))
            all_accs.extend(accs)
            clean_acc = accs[0]
            noisy_avg = round(float(np.mean(accs[1:])), 4)
            drop = round(clean_acc - accs[-1], 4)
            retention = round(100.0 * (accs[-1] / max(1e-6, clean_acc)), 1)
            ranking.append({
                "classifier": csg_name,
                "clean_accuracy": clean_acc,
                "noisy_avg_accuracy": noisy_avg,
                "worst_accuracy": accs[-1],
                "drop": drop,
                "retention_pct": retention,
            })
            ax.plot(levels, accs, "s--", color=csg_colors[csg_name], linewidth=1.3, markersize=4.5, markerfacecolor="none", markeredgecolor=csg_colors[csg_name], label=f"{csg_name} (avg {noisy_avg*100:.1f}%)")
        ranking.sort(key=lambda r: r["noisy_avg_accuracy"], reverse=True)
    if all_accs:
        lo, hi = min(all_accs), max(all_accs)
        margin = max(0.03, (hi - lo) * 0.12)
        ax.set_ylim(max(0.0, lo - margin), min(1.02, hi + margin))
    ax.set_xlabel("Gaussian Noise Level (× std)")
    ax.set_ylabel("Accuracy")
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")
    ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848", fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_title(f"Noise Stress Test (All Classifiers) — {entry['name']}")
    result = {
        "is_noise_test": True,
        "dataset": entry["name"],
        "most_robust": ranking[0]["classifier"],
        "ranking": ranking,
        "plot_png": fig_to_base64(fig),
        "note": note,
    }
    ws.add_model_node(f"Noise Test ({ranking[0]['classifier']})", ds_id, result)
    return result


@app.post("/api/ml/automl-report")
def automl_report(req: RstReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    df = entry["df"]
    _job_progress(6, "AutoML: running classifier benchmark…")
    bm = run_benchmark(BenchmarkReq(dataset_id=ds_id, test_size=0.3))
    _job_progress(42, "AutoML: building confusion matrix & feature importances…")
    X, y, le, cols = prepare_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

    best_name = bm["results"][0]["classifier"]
    _, best_clf = get_classifier(best_name)
    best_clf.fit(X_tr, y_tr)
    y_pred = best_clf.predict(X_te)
    cm = confusion_matrix(y_te, y_pred)

    rf = RandomForestClassifier(n_estimators=80, random_state=42).fit(X, y)
    pairs = sorted(zip(cols, rf.feature_importances_), key=lambda p: p[1], reverse=True)
    top_feats = [{"feature": f, "importance": round(float(v), 4)} for f, v in pairs[:10]]

    # 1. Classifier comparison bar chart
    fig1, ax1 = plt.subplots(figsize=(6.8, 3.6))
    style_dark_ax(ax1, fig1)
    names = [r["classifier"] for r in bm["results"]][::-1]
    accs = [r["accuracy"] for r in bm["results"]][::-1]
    f1s = [r["f1_weighted"] for r in bm["results"]][::-1]
    yy = np.arange(len(names))
    ax1.barh(yy + 0.18, accs, height=0.34, color="#38bdf8", label="Accuracy")
    ax1.barh(yy - 0.18, f1s, height=0.34, color="#22c55e", label="F1 (weighted)")
    ax1.set_yticks(yy)
    ax1.set_yticklabels(names)
    all_bm = accs + f1s
    if all_bm:
        lo_b, hi_b = min(all_bm), max(all_bm)
        pad_b = max(0.025, (hi_b - lo_b) * 0.25)
        ax1.set_xlim(max(0.0, lo_b - pad_b), min(1.03, hi_b + pad_b))
    ax1.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848")
    ax1.set_title(f"AutoML Classifier Benchmark — {entry['name']}")
    bench_png = fig_to_base64(fig1)

    # 2. Best model confusion matrix chart
    fig2, ax2 = plt.subplots(figsize=(4.4, 3.6))
    style_dark_ax(ax2, fig2)
    im = ax2.imshow(cm, cmap="Blues")
    cls_lbls = [str(c) for c in le.classes_]
    ax2.set_xticks(range(len(cls_lbls)))
    ax2.set_yticks(range(len(cls_lbls)))
    ax2.set_xticklabels(cls_lbls)
    ax2.set_yticklabels(cls_lbls)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center", color="#ffffff" if cm[i, j] > cm.max() / 2 else "#183848", fontsize=11, fontweight="bold")
    fig2.colorbar(im, ax=ax2)
    ax2.set_title(f"Best Model CM ({best_name})")
    cm_png = fig_to_base64(fig2)

    # 3. Top features chart
    fig3, ax3 = plt.subplots(figsize=(6.8, 3.4))
    style_dark_ax(ax3, fig3)
    tp = top_feats[::-1]
    ax3.barh([p["feature"] for p in tp], [p["importance"] for p in tp], color="#c084fc")
    ax3.set_xlabel("Importance")
    ax3.set_title(f"Top Feature Importances — {entry['name']}")
    feat_png = fig_to_base64(fig3)

    # 4. Noise Stress Test across all classifiers (mapped strictly to 58..94%)
    _job_progress(58, "AutoML: running Noise Stress Test across all classifiers…")
    rtok = _job_progress_range.set((58.0, 94.0))
    try:
        noise_res = run_noise_test(RstReq(dataset_id=ds_id))
    finally:
        _job_progress_range.reset(rtok)
    _job_progress(95, "AutoML: compiling final report & recommendations…")

    vc = df.iloc[:, -1].astype(str).value_counts().to_dict()
    ratio = round(max(vc.values()) / max(1, min(vc.values())), 2) if len(vc) > 1 else 1.0
    recs = []
    if ratio > 2.0:
        recs.append(f"Class imbalance detected (ratio {ratio}:1). Consider Balance Classes before training.")
    if bm["results"][0]["accuracy"] < 0.75:
        recs.append("Moderate accuracy (<75%). Try Z-Score scaling, Outlier Removal, or RFE feature selection.")
    else:
        recs.append(f"Strong baseline achieved with {best_name} ({bm['results'][0]['accuracy']*100:.1f}%).")
    recs.append(f"Most noise-robust classifier: {noise_res['most_robust']} (avg noisy acc {noise_res['ranking'][0]['noisy_avg_accuracy']*100:.1f}%, retention {noise_res['ranking'][0]['retention_pct']}%).")
    if df.shape[1] > 20:
        recs.append("High feature count. Consider RFE or Granulation to reduce complexity.")

    result = {
        "is_automl_report": True,
        "dataset": entry["name"],
        "rows": int(df.shape[0]),
        "features": int(df.shape[1] - 1),
        "classes": vc,
        "imbalance_ratio": ratio,
        "benchmark": bm["results"],
        "top_features": top_feats,
        "most_robust": noise_res["most_robust"],
        "noise_ranking": noise_res["ranking"],
        "recommendations": recs,
        "plots": {"benchmark": bench_png, "cm": cm_png, "features": feat_png, "noise": noise_res["plot_png"]},
        "note": note,
    }
    ws.add_model_node(f"AutoML Report ({best_name})", ds_id, result)
    return result


@app.post("/api/analytics/{ds_id}/hypothesis-tests")
def hypothesis_tests(ds_id: int):
    from scipy.stats import f_oneway
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    X, y, le, cols = prepare_xy(entry["df"])
    results = []
    for i, c in enumerate(cols):
        groups = [X[y == cls_idx, i] for cls_idx in range(len(le.classes_)) if (y == cls_idx).sum() > 0]
        if len(groups) >= 2:
            f_stat, p_val = f_oneway(*groups)
            f_val = 0.0 if np.isnan(f_stat) else float(f_stat)
            p_v = 1.0 if np.isnan(p_val) else float(p_val)
        else:
            f_val, p_v = 0.0, 1.0
        results.append({"feature": c, "f_statistic": round(f_val, 3), "p_value": round(p_v, 6), "significant": p_v < 0.05})
    results.sort(key=lambda r: r["p_value"])
    return {"dataset": entry["name"], "tests": results}


@app.post("/api/ml/feature-importance")
def feature_importance(req: RstReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    X, y, _, cols = prepare_xy(entry["df"])
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    pairs = sorted(zip(cols, rf.feature_importances_), key=lambda p: p[1], reverse=True)
    fig, ax = plt.subplots(figsize=(7, max(3.5, len(pairs[:15]) * 0.35)))
    style_dark_ax(ax, fig)
    top = pairs[:15][::-1]
    ax.barh([p[0] for p in top], [p[1] for p in top], color="#38bdf8")
    ax.set_title(f"Feature Importance — {entry['name']}")
    ax.set_xlabel("Importance")
    return {
        "dataset": entry["name"],
        "importances": [{"feature": f, "importance": round(float(v), 5)} for f, v in pairs],
        "plot_png": fig_to_base64(fig),
        "note": note,
    }


# ─── Routes: Rough Set Theory (RST) ─────────────────────────────────────────

@app.post("/api/rst/analyze")
def rst_analyze(req: RstReq):
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    df = entry["df"].copy()
    attrs = list(df.columns[:-1])
    dec = df.columns[-1]

    def pos_region_size(sub_attrs):
        if not sub_attrs:
            return 0
        grp = df.groupby(sub_attrs)[dec].nunique()
        consistent = grp[grp == 1].index
        return int(df.set_index(sub_attrs).index.isin(consistent).sum())

    total = len(df)
    full_pos = pos_region_size(attrs)
    gamma = round(full_pos / max(1, total), 4)
    core = []
    significance = {}
    for a in attrs:
        without = [x for x in attrs if x != a]
        g_without = pos_region_size(without) / max(1, total)
        sig = round(gamma - g_without, 4)
        significance[a] = sig
        if sig > 0:
            core.append(a)
    # Greedy reduct
    reduct = list(core)
    remaining = [a for a in attrs if a not in reduct]
    while pos_region_size(reduct) < full_pos and remaining:
        best_a = max(remaining, key=lambda a: pos_region_size(reduct + [a]))
        reduct.append(best_a)
        remaining.remove(best_a)

    # Extract top consistent decision rules from the reduct
    rules = []
    if reduct:
        grouped = df.groupby(reduct + [dec]).size().reset_index(name="support")
        totals = df.groupby(reduct).size().reset_index(name="total")
        merged_r = grouped.merge(totals, on=reduct)
        merged_r["confidence"] = (merged_r["support"] / merged_r["total"]).round(3)
        merged_r = merged_r.sort_values(["confidence", "support"], ascending=False).head(25)
        for _, row in merged_r.iterrows():
            cond = " AND ".join(f"{a}={row[a]}" for a in reduct[:6])
            if len(reduct) > 6:
                cond += " ..."
            rules.append({
                "condition": cond,
                "decision": str(row[dec]),
                "support": int(row["support"]),
                "confidence": float(row["confidence"]),
            })

    return {
        "dataset": entry["name"],
        "rows": int(total),
        "attributes": len(attrs),
        "gamma": gamma,
        "positive_region_size": full_pos,
        "core": core,
        "reduct": reduct,
        "significance": significance,
        "rules": rules,
        "note": note,
    }


@app.post("/api/rst/rules")
def run_decision_rules(req: DecisionRulesReq):
    from web.decision_rules import induce_decision_rules
    ds_id, note = ws.resolve_id(req.dataset_id)
    entry = ws.datasets[ds_id]
    df = entry.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="Selected node does not contain a dataset.")
    try:
        res = induce_decision_rules(
            df,
            method=req.method,
            bins=req.bins,
            max_len=req.max_len,
            max_rules=max(50, min(int(req.max_rules), 2000)),
            timeout_s=max(1.0, min(float(req.timeout_s), 15.0)),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    spec = res.pop("_spec", None)
    res["is_decision_rules"] = True
    res["dataset"] = entry["name"]
    res["note"] = note
    majority_cls = str(df.iloc[:, -1].fillna("?").astype(str).value_counts().index[0])
    all_rules = res["rules"]
    res_display = dict(res)
    res_display["rules"] = all_rules[:200]
    ws.add_history({"action": f"rules_{res['method']}", "dataset": entry["name"], "n_rules": res["n_rules"]})
    node_id = ws.add_model_node(f"Rules: {res['method'].upper()} ({res['n_rules']})", ds_id, res_display)
    ws.datasets[node_id]["rules_artifact"] = {
        "rules": all_rules,
        "disc_spec": spec,
        "majority_cls": majority_cls,
        "method": res["method"],
        "train_name": entry["name"],
    }
    return res_display


@app.post("/api/rst/rules/classify")
def classify_with_rules_node(req: ClassifyWithRulesReq):
    from web.decision_rules import classify_with_existing_rules
    if req.rules_node_id not in ws.datasets or req.test_dataset_id not in ws.datasets:
        raise HTTPException(status_code=404, detail="Rules node or test dataset not found.")
    r_entry = ws.datasets[req.rules_node_id]
    te_entry = ws.datasets[req.test_dataset_id]
    art = r_entry.get("rules_artifact")
    if not art:
        raise HTTPException(status_code=400, detail="Selected node does not contain stored decision rules.")
    te_df = te_entry.get("df")
    if te_df is None:
        raise HTTPException(status_code=400, detail="Target test node must be a dataset, not a model node.")
    out = classify_with_existing_rules(art["rules"], art["disc_spec"], art["majority_cls"], te_df)
    y_true_lbl = te_df.iloc[:, -1].astype(str).tolist()
    y_pred_lbl = out["y_pred_labels"]
    all_labels = sorted(set(y_true_lbl) | set(y_pred_lbl))
    acc = round(float(accuracy_score(y_true_lbl, y_pred_lbl)), 4)
    f1 = round(float(f1_score(y_true_lbl, y_pred_lbl, average="weighted", zero_division=0)), 4)
    cm = confusion_matrix(y_true_lbl, y_pred_lbl, labels=all_labels).tolist()
    clf_label = f"RULES-{art['method'].upper()}"
    result = {
        "train_dataset": f"#{r_entry['id']} {r_entry['name']}",
        "test_dataset": te_entry["name"],
        "classifier": clf_label,
        "accuracy": acc,
        "f1_weighted": f1,
        "confusion_matrix": cm,
        "classes": all_labels,
        "unmatched_count": out["unmatched_count"],
        "unmatched_pct": out["unmatched_pct"],
        "note": (
            f"Classified #{te_entry['id']} ({te_entry['name']}) using {len(art['rules'])} pre-generated "
            f"{art['method'].upper()} rules from #{r_entry['id']} (unmatched: {out['unmatched_count']}/{len(y_pred_lbl)}, "
            f"{out['unmatched_pct']}%, fallback='{out['majority_fallback']}')."
        ),
    }
    ws.add_history({"action": "classify_rules", "rules": r_entry["name"], "test": te_entry["name"], "accuracy": acc, "f1": f1})
    ws.add_model_node(f"Classify: {clf_label}", te_entry["id"], result, parent_ids=[req.rules_node_id, req.test_dataset_id])
    return result


# ─── Routes: Analytics Plots ────────────────────────────────────────────────

@app.get("/api/analytics/{ds_id}/plot/{plot_type}")
def analytics_plot(ds_id: int, plot_type: str):
    if ds_id not in ws.datasets:
        raise HTTPException(status_code=404, detail=f"Dataset {ds_id} not found.")
    entry = ws.datasets[ds_id]
    df = entry["df"]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    style_dark_ax(ax, fig)

    if plot_type == "corr_heatmap":
        num = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        corr = num.corr().fillna(0)
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr.columns)
        fig.colorbar(im, ax=ax)
        ax.set_title(f"Correlation Heatmap — {entry['name']}")
    elif plot_type == "pca":
        X, y, le, _ = prepare_xy(df)
        X_scaled = StandardScaler().fit_transform(X)
        pca = PCA(n_components=2).fit_transform(X_scaled)
        for cls_idx, cls_name in enumerate(le.classes_):
            mask = y == cls_idx
            ax.scatter(pca[mask, 0], pca[mask, 1], label=str(cls_name), alpha=0.8, s=28)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848")
        ax.set_title(f"PCA 2D — {entry['name']}")
    elif plot_type == "class_dist":
        vc = df.iloc[:, -1].astype(str).value_counts()
        ax.bar(vc.index, vc.values, color="#6366f1")
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_title(f"Class Distribution — {entry['name']}")
    elif plot_type == "histogram":
        num = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
        if num.shape[1] == 0:
            raise HTTPException(status_code=400, detail="No numeric attributes.")
        col = num.columns[0]
        ax.hist(num[col].dropna(), bins=20, color="#22d3ee", edgecolor="#0f172a")
        ax.set_xlabel(str(col))
        ax.set_ylabel("Frequency")
        ax.set_title(f"Histogram ({col}) — {entry['name']}")
    elif plot_type == "learning_curve":
        X, y, _, _ = prepare_xy(df)
        sizes, tr_scores, te_scores = learning_curve(
            RandomForestClassifier(n_estimators=50, random_state=42), X, y, cv=3, train_sizes=np.linspace(0.2, 1.0, 5)
        )
        ax.plot(sizes, tr_scores.mean(axis=1), "o-", color="#22c55e", label="Train")
        ax.plot(sizes, te_scores.mean(axis=1), "o-", color="#38bdf8", label="CV Validation")
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Accuracy")
        ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848")
        ax.set_title(f"Learning Curve — {entry['name']}")
    elif plot_type == "roc":
        X, y, le, _ = prepare_xy(df)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
        clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)
        if len(le.classes_) == 2:
            fpr, tpr, _ = roc_curve(y_te, probs[:, 1])
            ax.plot(fpr, tpr, color="#38bdf8", label=f"AUC = {auc(fpr, tpr):.3f}")
        else:
            yb = label_binarize(y_te, classes=range(len(le.classes_)))
            for i, cls in enumerate(le.classes_):
                if i < yb.shape[1]:
                    fpr, tpr, _ = roc_curve(yb[:, i], probs[:, i])
                    ax.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.2f})")
        ax.plot([0, 1], [0, 1], "--", color="#64748b")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848")
        ax.set_title(f"ROC Curves — {entry['name']}")
    elif plot_type == "tsne":
        from sklearn.manifold import TSNE
        X, y, le, _ = prepare_xy(df)
        X_s = StandardScaler().fit_transform(X)
        if len(X_s) > 400:
            X_s, y = X_s[:400], y[:400]
        perp = min(30, max(5, len(X_s) // 4))
        emb = TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(X_s)
        for cls_idx, cls_name in enumerate(le.classes_):
            mask = y == cls_idx
            ax.scatter(emb[mask, 0], emb[mask, 1], label=str(cls_name), alpha=0.8, s=26)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848")
        ax.set_title(f"t-SNE 2D Embedding — {entry['name']}")
    elif plot_type == "calibration":
        from sklearn.calibration import calibration_curve
        X, y, le, _ = prepare_xy(df)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
        y_bin = (y_te == 1).astype(int) if len(le.classes_) == 2 else (y_te == y_te[0]).astype(int)
        clf = RandomForestClassifier(n_estimators=80, random_state=42).fit(X_tr, y_tr)
        prob = clf.predict_proba(X_te)[:, 1 if len(le.classes_) == 2 else 0]
        frac_pos, mean_pred = calibration_curve(y_bin, prob, n_bins=8)
        ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfectly calibrated")
        ax.plot(mean_pred, frac_pos, "o-", color="#38bdf8", label="Random Forest")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848")
        ax.set_title(f"Calibration Curve — {entry['name']}")
    elif plot_type == "permutation_importance":
        from sklearn.inspection import permutation_importance
        X, y, _, cols = prepare_xy(df)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
        clf = RandomForestClassifier(n_estimators=60, random_state=42).fit(X_tr, y_tr)
        perm = permutation_importance(clf, X_te, y_te, n_repeats=5, random_state=42)
        pairs = sorted(zip(cols, perm.importances_mean), key=lambda p: p[1], reverse=True)[:15][::-1]
        ax.barh([p[0] for p in pairs], [p[1] for p in pairs], color="#22c55e")
        ax.set_xlabel("Mean accuracy decrease")
        ax.set_title(f"Permutation Importance (XAI) — {entry['name']}")
    elif plot_type == "pdp":
        from sklearn.inspection import PartialDependenceDisplay
        X, y, le, cols = prepare_xy(df)
        clf = RandomForestClassifier(n_estimators=50, random_state=42).fit(X, y)
        top_idx = int(np.argmax(clf.feature_importances_))
        target_cls = str(le.classes_[0])
        ax.set_facecolor("#ffffff")
        PartialDependenceDisplay.from_estimator(clf, X, features=[top_idx], feature_names=cols, ax=ax, target=0)
        ax.set_xlabel(f"Feature value: {cols[top_idx]} (most important feature)", color="#0f172a", fontsize=10)
        ax.set_ylabel(f"Avg. predicted probability of class '{target_cls}'", color="#0f172a", fontsize=10)
        ax.tick_params(colors="#0f172a")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_title(
            f"Partial Dependence — how changing '{cols[top_idx]}' affects P(class='{target_cls}')",
            color="#0f172a",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
    elif plot_type == "surrogate_tree":
        from sklearn.tree import plot_tree
        X, y, le, cols = prepare_xy(df)
        fig.set_size_inches(11.5, 6.2)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#f1f5f9")
        tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
        plot_tree(
            tree,
            feature_names=cols,
            class_names=[str(c) for c in le.classes_],
            filled=True,
            rounded=True,
            impurity=False,
            proportion=True,
            fontsize=8,
            ax=ax,
        )
        ax.set_title(f"Surrogate Decision Tree (depth=3) — {entry['name']}", color="#183848", fontsize=12, pad=10)
    elif plot_type == "shap_summary":
        X, y, _, cols = prepare_xy(df)
        clf = RandomForestClassifier(n_estimators=60, random_state=42).fit(X, y)
        sample_X = X[:min(120, len(X))]
        try:
            import shap
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(sample_X)
            arr = sv[1] if isinstance(sv, list) and len(sv) > 1 else (sv[0] if isinstance(sv, list) else sv)
            if arr.ndim == 3:
                arr = np.abs(arr).mean(axis=2)
            imp = np.abs(arr).mean(axis=0)
            title = f"SHAP Summary (mean |SHAP|) — {entry['name']}"
        except Exception:
            imp = clf.feature_importances_
            title = f"Feature Impact Summary (SHAP fallback) — {entry['name']}"
        pairs = sorted(zip(cols, imp), key=lambda p: float(p[1]), reverse=True)[:15][::-1]
        ax.barh([p[0] for p in pairs], [float(p[1]) for p in pairs], color="#c084fc")
        ax.set_xlabel("Mean |Impact|")
        ax.set_title(title)
    elif plot_type == "shap_values":
        X, y, _, cols = prepare_xy(df)
        clf = RandomForestClassifier(n_estimators=60, random_state=42).fit(X, y)
        sample_X = X[:min(120, len(X))]
        X_df_sample = pd.DataFrame(sample_X, columns=cols)
        plt.close(fig)
        try:
            import shap
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(sample_X)
            arr = sv[1] if isinstance(sv, list) and len(sv) > 1 else (sv[0] if isinstance(sv, list) else sv)
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            shap.summary_plot(arr, X_df_sample, max_display=12, show=False, plot_size=(8.5, 5.2))
            fig = plt.gcf()
            fig.patch.set_facecolor("#f8fafc")
            fig.suptitle(f"Shapley Values (SHAP Beeswarm) — {entry['name']}", fontsize=12, fontweight="bold", y=0.99)
        except Exception:
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            style_dark_ax(ax, fig)
            pairs = sorted(zip(cols, clf.feature_importances_), key=lambda p: float(p[1]), reverse=True)[:12][::-1]
            ax.barh([p[0] for p in pairs], [float(p[1]) for p in pairs], color="#c084fc")
            ax.set_title(f"Feature Importance (SHAP fallback) — {entry['name']}")
    elif plot_type == "shap_dependence":
        X, y, _, cols = prepare_xy(df)
        clf = RandomForestClassifier(n_estimators=60, random_state=42).fit(X, y)
        top_idx = int(np.argmax(clf.feature_importances_))
        sample_X = X[:min(150, len(X))]
        try:
            import shap
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(sample_X)
            arr = sv[1] if isinstance(sv, list) and len(sv) > 1 else (sv[0] if isinstance(sv, list) else sv)
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            y_vals = arr[:, top_idx]
            ylabel = "SHAP value"
        except Exception:
            y_vals = clf.predict_proba(sample_X)[:, 0] if hasattr(clf, "predict_proba") else clf.predict(sample_X)
            ylabel = "Model output (class 0 prob.)"
        sc = ax.scatter(sample_X[:, top_idx], y_vals, c=y[:len(sample_X)], cmap="cool", alpha=0.8, s=26)
        fig.colorbar(sc, ax=ax, label="Class")
        ax.set_xlabel(cols[top_idx])
        ax.set_ylabel(ylabel)
        ax.set_title(f"SHAP Dependence ({cols[top_idx]}) — {entry['name']}")
    elif plot_type == "lime_local":
        X, y, le, cols = prepare_xy(df)
        clf = RandomForestClassifier(n_estimators=60, random_state=42).fit(X, y)
        x0 = X[0]
        try:
            from lime.lime_tabular import LimeTabularExplainer
            expl = LimeTabularExplainer(X, feature_names=cols, class_names=[str(c) for c in le.classes_], mode="classification")
            exp = expl.explain_instance(x0, clf.predict_proba, num_features=min(10, len(cols)))
            items = exp.as_list()[::-1]
            labels = [k for k, _ in items]
            vals = [float(v) for _, v in items]
            title = f"LIME Local Explanation (instance #0) — {entry['name']}"
        except Exception:
            stds = np.maximum(1e-6, np.std(X, axis=0))
            means = np.mean(X, axis=0)
            contrib = ((x0 - means) / stds) * clf.feature_importances_
            pairs = sorted(zip(cols, contrib), key=lambda p: abs(p[1]), reverse=True)[:10][::-1]
            labels = [p[0] for p in pairs]
            vals = [float(p[1]) for p in pairs]
            title = f"Local Contribution (instance #0) — {entry['name']}"
        colors = ["#22c55e" if v >= 0 else "#ef4444" for v in vals]
        ax.barh(labels, vals, color=colors)
        ax.axvline(0, color="#64748b", linewidth=1)
        ax.set_xlabel("Local contribution")
        ax.set_title(title)
    elif plot_type == "quartile_heatmap":
        num = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        q = num.quantile([0.25, 0.5, 0.75]).T
        q_norm = (q - q.min(axis=1).values[:, None]) / np.maximum(1e-9, (q.max(axis=1) - q.min(axis=1)).values[:, None])
        im = ax.imshow(q_norm.values[:15], cmap="viridis", aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Q1 (25%)", "Q2 (50%)", "Q3 (75%)"])
        ax.set_yticks(range(min(15, len(q_norm.index))))
        ax.set_yticklabels(list(q_norm.index)[:15])
        fig.colorbar(im, ax=ax)
        ax.set_title(f"Quartile Heatmap — {entry['name']}")
    elif plot_type == "skew_kurtosis":
        num = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        sk = num.skew().fillna(0).iloc[:15]
        ku = num.kurtosis().fillna(0).iloc[:15]
        idx = np.arange(len(sk))
        ax.bar(idx - 0.18, sk.values, width=0.36, color="#38bdf8", label="Skewness")
        ax.bar(idx + 0.18, ku.values, width=0.36, color="#f59e0b", label="Kurtosis")
        ax.set_xticks(idx)
        ax.set_xticklabels(list(sk.index), rotation=45, ha="right")
        ax.legend(facecolor="#ffffff", edgecolor="#cbd5e1", labelcolor="#183848")
        ax.set_title(f"Skewness & Kurtosis — {entry['name']}")
    elif plot_type == "rst_entropy_map":
        num = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        dec = df.iloc[:, -1].astype(str)
        entropies = []
        for c in num.columns[:15]:
            binned = pd.cut(num[c].fillna(0), bins=5, labels=False, duplicates="drop")
            ct = pd.crosstab(binned, dec, normalize="index")
            h = -(ct.values * np.log2(np.clip(ct.values, 1e-12, 1))).sum(axis=1).mean()
            entropies.append((c, float(h)))
        entropies.sort(key=lambda p: p[1])
        ax.barh([p[0] for p in entropies], [p[1] for p in entropies], color="#a78bfa")
        ax.set_xlabel("Conditional Entropy H(D|a) — lower is better")
        ax.set_title(f"RST Information Entropy Map — {entry['name']}")
    elif plot_type == "rst_discernibility":
        X, y, _, _ = prepare_xy(df)
        n = min(40, len(X))
        Xs, ys = StandardScaler().fit_transform(X[:n]), y[:n]
        dist = np.linalg.norm(Xs[:, None, :] - Xs[None, :, :], axis=2)
        same_cls = (ys[:, None] == ys[None, :])
        dist[same_cls] = 0
        im = ax.imshow(dist, cmap="inferno")
        fig.colorbar(im, ax=ax)
        ax.set_title(f"RST Discernibility Matrix (first {n} objects) — {entry['name']}")
    else:
        plt.close(fig)
        raise HTTPException(status_code=400, detail=f"Unknown plot_type '{plot_type}'.")

    fc = "#ffffff"
    return {"plot_type": plot_type, "png": fig_to_base64(fig, facecolor=fc)}


# ─── Routes: AI Assistant ───────────────────────────────────────────────────

WEB_TOOLS_SCHEMA = [
    {"type": "function", "function": {"name": "list_data_files", "description": "Lists available dataset files in DATA/."}},
    {"type": "function", "function": {"name": "load_data_file", "description": "Loads a dataset file from DATA/ into the workspace.", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]}}},
    {"type": "function", "function": {"name": "get_loaded_datasets", "description": "Lists all datasets and model nodes loaded in the workspace."}},
    {"type": "function", "function": {"name": "split_dataset", "description": "Splits a dataset into train and test nodes.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "test_size": {"type": "number", "description": "Fraction for test set (default 0.3)."}}}}},
    {"type": "function", "function": {"name": "dataset_op", "description": "Runs a dataset operation: balance, dedup, sample, filter, merge, rename, or delete.", "parameters": {"type": "object", "properties": {"op": {"type": "string", "enum": ["balance", "dedup", "sample", "filter", "merge", "rename", "delete"]}, "dataset_id": {"type": "integer"}, "second_dataset_id": {"type": "integer"}, "fraction": {"type": "number"}, "class_value": {"type": "string"}, "new_name": {"type": "string"}}, "required": ["op"]}}},
    {"type": "function", "function": {"name": "run_train_test", "description": "Trains and evaluates a classifier using a single dataset split.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "clf_name": {"type": "string"}, "test_size": {"type": "number"}}}}},
    {"type": "function", "function": {"name": "classify_pair", "description": "Trains on train_dataset_id and classifies test_dataset_id. Supports standard classifiers and CSG, CSG-B, CSG-EPS. Automatically aligns preprocessing and runs integrity/leakage checks.", "parameters": {"type": "object", "properties": {"train_dataset_id": {"type": "integer"}, "test_dataset_id": {"type": "integer"}, "clf_name": {"type": "string", "description": "e.g. 'random forest', 'csg', 'csg-b', 'csg-eps', 'svm', 'knn', 'logistic regression', 'decision tree', 'gradient boosting', 'naive bayes'"}}, "required": ["train_dataset_id", "test_dataset_id"]}}},
    {"type": "function", "function": {"name": "run_cross_validation", "description": "Runs stratified k-fold cross validation.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "clf_name": {"type": "string"}, "k": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "run_loo", "description": "Runs Leave-One-Out validation (for datasets <= 250 rows).", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "clf_name": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "run_benchmark", "description": "Benchmarks all 10 classifiers (7 sklearn + CSG, CSG-B, CSG-EPS).", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "test_size": {"type": "number"}}}}},
    {"type": "function", "function": {"name": "run_automl_report", "description": "Runs a full AutoML report (benchmark, imbalance ratio, top features, noise stress test, recommendations).", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "run_rfe", "description": "Runs Recursive Feature Elimination and returns accuracy vs feature count.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "run_noise_test", "description": "Runs Gaussian Noise Stress Test across all 10 classifiers and identifies the most robust one.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "run_whatif", "description": "Runs What-If prediction simulator on a dataset with optional feature value overrides.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "clf_name": {"type": "string"}, "values": {"type": "object"}}}}},
    {"type": "function", "function": {"name": "run_hypothesis_tests", "description": "Runs per-feature ANOVA F-tests across classes.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "run_feature_importance", "description": "Computes Random Forest feature importances.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "run_preprocessing", "description": "Preprocesses a dataset (minmax, zscore, discretize) and stores fitted transform for auto-alignment.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "method": {"type": "string", "enum": ["minmax", "zscore", "discretize"]}, "bins": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "run_outlier_detection", "description": "Removes outliers via Isolation Forest.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "contamination": {"type": "number"}}}}},
    {"type": "function", "function": {"name": "cgran_granulate", "description": "Granulates a dataset using c-Granules / ERGR modes (STD, CD, HOM, I-NOV, I-REL, I-GUARD, I-ADAPT, I-CM, I-LISTEN).", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "mode": {"type": "string", "enum": ["STD", "CD", "HOM", "I-NOV", "I-REL", "I-GUARD", "I-ADAPT", "I-CM", "I-LISTEN"]}, "radius": {"type": "number"}, "shared": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "cgran_ensemble", "description": "Runs ERGR granule committee ensemble ONCE and returns ALL 4 aggregation operators (AVG, PL, POSS-S, SPA) together in a single call — do NOT call it separately for each operator. Supports any of the 9 granulation modes and 4 CSG variants (CSG, CSG-M, CSG-B, CSG-EPS).", "parameters": {"type": "object", "properties": {"train_dataset_id": {"type": "integer"}, "test_dataset_id": {"type": "integer"}, "mode": {"type": "string", "enum": ["STD", "CD", "HOM", "I-NOV", "I-REL", "I-GUARD", "I-ADAPT", "I-CM", "I-LISTEN"]}, "csg_variant": {"type": "string", "enum": ["CSG", "CSG-M", "CSG-B", "CSG-EPS"]}, "n_seeds": {"type": "integer"}, "radius": {"type": "number"}, "memory": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "cgran_compare_all", "description": "Compares all 9 granulation methods with ensemble accuracy, reduction, purity, and iteration curves.", "parameters": {"type": "object", "properties": {"train_dataset_id": {"type": "integer"}, "n_seeds": {"type": "integer"}, "radius": {"type": "number"}, "memory": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "cgran_radius_sweep", "description": "Sweeps fixed-radius methods (STD vs CD) across radii 0.2..0.95 (Balanced Accuracy, Reduction, Combined Score).", "parameters": {"type": "object", "properties": {"train_dataset_id": {"type": "integer"}, "memory": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "cgran_interactivity_study", "description": "Compares base methods (HOM, CD, STD) against their interactive and CSG-B variants.", "parameters": {"type": "object", "properties": {"train_dataset_id": {"type": "integer"}, "n_seeds": {"type": "integer"}, "memory": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "run_granulation", "description": "Alias for classic bin granulation.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}, "gran_type": {"type": "string", "enum": ["standard", "cd"]}, "bins": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "run_rst_analysis", "description": "Computes Rough Set Theory gamma, core, reduct, and attribute significance.", "parameters": {"type": "object", "properties": {"dataset_id": {"type": "integer"}}}}},
]


@app.post("/api/ai/chat")
def ai_chat(req: ChatReq):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return {
            "reply": "OPENAI_API_KEY is not configured in .env. You can still use all features manually from the web interface.",
            "tools_used": [],
        }

    if not ws.ai_messages:
        kb_text = ""
        kb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "KNOWLEDGE_BASE.md")
        if os.path.isfile(kb_path):
            try:
                kb_text = open(kb_path, "r", encoding="utf-8").read()
            except Exception:
                kb_text = ""
        ws.ai_messages.append({
            "role": "system",
            "content": (
                "You are Granula Web AI. You can execute ANY modeling, preprocessing, dataset operation, "
                "c-Granules/ERGR granulation (STD, CD, HOM, I-NOV, I-REL, I-GUARD, I-ADAPT, I-CM, I-LISTEN), "
                "CSG classifier (CSG, CSG-M, CSG-B, CSG-EPS), AutoML, RFE, Noise Stress Test, What-If, and ANOVA pipeline. "
                "EMULATE MANUAL WORKSPACE CREATION: for atomic multi-step workflows, always split FIRST (split_dataset), then apply granulation "
                "(cgran_granulate), preprocessing (run_preprocessing), balancing (dataset_op balance), or outlier removal "
                "(run_outlier_detection) ONLY on the train node, and finally evaluate on the untouched test node via classify_pair. "
                "When the user asks to compare specific granulation methods (e.g. CD, STD, HOM) with a specific classifier "
                "(e.g. SVM, RF, KNN), run the atomic workflow: split_dataset -> cgran_granulate for each method on train_id -> "
                "classify_pair on test_id (plus optional raw train_id baseline), then present a comparison table. "
                "When the user asks broadly for a full comparison or built-in study (without restricting to a specific external classifier), "
                "actively consider the all-in-one tools: cgran_compare_all (Compare granulation methods), cgran_radius_sweep, "
                "cgran_interactivity_study, run_benchmark, run_automl_report, or run_noise_test — you do NOT need to call split_dataset "
                "before these all-in-one tools, as they handle their own internal splitting/evaluation. "
                "When the user names a dataset that is not yet loaded, ALWAYS call list_data_files first instead of guessing an extension like .csv (e.g. heart is heart.dat). "
                "Do not call the same modeling tool twice with identical parameters in a single turn. "
                "Never use the Polish word 'granulat' — always use 'granula' / 'granule'. "
                "Reply in the user's language. When the user omits parameters (dataset_id, clf_name, test_size, k, mode, radius, n_seeds, etc.), "
                "ALWAYS use sensible defaults and explicitly tell the user which defaults were used."
                + (f"\n\nAPPLICATION KNOWLEDGE BASE:\n{kb_text}" if kb_text else "")
            ),
        })
    ws.ai_messages.append({"role": "user", "content": req.message})
    client = OpenAI(api_key=api_key)
    tools_used = []
    seen_calls: Dict[str, Any] = {}

    def _strip_png(obj):
        if isinstance(obj, dict):
            return {k: ("[image omitted]" if k.endswith("_png") or k == "plots" else _strip_png(v)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_strip_png(x) for x in obj]
        return obj

    def _sanitize_ai_messages(msgs):
        out = []
        i = 0
        while i < len(msgs):
            m = msgs[i]
            tcs = m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)
            if tcs:
                expected = {tc["id"] if isinstance(tc, dict) else tc.id for tc in tcs}
                j = i + 1
                got = set()
                while j < len(msgs):
                    nm = msgs[j]
                    nrole = nm.get("role") if isinstance(nm, dict) else getattr(nm, "role", None)
                    if nrole != "tool":
                        break
                    tid = nm.get("tool_call_id") if isinstance(nm, dict) else getattr(nm, "tool_call_id", None)
                    if tid:
                        got.add(tid)
                    j += 1
                if not expected.issubset(got):
                    i = j
                    continue
                out.extend(msgs[i:j])
                i = j
            else:
                out.append(m)
                i += 1
        return out

    ws.ai_messages = _sanitize_ai_messages(ws.ai_messages)

    ai_model = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    extra_kw: Dict[str, Any] = {}
    re_eff = os.getenv("OPENAI_REASONING_EFFORT")
    if re_eff:
        extra_kw["reasoning_effort"] = re_eff
    elif not ai_model.startswith(("gpt-4", "gpt-3.5")):
        extra_kw["reasoning_effort"] = "none"

    for _ in range(12):
        resp = client.chat.completions.create(
            model=ai_model,
            messages=ws.ai_messages,
            tools=WEB_TOOLS_SCHEMA,
            tool_choice="auto",
            **extra_kw,
        )
        msg = resp.choices[0].message
        ws.ai_messages.append(msg)
        if not msg.tool_calls:
            return {"reply": msg.content or "", "tools_used": tools_used}

        for tc in msg.tool_calls:
            fn = tc.function.name
            try:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                dedup_key = f"{fn}:{json.dumps(args, sort_keys=True)}"
                if fn != "list_data_files" and fn != "get_loaded_datasets" and dedup_key in seen_calls:
                    out = seen_calls[dedup_key]
                    ws.ai_messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn,
                        "content": json.dumps(_strip_png(out), ensure_ascii=False),
                    })
                    continue
                tools_used.append(fn)
                if fn == "list_data_files":
                    out = list_data_files()
                elif fn == "load_data_file":
                    req_fn = str(args.get("filename", "")).strip()
                    available = list_data_files().get("files", [])
                    if req_fn not in available:
                        stem = os.path.splitext(req_fn)[0].lower()
                        exact_stem = [f for f in available if os.path.splitext(f)[0].lower() == stem]
                        partial = [f for f in available if stem and stem in f.lower()]
                        if len(exact_stem) == 1:
                            req_fn = exact_stem[0]
                        elif len(partial) == 1:
                            req_fn = partial[0]
                        elif exact_stem:
                            req_fn = exact_stem[0]
                    out = load_dataset(LoadFileReq(filename=req_fn))
                elif fn == "get_loaded_datasets":
                    out = list_datasets()
                elif fn == "split_dataset":
                    ds_id, note = ws.resolve_id(args.get("dataset_id"))
                    out = {"result": split_dataset(ds_id, SplitReq(test_size=args.get("test_size", 0.3))), "note": note}
                elif fn == "dataset_op":
                    op = args.get("op")
                    ds_id, note = ws.resolve_id(args.get("dataset_id"))
                    if op == "balance":
                        out = {"result": balance_dataset(ds_id), "note": note}
                    elif op == "dedup":
                        out = {"result": dedup_dataset(ds_id), "note": note}
                    elif op == "sample":
                        out = {"result": sample_dataset(ds_id, SampleReq(fraction=args.get("fraction", 0.5))), "note": note}
                    elif op == "filter":
                        out = {"result": filter_dataset(ds_id, FilterReq(class_value=str(args.get("class_value", "")))), "note": note}
                    elif op == "merge":
                        out = merge_datasets(MergeReq(dataset_id_1=ds_id, dataset_id_2=int(args["second_dataset_id"])))
                    elif op == "rename":
                        out = rename_dataset(ds_id, RenameReq(name=args.get("new_name", f"DS-{ds_id}")))
                    elif op == "delete":
                        out = delete_dataset(ds_id)
                    else:
                        out = {"error": f"Unknown dataset_op: {op}"}
                elif fn == "run_train_test":
                    out = run_train_test(TrainTestReq(**args))
                elif fn == "classify_pair":
                    out = classify_pair(ClassifyPairReq(**args))
                elif fn == "run_cross_validation":
                    out = run_cross_val(CrossValReq(**args))
                elif fn == "run_loo":
                    out = run_loo(LooReq(**args))
                elif fn == "run_benchmark":
                    out = run_benchmark(BenchmarkReq(**args))
                elif fn == "run_automl_report":
                    out = automl_report(RstReq(dataset_id=args.get("dataset_id")))
                elif fn == "run_rfe":
                    out = run_rfe(RstReq(dataset_id=args.get("dataset_id")))
                elif fn == "run_noise_test":
                    out = run_noise_test(RstReq(dataset_id=args.get("dataset_id")))
                elif fn == "run_whatif":
                    out = run_whatif(WhatIfReq(**args))
                elif fn == "run_hypothesis_tests":
                    ds_id, note = ws.resolve_id(args.get("dataset_id"))
                    out = {"result": hypothesis_tests(ds_id), "note": note}
                elif fn == "run_feature_importance":
                    out = feature_importance(RstReq(dataset_id=args.get("dataset_id")))
                elif fn == "run_preprocessing":
                    ds_id, note = ws.resolve_id(args.get("dataset_id"))
                    out = {"result": preprocess_dataset(ds_id, PreprocessReq(method=args.get("method", "minmax"), bins=args.get("bins", 5))), "note": note}
                elif fn == "run_outlier_detection":
                    ds_id, note = ws.resolve_id(args.get("dataset_id"))
                    out = {"result": remove_outliers(ds_id, OutliersReq(contamination=args.get("contamination", 0.05))), "note": note}
                elif fn == "cgran_granulate":
                    out = cgran_granulate(CGranReq(**args))
                elif fn == "cgran_ensemble":
                    out = cgran_ensemble(CGranEnsembleReq(**args))
                elif fn == "cgran_compare_all":
                    out = cgran_compare_all(CGranEnsembleReq(**args))
                elif fn == "cgran_radius_sweep":
                    out = cgran_radius_sweep(CGranEnsembleReq(**args))
                elif fn == "cgran_interactivity_study":
                    out = cgran_interactivity_study(CGranEnsembleReq(**args))
                elif fn == "run_granulation":
                    ds_id, note = ws.resolve_id(args.get("dataset_id"))
                    out = {"result": granulate_dataset(ds_id, GranulateReq(gran_type=args.get("gran_type", "standard"), bins=args.get("bins", 5))), "note": note}
                elif fn == "run_rst_analysis":
                    out = rst_analyze(RstReq(**args))
                else:
                    out = {"error": f"Unknown tool: {fn}"}
                seen_calls[dedup_key] = out
            except Exception as e:
                out = {"error": str(e)}

            ws.ai_messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": fn,
                "content": json.dumps(_strip_png(out), ensure_ascii=False),
            })

    return {"reply": "Reached maximum number of tool call iterations.", "tools_used": tools_used}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web.server:app", host="127.0.0.1", port=8000, reload=True)
