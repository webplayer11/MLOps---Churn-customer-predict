"""Dự đoán, đánh giá và huấn luyện lại Telco Churn bằng các tệp trên máy."""

import argparse
import hashlib
import io
import json
import logging
import os
import re
import shutil
import signal
import sqlite3
import tempfile
import time
import zipfile
from contextlib import closing, contextmanager
from datetime import date, datetime, timezone
from importlib import metadata
from pathlib import Path
from threading import Event

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from lightgbm.basic import LightGBMError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from artifact_storage import ArtifactStore
from job_store import INITIAL_MODEL_REQUIRED, JOB_ID, RELEASE_NAME, job_key, queue_json, score_run_info
from model_switch import switch_once

DEFAULT_ROOT = Path(__file__).resolve().parent.parent.parent / "Mlops"
DEFAULT_RELEASE = "lightgbm16-v1"
TRAIN_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
INITIAL_MODEL_FILE = "initial_model.json"
LOGGER = logging.getLogger(__name__)

COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "MonthlyCharges", "TotalCharges",
]
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = [c for c in COLS if c not in NUM]
ENV_PACKAGES = ("lightgbm", "scikit-learn", "pandas", "numpy", "scipy", "joblib")

DEFAULT_MONITOR_CONFIG = {
    "psi_limit": 0.20,
    "min_batch": 100,
    "min_positive": 50,
    "recall_drop": 0.05,
    "ap_drop": 0.05,
    "min_coverage": 1.0,
}


def get_env_versions():
    return {p: metadata.version(p) for p in ENV_PACKAGES}


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")
    save_json(temporary, payload)
    # Windows có thể khóa tệp trong lúc giao diện đang đọc trạng thái.
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def stage_for(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".staging-", dir=dest.parent))


def read_csv_file(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp CSV: {path}")
    return read_csv_bytes(path.read_bytes())


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError as err:
        raise ValueError("Tệp CSV không đúng bảng mã UTF-8. Hãy lưu lại dạng CSV UTF-8.") from err
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        df[col] = df[col].str.strip()
    return df


def discover_releases(root: Path) -> list[str]:
    models_dir = root / "models"
    if not models_dir.is_dir():
        return []
    releases = [
        p.name for p in sorted(models_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ]
    return releases


def has_model_files(root: Path) -> bool:
    return any((root / "models" / name / "model.joblib").is_file() for name in discover_releases(root))


def pending_initial_model(root: Path) -> dict:
    state = queue_json(root / "models" / INITIAL_MODEL_FILE)
    return state if state.get("state") == "publishing" else {}


@contextmanager
def initial_model_lease(root: Path, job_id: str | None = None):
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(models / "initial_model.lock", timeout=60)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        state = queue_json(models / INITIAL_MODEL_FILE)
        if state.get("state") == "publishing" and state.get("job_id") != job_id:
            raise ValueError(f"Đang chờ hoàn tất job khởi tạo {state['job_id']}. Hãy tiếp tục job đó.")
        yield state if job_id is not None and state.get("job_id") == job_id else {}


def get_active_release(root: Path, default_release: str = DEFAULT_RELEASE) -> str:
    marker = root / "models" / "active_release.json"
    if marker.is_file():
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
            rel = str(payload.get("active_release", "")).strip()
            if rel and (root / "models" / rel).is_dir():
                return rel
        except Exception:
            pass
    releases = discover_releases(root)
    pending = pending_initial_model(root)
    if pending:
        releases = [item for item in releases if item != pending["release"]]
    if default_release in releases:
        return default_release
    if "lightgbm16-v1" in releases:
        return "lightgbm16-v1"
    if "lightgbm16-v1-gpu" in releases:
        return "lightgbm16-v1-gpu"
    return releases[0] if releases else default_release


def set_active_release(root: Path, release: str) -> Path:
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    marker = models_dir / "active_release.json"
    write_atomic_json(marker, {
        "active_release": release,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })
    return marker


def load_model_release(root: Path, release: str) -> dict:
    env = get_env_versions()
    if not release or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", release):
        return {
            "ok": False,
            "release": release or "(chưa chọn)",
            "status": "Tên phiên bản không hợp lệ",
            "message": "Tên RELEASE chỉ được dùng chữ cái, số, dấu gạch ngang hoặc gạch dưới.",
            "mismatches": [],
            "env": env,
            "manifest": None,
            "bundle": None,
        }

    art = root / "models" / release
    if not art.is_dir():
        return {
            "ok": False,
            "release": release,
            "status": "Chưa tìm thấy gói model",
            "message": (
                f"Không tìm thấy thư mục gói model tại {art}. "
                "Nạp CSV lịch sử có nhãn bằng chức năng Khởi tạo mô hình gốc."
            ),
            "mismatches": [],
            "env": env,
            "manifest": None,
            "bundle": None,
        }

    manifest_path = art / "manifest.json"
    if not manifest_path.is_file():
        return {
            "ok": False,
            "release": release,
            "status": "Thiếu manifest.json",
            "message": f"Gói model tại {art} thiếu tệp manifest.json nên không thể xác minh môi trường.",
            "mismatches": [],
            "env": env,
            "manifest": None,
            "bundle": None,
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as err:
        return {
            "ok": False,
            "release": release,
            "status": "Lỗi đọc manifest.json",
            "message": f"Không đọc được manifest.json ({err}).",
            "mismatches": [],
            "env": env,
            "manifest": None,
            "bundle": None,
        }

    if "libraries" not in manifest or not isinstance(manifest["libraries"], dict):
        return {
            "ok": False,
            "release": release,
            "status": "manifest.json không hợp lệ",
            "message": "manifest.json thiếu trường 'libraries' để đối chiếu phiên bản thư viện.",
            "mismatches": [],
            "env": env,
            "manifest": manifest,
            "bundle": None,
        }

    if manifest.get("release") and manifest.get("release") != release:
        return {
            "ok": False,
            "release": release,
            "status": "Sai tên release trong manifest.json",
            "message": f"Thư mục là '{release}' nhưng manifest.json ghi '{manifest.get('release')}'.",
            "mismatches": [],
            "env": env,
            "manifest": manifest,
            "bundle": None,
        }

    expected_libs = manifest["libraries"]
    mismatches = []
    for pkg in sorted(set(expected_libs) | set(env)):
        exp_v = expected_libs.get(pkg)
        cur_v = env.get(pkg)
        if exp_v != cur_v:
            mismatches.append({"package": pkg, "expected": exp_v, "current": cur_v})

    if mismatches:
        pip_cmd = "pip install " + " ".join(f"{k}=={v}" for k, v in expected_libs.items())
        return {
            "ok": False,
            "release": release,
            "status": "Môi trường chưa khớp manifest.json",
            "message": (
                f"Phiên bản thư viện hiện tại chưa khớp manifest.json của {release}. "
                f"Cần cài đúng bộ thư viện ({pip_cmd}) hoặc phát hành gói model trong môi trường local đang dùng."
            ),
            "mismatches": mismatches,
            "env": env,
            "manifest": manifest,
            "bundle": None,
        }

    model_path = art / "model.joblib"
    if not model_path.is_file():
        return {
            "ok": False,
            "release": release,
            "status": "Thiếu model.joblib",
            "message": f"Không tìm thấy tệp model.joblib trong {art}.",
            "mismatches": [],
            "env": env,
            "manifest": manifest,
            "bundle": None,
        }

    try:
        bundle = joblib.load(model_path)
    except Exception as err:
        return {
            "ok": False,
            "release": release,
            "status": "Lỗi nạp model.joblib",
            "message": f"Không thể giải mã model.joblib ({err}).",
            "mismatches": [],
            "env": env,
            "manifest": manifest,
            "bundle": None,
        }

    missing_keys = [k for k in ("model", "threshold", "baseline", "ref") if k not in bundle]
    if missing_keys:
        return {
            "ok": False,
            "release": release,
            "status": "Gói model thiếu thành phần",
            "message": f"model.joblib thiếu khóa bắt buộc: {', '.join(missing_keys)}.",
            "mismatches": [],
            "env": env,
            "manifest": manifest,
            "bundle": None,
        }

    return {
        "ok": True,
        "release": release,
        "status": "Sẵn sàng",
        "message": f"Đã nạp thành công gói model {release} từ {art}.",
        "mismatches": [],
        "env": env,
        "manifest": manifest,
        "bundle": bundle,
    }


def validate_and_prepare_batch(raw: pd.DataFrame, expected_as_of: str | None = None) -> tuple[pd.DataFrame, dict]:
    required_cols = ["customerID", *COLS]
    missing_cols = [c for c in required_cols if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột bắt buộc trong CSV: {', '.join(missing_cols)}")
    if raw.empty:
        raise ValueError("Tệp CSV không có dòng dữ liệu nào.")
    if raw["customerID"].eq("").any():
        bad_count = int(raw["customerID"].eq("").sum())
        raise ValueError(f"Có {bad_count} dòng bị thiếu mã customerID.")
    if raw["customerID"].duplicated().any():
        dups = raw.loc[raw["customerID"].duplicated(), "customerID"].head(5).tolist()
        raise ValueError(f"Có mã customerID bị trùng lặp (ví dụ: {', '.join(dups)}).")
    if raw.duplicated().any():
        raise ValueError("Tệp CSV chứa các dòng trùng lặp hoàn toàn.")

    if expected_as_of is not None and "as_of" in raw.columns:
        non_match = raw.loc[raw["as_of"].ne(expected_as_of), "as_of"].unique().tolist()
        if non_match:
            raise ValueError(
                f"Cột as_of trong CSV ({', '.join(non_match[:3])}) khác ngày chốt lô đã chọn ({expected_as_of})."
            )

    d = raw.loc[:, required_cols].copy()
    if not d["InternetService"].isin(["DSL", "Fiber optic", "No"]).all():
        bad_vals = sorted(set(d["InternetService"]) - {"DSL", "Fiber optic", "No"})
        raise ValueError(f"Cột InternetService có giá trị thiếu hoặc ngoài danh mục: {', '.join(bad_vals)}")

    input_rows = len(d)
    d = d[d["InternetService"].ne("No")].set_index("customerID")
    if d.empty:
        raise ValueError("Không có khách sử dụng dịch vụ Internet (DSL / Fiber optic) trong lô này.")
    if not d.index.is_unique or "" in d.index:
        raise ValueError("Lô khách Internet thiếu hoặc trùng mã customerID.")

    blank_total = d["TotalCharges"].eq("")
    for col in NUM:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d.loc[blank_total & d["tenure"].eq(0), "TotalCharges"] = 0.0
    if not np.isfinite(d[NUM].to_numpy(dtype=float)).all() or (d[NUM] < 0).any().any():
        raise ValueError("Các cột số (tenure, MonthlyCharges, TotalCharges) bị thiếu, âm hoặc sai định dạng.")

    for col in CAT:
        d[col] = d[col].astype(object).replace("", np.nan)

    info = {
        "input_rows": int(input_rows),
        "internet_rows": int(len(d)),
        "non_internet_rows": int(input_rows - len(d)),
    }
    return d[COLS], info


def validate_initial_training_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = [name for name in ("customerID", *COLS, "Churn") if name not in raw.columns]
    if missing:
        raise ValueError(
            "Khởi tạo cần CSV lịch sử có customerID, đủ 16 cột đặc trưng Telco và nhãn Churn (Yes/No). "
            f"CSV nhãn đối chiếu ba cột chỉ dùng cho evaluate. Cột còn thiếu gồm {', '.join(missing)}."
        )
    features, _ = validate_and_prepare_batch(raw)
    if not raw["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Cột Churn trong CSV lịch sử phải có giá trị Yes hoặc No cho mỗi dòng.")
    labels = raw.set_index("customerID").loc[features.index, "Churn"].map({"Yes": 1, "No": 0}).astype(int)
    counts = labels.value_counts()
    if len(features) < 200 or labels.nunique() != 2 or counts.min() < 20:
        raise ValueError(
            "Cần ít nhất 200 khách Internet hợp lệ, gồm tối thiểu 20 Churn=Yes và 20 Churn=No "
            "để chia Train, Validation và Test."
        )
    return features, labels


def prob(model, x: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(x)[:, list(model.classes_).index(1)]


def measures(y, p, flag) -> dict:
    y, p, flag = np.asarray(y, int), np.asarray(p, float), np.asarray(flag, int)
    counts = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    tn, fp, fn, tp = map(int, counts)
    both = len(set(y)) == 2
    return dict(
        n=len(y),
        positives=int(y.sum()),
        churn_rate=float(y.mean()),
        AP=float(average_precision_score(y, p)) if both else None,
        ROC_AUC=float(roc_auc_score(y, p)) if both else None,
        Brier=float(brier_score_loss(y, p)),
        accuracy=float(accuracy_score(y, flag)),
        precision=tp / (tp + fp) if (tp + fp) else None,
        recall=tp / (tp + fn) if (tp + fn) else None,
        F1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
        TN=tn,
        FP=fp,
        FN=fn,
        TP=tp,
    )


def distribution(s: pd.Series, cuts) -> dict:
    if cuts is None:
        keys = s.fillna("<THIẾU>").astype(str)
    else:
        keys = pd.Series(np.searchsorted(cuts, s.to_numpy(), side="right"), index=s.index).astype(str)
    return keys.value_counts().to_dict()


def reference(x: pd.DataFrame, scores: np.ndarray) -> dict:
    fields = x.assign(p_churn=scores)
    ref = {}
    for c, s in fields.items():
        cuts = np.unique(np.quantile(s, np.arange(1, 10) / 10)).tolist() if c in NUM + ["p_churn"] else None
        ref[c] = dict(cuts=cuts, counts=distribution(s, cuts))
    return ref


def drift_table(
    x: pd.DataFrame,
    scores: np.ndarray,
    ref: dict,
    psi_limit: float = 0.20,
    min_batch: int = 100,
) -> pd.DataFrame:
    rows = []
    for c, s in x.assign(p_churn=scores).items():
        base = ref[c]["counts"]
        now = distribution(s, ref[c]["cuts"])
        keys = sorted(set(base) | set(now))
        r = np.array([base.get(k, 0) + 0.5 for k in keys])
        q = np.array([now.get(k, 0) + 0.5 for k in keys])
        r, q = r / r.sum(), q / q.sum()
        psi = float(np.sum((q - r) * np.log(q / r)))
        unknown = sum(now[k] for k in now.keys() - base.keys()) if c in CAT else 0
        rows.append(dict(
            field=c,
            PSI=psi,
            missing=int(s.isna().sum()),
            unseen=int(unknown),
            alert=bool(len(x) >= min_batch and psi >= psi_limit),
        ))
    return pd.DataFrame(rows).sort_values("PSI", ascending=False, kind="stable").reset_index(drop=True)


def scenarios(x: pd.DataFrame, model, threshold: float) -> pd.DataFrame:
    base = x.loc[x["Contract"].eq("Month-to-month") & x["OnlineSecurity"].eq("No") & x["TechSupport"].eq("No")]
    cols = ["customerID", "scenario", "p_before", "p_after", "delta_pp", "flag_after"]
    if base.empty:
        return pd.DataFrame(columns=cols)
    p0 = prob(model, base)
    parts = []
    for k in range(6):
        changed = base.copy()
        if k in (1, 3, 5):
            changed["MonthlyCharges"] = changed["MonthlyCharges"] * 0.9
        if k in (2, 3, 5):
            changed["Contract"] = "One year"
        if k in (4, 5):
            changed[["OnlineSecurity", "TechSupport"]] = "Yes"
        p = prob(model, changed)
        parts.append(pd.DataFrame(dict(
            customerID=base.index,
            scenario=f"S{k}",
            p_before=p0,
            p_after=p,
            delta_pp=100 * (p - p0),
            flag_after=(p >= threshold).astype(int),
        )))
    return pd.concat(parts, ignore_index=True)


def summarize_scenarios(details: pd.DataFrame) -> pd.DataFrame:
    if details.empty:
        return pd.DataFrame(columns=["Scenario_ID", "n", "Prob_Before", "Prob_After", "delta_pp", "alerts"])
    summary = (
        details.groupby("scenario", as_index=False)
        .agg(
            n=("customerID", "size"),
            Prob_Before=("p_before", "mean"),
            Prob_After=("p_after", "mean"),
            delta_pp=("delta_pp", "mean"),
            alerts=("flag_after", "sum"),
        )
        .rename(columns={"scenario": "Scenario_ID"})
    )
    return summary


def export_scenarios(x: pd.DataFrame, model, threshold: float, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    details = scenarios(x, model, threshold)
    if details.empty:
        summary = pd.DataFrame(columns=["scenario", "n", "mean_after", "delta_pp", "alerts"])
    else:
        summary = details.groupby("scenario").agg(
            n=("customerID", "size"),
            mean_after=("p_after", "mean"),
            delta_pp=("delta_pp", "mean"),
            alerts=("flag_after", "sum"),
        ).reset_index()
    details.to_csv(folder / "scenario_customers.csv", index=False)
    summary.to_csv(folder / "scenarios.csv", index=False)
    return details, summary


def build_predictions_with_scenarios(
    predictions: pd.DataFrame,
    scenario_details: pd.DataFrame,
    selected_scenario: str = "S5",
) -> pd.DataFrame:
    pred_view = predictions.reset_index() if "customerID" not in predictions.columns else predictions.copy()
    if scenario_details.empty:
        return pred_view.assign(Scenario_ID="-", Prob_Before=np.nan, Prob_After=np.nan)

    sc = scenario_details.copy()
    if selected_scenario == "BEST":
        sc = sc.loc[sc["scenario"].ne("S0")].sort_values("p_after", ascending=True, kind="stable")
        sc = sc.drop_duplicates(subset=["customerID"], keep="first")
    else:
        sc = sc.loc[sc["scenario"].eq(selected_scenario)]

    sc = sc[["customerID", "scenario", "p_before", "p_after"]].rename(
        columns={"scenario": "Scenario_ID", "p_before": "Prob_Before", "p_after": "Prob_After"}
    )
    merged = pred_view.merge(sc, on="customerID", how="left")
    merged["Scenario_ID"] = merged["Scenario_ID"].fillna("-")
    return merged


def score_and_monitor_batch(
    root: Path,
    release: str,
    raw: pd.DataFrame,
    source_bytes: bytes,
    as_of: str,
    config: dict | None = None,
    *,
    model_version: str | None = None,
) -> dict:
    cfg = {**DEFAULT_MONITOR_CONFIG, **(config or {})}
    try:
        if date.fromisoformat(as_of).isoformat() != as_of:
            raise ValueError("Ngày chốt lô phải có dạng YYYY-MM-DD.")
    except Exception as err:
        raise ValueError("Ngày chốt lô phải hợp lệ và có dạng YYYY-MM-DD.") from err

    model_state = load_model_release(root, release)
    if not model_state["ok"]:
        raise RuntimeError(f"{model_state['status']}: {model_state['message']}")

    bundle = model_state["bundle"]
    model, threshold = bundle["model"], float(bundle["threshold"])

    batch, batch_info = validate_and_prepare_batch(raw, expected_as_of=as_of)
    source_hash = digest_bytes(source_bytes)
    run_dir = root / "runs" / release / as_of
    run_config = {
        "source": source_hash,
        "as_of": as_of,
        "release": release,
        "psi_limit": float(cfg["psi_limit"]),
        "min_batch": int(cfg["min_batch"]),
    }
    if model_version:
        run_config["model_version"] = model_version

    if run_dir.exists():
        saved_cfg_path = run_dir / "run.json"
        if not saved_cfg_path.is_file():
            raise ValueError(f"Thư mục kết quả {run_dir} tồn tại nhưng thiếu run.json.")
        saved_cfg = json.loads(saved_cfg_path.read_text(encoding="utf-8"))
        if saved_cfg != run_config:
            if saved_cfg.get("source") != source_hash:
                raise ValueError(
                    f"Kỳ {as_of} với model {release} đã được chấm bằng một tệp CSV khác trước đó. "
                    "Hãy chọn kỳ mới hoặc tệp gốc đã chấm."
                )
            raise ValueError(
                f"Kỳ {as_of} với model {release} đã được chấm bằng ngưỡng cấu hình khác "
                f"(psi_limit={saved_cfg.get('psi_limit')}, min_batch={saved_cfg.get('min_batch')})."
            )
        predictions = pd.read_csv(run_dir / "predictions.csv", dtype={"customerID": str}, keep_default_na=False)
        alerts = pd.read_csv(run_dir / "alerts.csv", dtype={"customerID": str}, keep_default_na=False)
        drift = pd.read_csv(run_dir / "drift.csv")
        sc_path = run_dir / "scenario_customers.csv"
        scenario_details = (
            pd.read_csv(sc_path, dtype={"customerID": str}, keep_default_na=False)
            if sc_path.is_file() else pd.DataFrame(columns=["customerID", "scenario", "p_before", "p_after", "delta_pp", "flag_after"])
        )
        from_cache = True
    else:
        p = prob(model, batch)
        predictions_idx = batch[["Contract", "InternetService"]].assign(
            as_of=as_of,
            model_version=model_version or release,
            p_churn=p,
            threshold=threshold,
            flag=(p >= threshold).astype(int),
        ).sort_values("p_churn", ascending=False, kind="stable")
        alerts_idx = predictions_idx.loc[predictions_idx["flag"].eq(1)]
        drift = drift_table(
            batch,
            p,
            bundle["ref"],
            psi_limit=float(cfg["psi_limit"]),
            min_batch=int(cfg["min_batch"]),
        )

        tmp = stage_for(run_dir)
        try:
            predictions_idx.to_csv(tmp / "predictions.csv")
            alerts_idx.to_csv(tmp / "alerts.csv")
            drift.to_csv(tmp / "drift.csv", index=False)
            batch.to_csv(tmp / "features.csv")
            scenario_details, _ = export_scenarios(batch, model, threshold, tmp)
            save_json(tmp / "run.json", run_config)
            words = [
                f"# Chấm điểm {as_of}",
                f"Mô hình {release}. Ngưỡng {threshold:.6f}.",
                f"{batch_info['input_rows']} dòng đầu vào. {len(batch)} khách Internet. {int(predictions_idx['flag'].sum())} cảnh báo.",
                f"Số trường vượt ngưỡng PSI: {int(drift['alert'].sum())}.",
                "Kết quả thực tế được lưu riêng trong evaluations khi có nhãn.",
            ]
            (tmp / "report.md").write_text("\n\n".join(words), encoding="utf-8")
            tmp.rename(run_dir)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)

        predictions = predictions_idx.reset_index()
        alerts = alerts_idx.reset_index()
        from_cache = False

    drift_alerts = drift.loc[drift["alert"].astype(bool)].copy()
    return {
        "release": release,
        "as_of": as_of,
        "run_dir": run_dir,
        "from_cache": from_cache,
        "threshold": threshold,
        "scored_count": int(len(predictions)),
        "high_risk_count": int(predictions["flag"].astype(int).sum()),
        "input_rows": int(batch_info["input_rows"]),
        "psi_alert_count": int(len(drift_alerts)),
        "predictions": predictions,
        "alerts": alerts,
        "drift": drift,
        "drift_alerts": drift_alerts,
        "scenario_details": scenario_details,
        "scenario_summary": summarize_scenarios(scenario_details),
    }


def list_scored_runs(root: Path) -> list[dict]:
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return []
    items = []
    for rel_dir in sorted(runs_dir.iterdir()):
        if not rel_dir.is_dir() or rel_dir.name.startswith("."):
            continue
        for period_dir in sorted(rel_dir.iterdir()):
            if not period_dir.is_dir() or period_dir.name.startswith("."):
                continue
            if not (period_dir / "predictions.csv").is_file():
                continue
            has_eval = (period_dir / "latest_evaluation.json").is_file() or any(
                (period_dir / "evaluations").glob("*/metrics.json")
            )
            items.append({
                "release": rel_dir.name,
                "as_of": period_dir.name,
                "run_dir": period_dir,
                "has_eval": has_eval,
                "label": f"{period_dir.name} · {rel_dir.name}" + (" (đã đối chiếu)" if has_eval else ""),
            })
    items.sort(key=lambda x: (x["as_of"] != "offline-test", x["as_of"], x["release"]), reverse=True)
    return items


def validate_labels_df(raw_labels: pd.DataFrame, period: str, scored_ids: pd.Index) -> pd.Series:
    required = ["customerID", "as_of", "Churn"]
    missing = [c for c in required if c not in raw_labels.columns]
    if missing:
        raise ValueError(f"Tệp nhãn thiếu cột bắt buộc: {', '.join(missing)}")
    if raw_labels.empty:
        raise ValueError("Tệp nhãn trống.")

    label_rows = raw_labels.loc[:, ["as_of", "customerID", "Churn"]].copy()
    label_rows = label_rows.loc[label_rows["as_of"].eq(period)]
    if label_rows.empty:
        avail = sorted(raw_labels["as_of"].unique().tolist())[:5]
        raise ValueError(
            f"Không có dòng nhãn nào khớp kỳ {period}. "
            f"Các kỳ tìm thấy trong tệp nhãn: {', '.join(avail) if avail else '(trống)'}."
        )
    if label_rows["customerID"].eq("").any():
        raise ValueError("Tệp nhãn có dòng thiếu mã customerID.")
    if label_rows["customerID"].duplicated().any():
        dups = label_rows.loc[label_rows["customerID"].duplicated(), "customerID"].head(5).tolist()
        raise ValueError(f"Tệp nhãn có customerID trùng lặp trong kỳ {period} (ví dụ: {', '.join(dups)}).")

    label_rows = label_rows.set_index("customerID")
    unknown_ids = label_rows.index[~label_rows.index.isin(scored_ids)]
    if len(unknown_ids) > 0:
        sample_unknown = unknown_ids[:5].tolist()
        raise ValueError(
            f"Có {len(unknown_ids)} mã khách trong nhãn chưa được chấm ở kỳ {period} "
            f"(ví dụ: {', '.join(sample_unknown)})."
        )
    if not label_rows["Churn"].isin(["Yes", "No", ""]).all():
        bad_vals = sorted(set(label_rows["Churn"]) - {"Yes", "No", ""})
        raise ValueError(f"Cột Churn chỉ nhận giá trị 'Yes', 'No' hoặc trống (gặp: {', '.join(bad_vals)}).")

    return label_rows["Churn"].map({"Yes": 1, "No": 0})


def _load_historical_train_pool(root: Path, train_file: str = "WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    hist_path = root / "input" / train_file
    if not hist_path.is_file():
        return None, None, None
    source = hist_path.read_bytes()
    history = read_csv_bytes(source)
    x_hist = validate_and_prepare_batch(history)[0]
    y_hist = (
        history.loc[history["InternetService"].isin(["DSL", "Fiber optic"])]
        .set_index("customerID")["Churn"]
        .map({"Yes": 1, "No": 0})
        .loc[x_hist.index]
    )
    if y_hist.isna().any():
        return None, None, None
    return x_hist, y_hist.astype(int), digest_bytes(source)


def _collect_labeled_operational_periods(root: Path, active_release: str) -> list[dict]:
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return []
    by_period = {}
    for rel_dir in sorted(runs_dir.iterdir()):
        if not rel_dir.is_dir() or rel_dir.name.startswith("."):
            continue
        for period_dir in sorted(rel_dir.iterdir()):
            if not period_dir.is_dir() or period_dir.name.startswith(".") or period_dir.name == "offline-test":
                continue
            feat_path = period_dir / "features.csv"
            preferred = queue_json(period_dir / "label_snapshot.json").get("token", "")
            snapshot = period_dir / "label_snapshots" / preferred if JOB_ID.fullmatch(preferred) else period_dir
            truth_path = snapshot / "labeled_truth.csv"
            if not (feat_path.is_file() and truth_path.is_file()):
                continue
            x_df = pd.read_csv(feat_path, dtype={"customerID": str, "SeniorCitizen": str}, keep_default_na=False).set_index("customerID")
            for col in NUM:
                x_df[col] = pd.to_numeric(x_df[col], errors="coerce")
            for col in CAT:
                x_df[col] = x_df[col].astype(object).replace("", np.nan)
            x_df = x_df[COLS]
            truth_df = pd.read_csv(truth_path, dtype={"customerID": str}, keep_default_na=False).set_index("customerID")
            y_ser = pd.to_numeric(truth_df["y"], errors="coerce")
            valid_idx = y_ser.dropna().index
            scored_n = len(x_df)
            labeled_n = len(valid_idx)
            y_known = y_ser.loc[valid_idx].astype(int)
            positives = int(y_known.sum()) if labeled_n else 0
            both_classes = (y_known.nunique() == 2) if labeled_n else False
            mtime = truth_path.stat().st_mtime
            prev = by_period.get(period_dir.name)
            coverage = labeled_n / max(scored_n, 1)
            rank = (coverage, rel_dir.name == active_release, mtime)
            if prev is None or rank > prev["rank"]:
                by_period[period_dir.name] = {
                    "as_of": period_dir.name,
                    "release": rel_dir.name,
                    "X": x_df.loc[valid_idx],
                    "y": y_known,
                    "scored": scored_n,
                    "labeled": labeled_n,
                    "coverage": coverage,
                    "positives": positives,
                    "both_classes": both_classes,
                    "rank": rank,
                    "snapshot_sha256": digest_file(truth_path),
                    "score_sha256": queue_json(period_dir / "run.json").get("source"),
                    "metrics": queue_json(snapshot / "metrics.json"),
                }
    return [by_period[k] for k in sorted(by_period.keys())]


def _next_release_name(root: Path, current_release: str) -> str:
    existing = set(discover_releases(root))
    base = re.sub(r"(?:-v\d+)?(?:-gpu)?$", "", current_release)
    m = re.search(r"-v(\d+)", current_release)
    num = int(m.group(1)) + 1 if m else 2
    while True:
        cand = f"{base}-v{num}"
        if cand not in existing:
            return cand
        num += 1


def train_candidate_bundle(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    eval_x: pd.DataFrame,
    eval_y: pd.Series,
    version_name: str,
    train_device: str = "cpu",
) -> dict:
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    pre = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), NUM), ("cat", cat, CAT)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    def _fit_with_device(dev: str):
        dev_opts = {"verbosity": 1} if dev == "gpu" else {"verbosity": -1, "deterministic": True, "force_col_wise": True}
        lgb = LGBMClassifier(
            n_estimators=200,
            num_leaves=5,
            max_depth=3,
            learning_rate=0.05,
            min_child_samples=65,
            reg_lambda=3,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=1,
            device_type=dev,
            **dev_opts,
        )
        pipe = Pipeline([("pre", pre), ("model", lgb)])
        pipe.fit(train_x, train_y)
        return pipe

    try:
        model = _fit_with_device(train_device)
    except LightGBMError as error:
        if train_device != "gpu" or not any(
            name in str(error).lower() for name in ("gpu", "opencl", "clgetplatformids", "clbuildprogram")
        ):
            raise
        print(f"LightGBM GPU chưa sẵn sàng. Đang huấn luyện ứng viên bằng CPU. {error}", flush=True)
        model = _fit_with_device("cpu")

    precision, recall, thresholds = precision_recall_curve(val_y, prob(model, val_x))
    den = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], den, out=np.zeros_like(den), where=den > 0)
    best = np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))[-1]
    t = float(thresholds[best])

    baseline = {}
    for split_name, sx, sy in [("Train", train_x, train_y), ("Validation", val_x, val_y), ("Test", eval_x, eval_y)]:
        sp = prob(model, sx)
        baseline[split_name] = measures(sy, sp, sp >= t)

    return {
        "model": model,
        "threshold": t,
        "baseline": baseline,
        "version": version_name,
        "ref": reference(train_x, prob(model, train_x)),
    }


def _publish_candidate_release(root: Path, cand_bundle: dict, train_source_sha: str, eval_summary: dict, *,
                               split_csv: str | None = None, initial_job_id: str | None = None) -> Path:
    version_name = cand_bundle["version"]
    art = root / "models" / version_name
    manifest = {
        "train_sha256": train_source_sha,
        "split_sha256": "temporal-retrain",
        "train_device": eval_summary["train_device"],
        "release": version_name,
        "libraries": get_env_versions(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp = stage_for(art)
    try:
        if split_csv is not None:
            split_bytes = split_csv.encode("utf-8")
            (tmp / "data_split.csv").write_bytes(split_bytes)
            manifest.update(split_sha256=digest_bytes(split_bytes), initial_job_id=initial_job_id,
                            threshold=cand_bundle["threshold"])
        joblib.dump(cand_bundle, tmp / "model.joblib")
        save_json(tmp / "manifest.json", manifest)
        pd.DataFrame(cand_bundle["baseline"]).T.to_csv(tmp / "baseline.csv", index_label="split")
        save_json(tmp / "candidate_eval.json", eval_summary)
        tmp.rename(art)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return art


def train_initial_bundle(raw: pd.DataFrame, release: str) -> tuple[dict, str, dict]:
    features, labels = validate_initial_training_data(raw)
    minimum = {key: float(os.environ.get(f"TELCO_INIT_MIN_TEST_{key.upper()}", "0.5")) for key in ("AP", "recall")}
    if any(not 0 <= limit <= 1 for limit in minimum.values()):
        raise ValueError("Ngưỡng chất lượng AP và Recall phải thuộc [0, 1].")

    train_val, test = train_test_split(np.arange(len(features)), test_size=0.2, random_state=42,
                                       stratify=labels.to_numpy())
    train, validation = train_test_split(train_val, test_size=0.25, random_state=42,
                                         stratify=labels.iloc[train_val].to_numpy())
    splits = {"Train": train, "Validation": validation, "Test": test}
    if any(labels.iloc[indices].nunique() != 2 for indices in splits.values()):
        raise ValueError("Cần đủ hai lớp Churn trong cả Train, Validation và Test.")
    bundle = train_candidate_bundle(features.iloc[train], labels.iloc[train], features.iloc[validation], labels.iloc[validation],
                                    features.iloc[test], labels.iloc[test], release, train_device="cpu")
    metrics = bundle["baseline"]["Test"]
    predicted_positive = metrics["TP"] + metrics["FP"]
    if (not 0 < predicted_positive < metrics["n"]
            or any(metrics[key] is None or metrics[key] < limit for key, limit in minimum.items())):
        raise ValueError(f"Model gốc chưa đạt chất lượng Test. AP={metrics['AP']:.4f}, Recall={metrics['recall']:.4f}. "
                         f"Cần tối thiểu AP={minimum['AP']:.4f}, Recall={minimum['recall']:.4f} và có dự đoán ở cả hai lớp.")
    allocation = pd.Series(index=features.index, dtype=str, name="split")
    for name, indices in splits.items():
        allocation.iloc[indices] = name
    evaluation = {"kind": "init_train", "train_device": "CPU", "seed": 42,
                  "test_minimum": minimum, "candidate": metrics, "baseline": bundle["baseline"]}
    return bundle, allocation.to_csv(index_label="customerID"), evaluation


def initialize_model(root: Path, job: Path, period: str, data: bytes, sha256: str, release: str,
                     registry, zenml_run_id) -> dict:
    with initial_model_lease(root, job.name) as pending:
        active = registry.active_version() if registry else queue_json(root / "models" / "active_release.json").get("active_release")
        if not registry and (not isinstance(active, str) or not RELEASE_NAME.fullmatch(active)
                             or not (root / "models" / active / "model.joblib").is_file()):
            active = None
        if not pending and ((registry and active) or has_model_files(root)):
            raise ValueError("Đã có mô hình gốc hoặc champion. Giữ nguyên mô hình hiện tại và dùng Chấm lô mới.")
        if pending and (pending["sha256"], pending["release"]) != (sha256, release):
            raise ValueError("Job khởi tạo không còn khớp với lần phát hành đang chờ.")

        state_path = root / "models" / INITIAL_MODEL_FILE
        model_dir = root / "models" / release
        reference_path = root / "input" / TRAIN_FILE
        if reference_path.exists() and digest_file(reference_path) != sha256:
            raise ValueError(f"CSV tham chiếu {TRAIN_FILE} đã tồn tại với nội dung khác. Hãy chọn thư mục dữ liệu trống.")

        if model_dir.exists():
            stored = load_model_release(root, release)
            manifest = stored.get("manifest") or {}
            if not (stored["ok"] and manifest.get("initial_job_id") == job.name and manifest.get("train_sha256") == sha256):
                raise ValueError(f"Thư mục release {release} đã có nội dung của một lần phát hành khác.")
            bundle, split_csv = stored["bundle"], None
            evaluation = queue_json(model_dir / "candidate_eval.json")
        else:
            bundle, split_csv, evaluation = train_initial_bundle(read_csv_bytes(data), release)

        # Publish under this job's reservation so an interrupted worker can resume the same release.
        state = {"job_id": job.name, "sha256": sha256, "release": release, "state": "publishing"}
        write_atomic_json(state_path, state)
        if not reference_path.exists():
            reference_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=reference_path.parent, prefix=".reference-") as temporary:
                staged = Path(temporary) / TRAIN_FILE
                staged.write_bytes(data)
                staged.rename(reference_path)
        if split_csv is not None:
            _publish_candidate_release(root, bundle, sha256, evaluation, split_csv=split_csv, initial_job_id=job.name)

        evaluation["reference_sha256"] = sha256
        store = ArtifactStore(root) if registry else None
        objects = {}
        if store:
            objects["input"] = store.put("source", job / "input.csv")
            objects["baseline.csv"] = store.put("artifacts/training", model_dir / "baseline.csv")
            evaluation["reference_uri"] = objects["input"]["uri"]
        version = registry.register(release, evaluation, "init_train") if registry else release
        if active and active != version:
            raise ValueError("Mô hình đang phục vụ đã thay đổi trong khi khởi tạo.")

        summary = {"kind": "init_train", "release": release, "model_version": version, "as_of": period,
                   "threshold": bundle["threshold"], "baseline": bundle["baseline"], "metrics": bundle["baseline"]["Test"]}
        manifest = {"job_id": job.name, "kind": "init_train", "as_of": period, "release": release,
                    "model_version": version, "threshold": bundle["threshold"], "train_sha256": sha256,
                    "input": {"path": f"demo_jobs/{job.name}/input.csv", "sha256": sha256, "size": len(data)}}
        report = job / "report.md"
        report.write_text("\n".join([
            "# Khởi tạo mô hình gốc", "", f"Release {release} · Phiên bản {version} · CPU",
            "", "Chia Train / Validation / Test theo Churn · 60% / 20% / 20% · seed 42.",
            f"Ngưỡng tối đa F1 trên Validation {bundle['threshold']:.6f}.",
            f"AP Test {summary['metrics']['AP']:.4f} · Recall Test {summary['metrics']['recall']:.4f}.",
            "", "Xem toàn bộ chỉ số trong baseline.csv.",
        ]) + "\n", encoding="utf-8")
        if registry:
            objects["report.md"] = store.put("artifacts/training", report)
            manifest.update(zenml_run_id=zenml_run_id, objects=objects)
            manifest["mlflow_run_id"] = registry.record_job(manifest, summary, "init_train", report)
        write_atomic_json(job / "manifest.json", manifest)
        with zipfile.ZipFile(job / "result.tmp.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in (report, job / "manifest.json", model_dir / "baseline.csv"):
                archive.write(path, arcname=path.name)
        result = job / "result.zip"
        (job / "result.tmp.zip").replace(result)
        if store:
            store.put("artifacts/manifests", job / "manifest.json")
            summary["result_object"] = store.put("artifacts/results", result)

        if registry:
            if active is None:
                registry.switch(version, None, job_key("init_train", job.name))
            if registry.active_version() != version:
                raise ValueError("Alias champion đã thay đổi trong khi khởi tạo.")
        elif active is None:
            set_active_release(root, release)
        write_atomic_json(state_path, {**state, "state": "active"})
        return summary


def _save_label_snapshot(run_dir: Path, truth: pd.DataFrame, metrics: dict) -> str:
    material = truth.sort_index().to_csv()
    token = job_key(material)
    directory = run_dir / "label_snapshots" / token
    is_new = not directory.is_dir()
    if is_new:
        tmp = stage_for(directory)
        try:
            (tmp / "labeled_truth.csv").write_text(material, encoding="utf-8", newline="")
            save_json(tmp / "metrics.json", metrics)
            tmp.rename(directory)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)

    pointer = run_dir / "label_snapshot.json"
    current = queue_json(pointer)
    old_count = current.get("labeled", 0)
    legacy_truth = run_dir / "labeled_truth.csv"
    if not current and legacy_truth.is_file():
        old_count = int(pd.read_csv(legacy_truth)["y"].notna().sum())
    # Incomplete later input never displaces a more complete snapshot. A replay
    # of a previous correction likewise cannot replace a newer correction.
    if (is_new or not current) and metrics["labeled"] >= old_count:
        write_atomic_json(pointer, {"token": token, "labeled": metrics["labeled"]})
    return token


def evaluate_and_maybe_retrain(
    root: Path,
    release: str,
    period: str,
    raw_labels: pd.DataFrame,
    config: dict | None = None,
    on_status=None,
    train_file: str = "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    train_device: str = "cpu",
    allow_retrain: bool = True,
    registry=None,
    model_version: str | None = None,
) -> dict:
    cfg = {**DEFAULT_MONITOR_CONFIG, **(config or {})}
    run_dir = root / "runs" / release / period
    pred_path = run_dir / "predictions.csv"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Chưa có kết quả dự đoán cho kỳ {period} với model {release}. Hãy chấm điểm trước.")

    model_state = load_model_release(root, release)
    if not model_state["ok"]:
        raise RuntimeError(f"{model_state['status']}: {model_state['message']}")
    bundle = model_state["bundle"]

    saved = pd.read_csv(pred_path, dtype={"customerID": str}, keep_default_na=False).set_index("customerID")
    truth = validate_labels_df(raw_labels, period, saved.index)
    ev = saved.join(truth.rename("y"), validate="one_to_one")
    known = ev.dropna(subset=["y"])

    result = measures(known["y"], known["p_churn"], known["flag"]) if len(known) else {}
    coverage = float(len(known) / len(ev)) if len(ev) else 0.0
    result.update(scored=int(len(ev)), labeled=int(len(known)), coverage=coverage)

    baseline_map = bundle.get("baseline") or {}
    baseline = baseline_map.get("Test") or baseline_map.get("Validation") or baseline_map.get("Train") or {}
    min_cov = float(cfg["min_coverage"])
    min_pos = int(cfg["min_positive"])
    recall_drop_limit = float(cfg["recall_drop"])
    ap_drop_limit = float(cfg["ap_drop"])

    has_cov = coverage >= (min_cov - 1e-12)
    has_pos = result.get("positives", 0) >= min_pos
    has_both = result.get("ROC_AUC") is not None
    ready = bool(has_cov and has_pos and has_both)

    result["recall_alert"] = (
        bool(result["recall"] < (baseline["recall"] - recall_drop_limit))
        if (ready and result.get("recall") is not None and baseline.get("recall") is not None)
        else None
    )
    result["ap_alert"] = (
        bool(result["AP"] < (baseline["AP"] - ap_drop_limit))
        if (ready and result.get("AP") is not None and baseline.get("AP") is not None)
        else None
    )

    for_dim = []
    for dim in ["Contract", "InternetService"]:
        g = ev.groupby(dim, dropna=False).agg(
            scored=("flag", "size"),
            labeled=("y", "count"),
            churn_rate=("y", "mean"),
            mean_score=("p_churn", "mean"),
            alert_rate=("flag", "mean"),
        ).reset_index()
        for_dim.append(g.rename(columns={dim: "level"}).assign(segment=dim))
    segments_df = pd.concat(for_dim, ignore_index=True)

    snapshot = _save_label_snapshot(run_dir, ev[["y"]], result)
    valid_holdouts = []
    if ready and allow_retrain:
        valid_holdouts = [
            item for item in _collect_labeled_operational_periods(root, release)
            if item["coverage"] >= (min_cov - 1e-12) and item["positives"] >= min_pos and item["both_classes"]
        ]
    newest = next((item for item in reversed(valid_holdouts) if item["release"] == release), None)
    holdout_metrics = newest["metrics"] if newest else result
    health_drop = any(
        holdout_metrics.get(metric) is not None and baseline.get(metric) is not None
        and holdout_metrics[metric] < baseline[metric] - limit
        for metric, limit in [("AP", ap_drop_limit), ("recall", recall_drop_limit)]
    ) if holdout_metrics else bool(result["recall_alert"] or result["ap_alert"])
    holdout_as_of = newest["as_of"] if newest else period
    valid_holdouts = [item for item in valid_holdouts if item["as_of"] <= holdout_as_of]
    snapshots = [
        {key: item[key] for key in ("as_of", "release", "snapshot_sha256", "score_sha256")}
        for item in valid_holdouts
    ]
    historical_file = root / "input" / train_file
    historical_sha = digest_file(historical_file) if historical_file.is_file() and len(snapshots) >= 2 else None
    context = json.dumps({"windows": snapshots, "config": cfg, "history": historical_sha}, sort_keys=True)
    retrain_key = job_key(release, model_version, context)
    promotion_file = root / "training_decisions" / f"{retrain_key}.json"
    previous_training = queue_json(promotion_file)
    token = job_key(snapshot, str(allow_retrain), retrain_key, previous_training.get("candidate"))
    dest = run_dir / "evaluations" / token
    decision_file = dest / "decision.json"
    metrics_file = dest / "metrics.json"
    if decision_file.is_file() and metrics_file.is_file():
        saved_decision = json.loads(decision_file.read_text(encoding="utf-8"))
        candidate_file = dest / "candidate_eval.json"
        return {
            "release": release,
            "as_of": period,
            "eval_dir": dest,
            "metrics": json.loads(metrics_file.read_text(encoding="utf-8")),
            "baseline": baseline,
            "segments": segments_df,
            "status": saved_decision["status"],
            "reason": saved_decision["reason"],
            "activated_release": saved_decision.get("activated_release"),
            "candidate_comparison": (
                json.loads(candidate_file.read_text(encoding="utf-8")) if candidate_file.is_file() else None
            ),
        }

    # Quyết định giữ model hay kích hoạt retrain
    activated_release = None
    candidate_comparison = None

    if not ready:
        status = "Chờ đủ nhãn"
        reasons = []
        if not has_cov:
            reasons.append(f"độ phủ nhãn mới đạt {coverage:.1%} ({len(known)}/{len(ev)}), cần tối thiểu {min_cov:.0%}")
        if not has_pos:
            reasons.append(f"số ca churn dương mới có {result.get('positives', 0)}, cần tối thiểu {min_pos}")
        if not has_both:
            reasons.append("dữ liệu có nhãn chỉ mới gồm 1 lớp (cần cả Yes và No)")
        reason = "Chưa đủ điều kiện đánh giá toàn diện: " + "; ".join(reasons) + "."
    elif not health_drop:
        status = "Đạt chuẩn · Giữ model"
        reason = f"Hiệu năng kỳ {holdout_as_of} đạt chuẩn so với baseline. Tiếp tục sử dụng {release}."
    elif not allow_retrain:
        status = "Đã đối chiếu phiên bản trước"
        reason = f"Model {release} đã được thay thế. Kết quả dùng để theo dõi kỳ {period}."
    else:
        if previous_training:
            status, reason = previous_training["status"], previous_training["reason"]
            candidate_comparison = previous_training.get("comparison")
            activated_release = previous_training.get("candidate")
        elif len(valid_holdouts) < 2 or newest is None:
            status = "Chưa đủ kỳ kiểm định · Giữ model"
            reason = (
                "Hiệu năng giảm dưới ngưỡng nhưng chưa có dữ liệu kiểm định phù hợp theo thời gian: "
                f"hiện chỉ có {len(valid_holdouts)} kỳ vận hành đạt chuẩn đủ nhãn. "
                "Hệ thống cần ít nhất 2 kỳ tách biệt theo thời gian (kỳ trước để huấn luyện lại, kỳ sau riêng biệt để kiểm định) trước khi kích hoạt model mới."
            )
        else:
            eval_period = newest
            earlier_periods = [p for p in valid_holdouts if p["as_of"] < holdout_as_of]

            x_parts = [p["X"].copy() for p in earlier_periods]
            y_parts = [p["y"].copy() for p in earlier_periods]

            x_hist, y_hist, hist_sha = _load_historical_train_pool(root, train_file=train_file)
            if hist_sha is not None and hist_sha != historical_sha:
                raise RuntimeError("CSV huấn luyện gốc đã thay đổi trong lúc chuẩn bị snapshot.")
            if x_hist is not None:
                x_parts.insert(0, x_hist)
                y_parts.insert(0, y_hist)
                train_source_sha = hist_sha
            else:
                train_source_sha = digest_bytes(context.encode("utf-8"))

            pool_x = pd.concat(x_parts, axis=0)
            pool_y = pd.concat(y_parts, axis=0)
            unique = ~pool_x.index.duplicated(keep="last")
            pool_x = pool_x.loc[unique]
            pool_y = pool_y.loc[unique].astype(int)

            if len(pool_x) < 100 or pool_y.nunique() < 2 or pool_y.value_counts().min() < 2:
                status = "Ứng viên chưa đạt · Giữ model hiện tại"
                reason = (
                    f"Tập dữ liệu huấn luyện trước kỳ kiểm định {holdout_as_of} chưa đủ cỡ mẫu hoặc chỉ có 1 lớp "
                    f"(n={len(pool_x)}). Hệ thống giữ model hiện tại {release}."
                )
            else:
                tr_idx, va_idx = train_test_split(
                    np.arange(len(pool_x)), test_size=0.2, random_state=42, stratify=pool_y.to_numpy(dtype=int),
                )
                if on_status is not None:
                    on_status("Đang huấn luyện lại", f"Đang huấn luyện ứng viên trên {train_device.upper()}.")
                new_release = _next_release_name(root, release)
                cand_bundle = train_candidate_bundle(
                    pool_x.iloc[tr_idx],
                    pool_y.iloc[tr_idx],
                    pool_x.iloc[va_idx],
                    pool_y.iloc[va_idx],
                    eval_period["X"],
                    eval_period["y"],
                    version_name=new_release,
                    train_device=train_device,
                )

                cur_p = prob(bundle["model"], eval_period["X"])
                cur_eval = measures(eval_period["y"], cur_p, cur_p >= float(bundle["threshold"]))
                cand_p = prob(cand_bundle["model"], eval_period["X"])
                cand_eval = measures(eval_period["y"], cand_p, cand_p >= float(cand_bundle["threshold"]))

                candidate_comparison = {
                    "holdout_as_of": holdout_as_of,
                    "holdout_n": int(len(eval_period["X"])),
                    "holdout_positives": int(eval_period["positives"]),
                    "train_periods": [p["as_of"] for p in earlier_periods],
                    "used_original_train": bool(x_hist is not None),
                    "current_release": release,
                    "candidate_release": new_release,
                    "train_device": cand_bundle["model"].named_steps["model"].get_params()["device_type"].upper(),
                    "current": cur_eval,
                    "candidate": cand_eval,
                    "snapshots": snapshots,
                    "historical_sha256": hist_sha,
                    "thresholds": {"current": float(bundle["threshold"]), "candidate": float(cand_bundle["threshold"])},
                }

                cand_ap = cand_eval.get("AP") or 0.0
                cur_ap = cur_eval.get("AP") or 0.0
                cand_rec = cand_eval.get("recall") or 0.0
                cur_rec = cur_eval.get("recall") or 0.0
                passed = (cand_ap >= cur_ap) and (cand_rec >= cur_rec) and ((cand_ap > cur_ap) or (cand_rec > cur_rec))

                if passed:
                    _publish_candidate_release(root, cand_bundle, train_source_sha, candidate_comparison)
                    activated_release = new_release
                    status = "Đã kích hoạt model mới"
                    reason = (
                        f"Trên kỳ kiểm định riêng theo thời gian ({holdout_as_of}, n={eval_period['labeled']}), "
                        f"model ứng viên {new_release} vượt model hiện tại {release} "
                        f"(AP: {cand_ap:.4f} vs {cur_ap:.4f}; Recall: {cand_rec:.4f} vs {cur_rec:.4f}). "
                        f"Đã kích hoạt {new_release} làm model hoạt động."
                    )
                else:
                    status = "Ứng viên chưa đạt · Giữ model hiện tại"
                    reason = (
                        f"Trên kỳ kiểm định riêng theo thời gian ({holdout_as_of}, n={eval_period['labeled']}), "
                        f"model ứng viên {new_release} chưa vượt qua model hiện tại {release} "
                        f"(AP: {cand_ap:.4f} vs {cur_ap:.4f}; Recall: {cand_rec:.4f} vs {cur_rec:.4f}). "
                        f"Hệ thống giữ nguyên {release}."
                    )

            promotion_file.parent.mkdir(parents=True, exist_ok=True)
            write_atomic_json(promotion_file, {
                "status": status, "reason": reason, "candidate": activated_release, "comparison": candidate_comparison,
            })

        if activated_release:
            if registry is None:
                result_of_switch = switch_once(
                    root / "model_transitions" / "local", retrain_key, release, activated_release,
                    lambda: get_active_release(root), lambda value: set_active_release(root, value),
                )
                active_now = get_active_release(root)
            else:
                result_of_switch, active_now = registry.promote(
                    activated_release, model_version, retrain_key, candidate_comparison,
                )
            if result_of_switch != "applied" or active_now != activated_release:
                activated_release = None
                status = "Đã lưu quyết định · Giữ model đang phục vụ"
                reason = f"Phiên bản đang phục vụ là {active_now}. Kết quả huấn luyện đã được lưu."

    decision = {
        "status": status,
        "reason": reason,
        "release": release,
        "as_of": period,
        "activated_release": activated_release,
        "holdout_as_of": holdout_as_of,
        "label_snapshot": snapshot,
        "training_decision": retrain_key,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
    }

    if dest.exists():
        shutil.rmtree(dest)
    tmp = stage_for(dest)
    try:
        save_json(tmp / "metrics.json", result)
        save_json(tmp / "decision.json", decision)
        if candidate_comparison is not None:
            save_json(tmp / "candidate_eval.json", candidate_comparison)
        segments_df.to_csv(tmp / "segments.csv", index=False)
        vals = [
            f"# Đánh giá {period}",
            f"Mô hình {release}. Nhãn {len(known)}/{len(ev)}.",
            f"Quyết định: {status}",
            f"Lý do: {reason}",
        ] + [f"- {k}: {v if v is not None else 'chưa đủ dữ liệu'}" for k, v in result.items()]
        (tmp / "report.md").write_text("\n".join(vals), encoding="utf-8")
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)

    write_atomic_json(run_dir / "latest_evaluation.json", {"token": token, "decision": decision})

    return {
        "release": release,
        "as_of": period,
        "eval_dir": dest,
        "metrics": result,
        "baseline": baseline,
        "segments": segments_df,
        "status": status,
        "reason": reason,
        "activated_release": activated_release,
        "candidate_comparison": candidate_comparison,
    }


def build_run_zip(root: Path, release: str, period: str, out_dir: Path | None = None,
                  evaluation: Path | None = None, *, manifest: Path | None = None,
                  include_latest_evaluation: bool = True, extra_files: tuple[Path, ...] = ()) -> tuple[Path, list[str]]:
    run_dir = root / "runs" / release / period
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục kết quả cho {release} / {period}.")

    target_dir = out_dir or (root / "exports")
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_rel = re.sub(r"[^a-zA-Z0-9_-]+", "_", release)
    safe_per = re.sub(r"[^a-zA-Z0-9_-]+", "_", period)
    zip_path = target_dir / f"{safe_rel}_{safe_per}_ket_qua.zip"

    included = []
    candidates = [
        "predictions.csv",
        "alerts.csv",
        "drift.csv",
        "scenarios.csv",
        "scenario_customers.csv",
        "run.json",
        "report.md",
    ]
    eval_files = []
    latest_ptr = run_dir / "latest_evaluation.json"
    eval_folder = evaluation
    if include_latest_evaluation and eval_folder is None:
        if latest_ptr.is_file():
            token = json.loads(latest_ptr.read_text(encoding="utf-8")).get("token")
            if token and (run_dir / "evaluations" / token).is_dir():
                eval_folder = run_dir / "evaluations" / token
        elif (run_dir / "evaluations").is_dir():
            eval_dirs = sorted((run_dir / "evaluations").iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if eval_dirs:
                eval_folder = eval_dirs[0]

    if eval_folder is not None:
        for fname in ("metrics.json", "segments.csv", "decision.json", "candidate_eval.json"):
            fpath = eval_folder / fname
            if fpath.is_file():
                eval_files.append((fpath, fname))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in candidates:
            fpath = run_dir / fname
            if fpath.is_file():
                zf.write(fpath, arcname=fname)
                included.append(fname)
        for fpath, arc in eval_files:
            zf.write(fpath, arcname=arc)
            included.append(arc)
        if manifest is not None:
            zf.write(manifest, arcname="manifest.json")
            included.append("manifest.json")
        for path in extra_files:
            zf.write(path, arcname=path.name)
            included.append(path.name)

    if not included:
        raise FileNotFoundError(f"Không có tệp kết quả nào để đóng gói trong {run_dir}.")
    return zip_path, included


def process_demo_job(root, job, default_release=DEFAULT_RELEASE, *, registry=None, zenml_run_id=None):
    status_file = job / "status.json"
    previous = queue_json(status_file)
    if previous.get("state") in {"done", "error"}:
        return False
    request = queue_json(job / "request.json")
    if not request:
        return False
    release = previous.get("release") or request.get("release") or get_active_release(root, default_release)
    api_job = request.get("origin") == "api"
    model_version = previous.get("model_version") or request.get("model_version")

    def status(state, message, **rest):
        write_atomic_json(status_file, {
            "state": state,
            "message": message,
            "release": release,
            "model_version": model_version or release,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            **rest,
        })

    try:
        kind = request.get("kind")
        period = request.get("as_of")
        if request.get("version") != 1 or kind not in {"score", "evaluate", "init_train"}:
            raise ValueError("Yêu cầu từ ứng dụng Windows không hợp lệ.")
        if not isinstance(period, str) or date.fromisoformat(period).isoformat() != period:
            raise ValueError("Ngày chốt lô phải có dạng YYYY-MM-DD.")
        data = (job / "input.csv").read_bytes()
        sha256 = digest_bytes(data)
        if len(data) != request.get("size") or sha256 != request.get("sha256"):
            raise ValueError("Tệp CSV đã thay đổi sau khi gửi. Hãy gửi lại tệp.")
        if kind == "init_train":
            release = default_release
            if not RELEASE_NAME.fullmatch(release):
                raise ValueError("Tên phiên bản model không hợp lệ.")
            status("running", "Đang kiểm tra CSV lịch sử và huấn luyện mô hình gốc trên CPU.")
            summary = initialize_model(root, job, period, data, sha256, release, registry, zenml_run_id)
            model_version = summary["model_version"]
            status("done", f"Đã khởi tạo mô hình gốc {release}.", summary=summary,
                   zip_size=(job / "result.zip").stat().st_size)
            return True

        if registry is not None:
            champion_version = registry.active_version()
            if kind == "score":
                pinned = previous.get("model_version", "") or ""
                model_version = pinned if pinned.isdecimal() else champion_version
            if model_version and model_version.isdecimal():
                release = registry.model(model_version)["release"]
            elif kind == "score":
                raise ValueError(INITIAL_MODEL_REQUIRED)
        else:
            champion_version = None
            if not has_model_files(root) or (pending_initial_model(root).get("release") == release
                    and queue_json(root / "models" / "active_release.json").get("active_release") != release):
                raise ValueError(INITIAL_MODEL_REQUIRED)
        if not isinstance(release, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", release):
            raise ValueError("Tên phiên bản model không hợp lệ.")
        store = ArtifactStore(root) if registry is not None and api_job else None
        objects = {}
        if store:
            objects["input"] = store.put("source" if kind == "score" else "labels", job / "input.csv")
        raw = read_csv_bytes(data)
        run_dir = root / "runs" / release / period
        run = None
        if kind == "score":
            status("running", f"Đang chấm lô {period} và tính PSI với {release}.")
            result = score_and_monitor_batch(root, release, raw, data, period, model_version=model_version if registry else None)
            preview = build_predictions_with_scenarios(
                result["predictions"].head(80), result["scenario_details"], selected_scenario="BEST"
            )
            summary = {
                "kind": kind,
                "release": release,
                "as_of": period,
                "scored_count": result["scored_count"],
                "high_risk_count": result["high_risk_count"],
                "psi_alert_count": result["psi_alert_count"],
                "threshold": result["threshold"],
                "predictions": json.loads(preview.to_json(orient="records")),
                "drift": json.loads(result["drift"].to_json(orient="records")),
            }
            message = "Đã đọc kết quả lô đã chấm." if result["from_cache"] else "Đã dự đoán và kiểm tra drift."
        else:
            if api_job:
                run = score_run_info(run_dir)
                if run is None or run["score_run_id"] != request.get("score_run_id"):
                    raise ValueError("Lô dự đoán gốc đã thay đổi hoặc không còn sẵn sàng.")
            status("running", f"Đang đối chiếu nhãn lô {period}.")
            result = evaluate_and_maybe_retrain(
                root, release, period, raw, train_file=TRAIN_FILE, train_device="cpu",
                allow_retrain=(model_version == champion_version if registry else release == get_active_release(root, default_release)),
                registry=registry, model_version=model_version if registry else None,
                on_status=lambda title, message: status("running", f"{title}. {message}"),
            )
            summary = {
                "kind": kind,
                "release": release,
                "as_of": period,
                "metrics": result["metrics"],
                "decision": result["status"],
                "reason": result["reason"],
                "candidate_comparison": result["candidate_comparison"],
            }
            message = result["status"]
        evaluation = result["eval_dir"] if kind == "evaluate" else None
        manifest = None
        reports = ()
        if api_job:
            run = run or score_run_info(run_dir)
            if run is None:
                raise ValueError("Thiếu metadata của lô dự đoán gốc.")
            summary.update(score_run_id=run["score_run_id"], model_version=run["model_version"])
            manifest = job / "manifest.json"
            metadata = {
                "job_id": job.name,
                "score_run_id": run["score_run_id"],
                "kind": kind,
                "as_of": period,
                "model_version": run["model_version"],
                "input": {"path": f"demo_jobs/{job.name}/input.csv", "sha256": sha256, "size": len(data)},
            }
            if store:
                from mlops_monitor import drift_report

                metadata["zenml_run_id"] = zenml_run_id
                for name in ("predictions.csv", "features.csv"):
                    objects[name] = store.put("predictions", run_dir / name)
                if kind == "score":
                    reports, reference_sha = drift_report(root, run_dir, job, release)
                    metadata["drift_reference_sha256"] = reference_sha
                    for path in reports:
                        objects[path.name] = store.put("artifacts/reports", path)
                else:
                    snapshot = queue_json(evaluation / "decision.json").get("label_snapshot", "")
                    if JOB_ID.fullmatch(snapshot):
                        truth = run_dir / "label_snapshots" / snapshot / "labeled_truth.csv"
                        objects["labeled_truth.csv"] = store.put("labels", truth)
                    for name in ("metrics.json", "decision.json", "candidate_eval.json"):
                        if (evaluation / name).is_file():
                            objects[name] = store.put("artifacts/evaluations", evaluation / name)
                metadata["objects"] = objects
                metadata["mlflow_run_id"] = registry.record_job(metadata, summary, kind, reports[0] if reports else None)
            write_atomic_json(manifest, metadata)
            if store:
                store.put("artifacts/manifests", manifest)
        archive, _ = build_run_zip(
            root, release, period, out_dir=job, evaluation=evaluation,
            manifest=manifest, include_latest_evaluation=not api_job, extra_files=reports,
        )
        final = job / "result.zip"
        archive.replace(final)
        if store:
            summary["result_object"] = store.put("artifacts/results", final)
        status("done", message, summary=summary, zip_size=final.stat().st_size)
        LOGGER.info("%s · %s · %s", job.name[:8], period, message)
    except Exception as error:
        status("error", f"Xử lý thất bại. {error}")
        if isinstance(error, (ValueError, FileNotFoundError)):
            LOGGER.warning("%s · %s: %s", job.name[:8], type(error).__name__, error)
        else:
            LOGGER.exception("%s · lỗi xử lý job", job.name[:8])
    return True


def serve_local_demo(root: Path, stop: Event, poll_seconds: float = 1, heartbeat_seconds: float = 5, *, registry=None):
    queue = root / "demo_jobs"
    queue.mkdir(parents=True, exist_ok=True)
    # Giữ khóa xuyên suốt phiên để hai app cùng thư mục không xử lý trùng lô.
    with closing(sqlite3.connect(queue / "worker.lock", timeout=0)) as lease:
        while not stop.is_set():
            try:
                lease.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as error:
                if error.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                stop.wait(poll_seconds)
            else:
                _serve_queue(root, queue, stop, poll_seconds, heartbeat_seconds, registry)
                return


def _serve_queue(root, queue, stop, poll_seconds, heartbeat_seconds, registry):
    heartbeat = queue / "worker.json"
    LOGGER.info("Đang nhận lô trong %s", queue)
    next_heartbeat = 0
    model_state = {"ok": False}
    needs_initial_model = False
    runs = []

    try:
        while not stop.is_set():
            now = time.monotonic()
            if now >= next_heartbeat:
                model_version = None
                candidate_pending = pending_initial_model(root)
                no_model = not has_model_files(root)
                needs_initial_model = False
                if registry is None:
                    release = get_active_release(root)
                    if no_model or (candidate_pending.get("release") == release
                            and queue_json(root / "models" / "active_release.json").get("active_release") != release):
                        release = None
                        needs_initial_model = True
                else:
                    try:
                        champion = registry.active()
                        release = champion["release"] if champion else None
                        model_version = champion["version"] if champion else None
                        needs_initial_model = not champion and (no_model or bool(candidate_pending))
                    except Exception as error:
                        LOGGER.warning("Registry: %s", error)
                        release = None
                if release:
                    if release != model_state.get("release") or not model_state["ok"]:
                        model_state = load_model_release(root, release)
                else:
                    model_state = {"ok": False, "message": (INITIAL_MODEL_REQUIRED if needs_initial_model
                                                             else "Chưa nạp được champion từ Registry.")}
                runs = [
                    {"label": run["label"], "as_of": run["as_of"], "release": run["release"]}
                    for run in list_scored_runs(root)
                    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", run["as_of"])
                ]
                write_atomic_json(heartbeat, {
                    "online": True,
                    "release": release,
                    "model_version": model_version or release,
                    "model_ok": model_state["ok"],
                    "needs_initial_model": needs_initial_model,
                    "model_message": model_state["message"],
                    "train_device": "CPU",
                    "runs": runs,
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                })
                next_heartbeat = now + heartbeat_seconds

            for job in sorted(queue.iterdir()):
                if stop.is_set():
                    break
                if job.is_dir() and JOB_ID.fullmatch(job.name):
                    request = queue_json(job / "request.json")
                    if needs_initial_model and request.get("origin") == "api" and request.get("kind") == "score":
                        status_path = job / "status.json"
                        current = queue_json(status_path)
                        if current.get("state") in {None, "queued"} and current.get("message") != INITIAL_MODEL_REQUIRED:
                            write_atomic_json(status_path, {"state": "queued", "message": INITIAL_MODEL_REQUIRED,
                                                           "updated_utc": datetime.now(timezone.utc).isoformat()})
                        continue
                    if registry is not None:
                        if not model_state["ok"] and request.get("kind") != "init_train":
                            if needs_initial_model and process_demo_job(root, job, registry=registry):
                                next_heartbeat = 0
                                break
                            continue
                        from mlops_pipelines import execute_job

                        processed = execute_job(root, job)
                    else:
                        processed = process_demo_job(root, job)
                    if processed:
                        next_heartbeat = 0
                        break
            stop.wait(poll_seconds)
    finally:
        write_atomic_json(heartbeat, {
            "online": False,
            "runs": runs,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        })


def retry_failed_job(root: Path, job_id: str) -> None:
    if not JOB_ID.fullmatch(job_id):
        raise ValueError("Mã job không hợp lệ.")
    queue = root / "demo_jobs"
    job = queue / job_id
    with closing(sqlite3.connect(queue / "worker.lock", timeout=0)) as lease:
        lease.execute("BEGIN EXCLUSIVE")
        previous = queue_json(job / "status.json")
        if not (job / "request.json").is_file() or previous.get("state") != "error":
            raise ValueError("Chỉ xếp lại job đã lưu và đang ở trạng thái error.")
        attempts = job / "attempts"
        attempts.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc)
        write_atomic_json(attempts / f"{stamp:%Y%m%dT%H%M%S%fZ}.json", previous)
        write_atomic_json(job / "status.json", {
            "state": "queued", "updated_utc": stamp.isoformat(), "message": "Đã xếp lại yêu cầu sau khi xử lý lỗi.",
            "release": previous.get("release"), "model_version": previous.get("model_version"),
        })


def main():
    parser = argparse.ArgumentParser(description="Chạy worker Telco Churn trên máy local.")
    parser.add_argument(
        "root", nargs="?", type=Path, default=Path(os.environ.get("TELCO_ROOT") or DEFAULT_ROOT),
        help="Thư mục dữ liệu Mlops. Mặc định lấy TELCO_ROOT nếu đã đặt.",
    )
    parser.add_argument("--mlops", action="store_true", help="Dùng ZenML, MLflow Model Registry và Evidently.")
    parser.add_argument("--retry-job", metavar="JOB_ID", help="Xếp lại job error khi worker đang dừng.")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Không tìm thấy thư mục {root}.")
    if args.retry_job:
        try:
            retry_failed_job(root, args.retry_job)
        except (ValueError, sqlite3.OperationalError) as error:
            parser.error(f"Dừng worker trước khi xếp lại job. {error}")
        return
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    registry = None
    if args.mlops:
        os.environ.setdefault("ZENML_CONFIG_PATH", str(root / "zenml"))
        os.environ.setdefault("ZENML_ANALYTICS_OPT_IN", "false")
        from mlops_registry import Registry

        registry = Registry(root)
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        serve_local_demo(root, stop, registry=registry)
    except KeyboardInterrupt:
        LOGGER.info("Đã dừng worker.")


if __name__ == "__main__":
    main()
