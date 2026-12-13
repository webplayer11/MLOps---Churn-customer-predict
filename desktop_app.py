"""Ứng dụng Windows gửi lô Telco tới notebook Colab qua Google Drive."""

import hashlib
import json
import os
import re
import shutil
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4


def submit_job(root, kind, source, as_of, release=None):
    job_id = uuid4().hex
    job = root / "demo_jobs" / job_id
    job.mkdir(parents=True)
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as uploaded, (job / "input.csv").open("wb") as output:
        for chunk in iter(lambda: uploaded.read(1024 * 1024), b""):
            output.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if not size:
        raise ValueError("Tệp CSV trống.")

    request = {
        "version": 1,
        "kind": kind,
        "as_of": as_of,
        "release": release,
        "size": size,
        "sha256": digest.hexdigest(),
    }
    marker = job / "request.tmp"
    marker.write_text(json.dumps(request), encoding="utf-8")
    marker.replace(job / "request.json")
    return job_id


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def read_snapshot(root, job_id):
    queue = root / "demo_jobs"
    health = read_json(queue / "worker.json")
    job = queue / job_id if job_id else None
    status = read_json(job / "status.json") if job else {}
    archive = job / "result.zip" if status.get("state") == "done" else None
    try:
        if archive and archive.stat().st_size != status.get("zip_size"):
            archive = None
    except OSError:
        archive = None
    return health, status, archive


def recent_signal(health):
    try:
        last_seen = datetime.fromisoformat(health["updated_utc"])
        return health.get("online") and (datetime.now(timezone.utc) - last_seen).total_seconds() < 180
    except (KeyError, TypeError, ValueError):
        return False


def percent(value):
    return "–" if value is None else f"{float(value):.1%}"


class DemoApp:
    def __init__(self, window, initial_root):
        self.window = window
        window.title("Telco Churn · Giám sát mô hình")
        window.geometry("960x710")
        window.minsize(760, 575)
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.poll_future = None
        self.poll_key = None
        self.submit_future = None
        self.active_job = None
        self.last_result = None
        self.archive = None
        self.runs = {}

        self.drive_path = tk.StringVar(value=initial_root)
        self.connection = tk.StringVar(value="Chọn thư mục My Drive/Mlops để kết nối.")
        self.score_file = tk.StringVar()
        self.period = tk.StringVar(value=date.today().isoformat())
        self.selected_run = tk.StringVar()
        self.labels_file = tk.StringVar()
        self.progress = tk.StringVar(value="Sẵn sàng nhận dữ liệu.")
        self.overview = tk.StringVar()
        self.details = tk.StringVar()

        panel = ttk.Frame(window, padding=18)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(5, weight=1)

        ttk.Label(
            panel, text="Dự đoán rời bỏ và giám sát drift", font=("Segoe UI", 17, "bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        connect = ttk.Frame(panel)
        connect.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        connect.columnconfigure(1, weight=1)
        ttk.Label(connect, text="Thư mục Drive").grid(row=0, column=0, padx=(0, 8))
        self.drive_entry = ttk.Entry(connect, textvariable=self.drive_path)
        self.drive_entry.grid(row=0, column=1, sticky="ew")
        self.drive_button = ttk.Button(connect, text="Chọn thư mục", command=self.pick_root)
        self.drive_button.grid(row=0, column=2, padx=(8, 0))
        ttk.Label(connect, textvariable=self.connection, wraplength=830).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(7, 0)
        )

        forms = ttk.Frame(panel)
        forms.grid(row=2, column=0, sticky="ew", pady=(4, 10))
        forms.columnconfigure((0, 1), weight=1, uniform="jobs")
        score = ttk.LabelFrame(forms, text="1. Chấm lô mới", padding=10)
        score.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        score.columnconfigure(1, weight=1)
        self.file_field(score, 0, "Khách hàng", self.score_file)
        ttk.Label(score, text="Ngày chốt").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Entry(score, textvariable=self.period).grid(row=1, column=1, sticky="ew", padx=8)
        ttk.Label(score, text="YYYY-MM-DD").grid(row=1, column=2, sticky="w")
        self.score_button = ttk.Button(
            score, text="Dự đoán & kiểm tra drift", command=lambda: self.submit("score")
        )
        self.score_button.grid(row=2, column=0, columnspan=3, sticky="w", pady=(5, 0))

        evaluate = ttk.LabelFrame(forms, text="2. Đối chiếu kết quả thực tế", padding=10)
        evaluate.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        evaluate.columnconfigure(1, weight=1)
        self.file_field(evaluate, 0, "Nhãn churn", self.labels_file)
        ttk.Label(evaluate, text="Lô đã chấm").grid(row=1, column=0, sticky="w", pady=5)
        self.runs_box = ttk.Combobox(evaluate, textvariable=self.selected_run, state="readonly")
        self.runs_box.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0))
        self.eval_button = ttk.Button(
            evaluate, text="Đối chiếu nhãn", command=lambda: self.submit("evaluate")
        )
        self.eval_button.grid(row=2, column=0, columnspan=3, sticky="w", pady=(5, 0))

        ttk.Label(panel, textvariable=self.progress, wraplength=850).grid(
            row=3, column=0, sticky="w", pady=(0, 4)
        )
        ttk.Label(panel, textvariable=self.overview, font=("Segoe UI", 10, "bold"), wraplength=850).grid(
            row=4, column=0, sticky="w", pady=(0, 5)
        )
        self.tabs = ttk.Notebook(panel)
        self.tabs.grid(row=5, column=0, sticky="nsew")
        self.predictions = self.table(
            "Dự đoán", ("Mã khách", "Rủi ro", "Cảnh báo", "Kịch bản", "Sau mô phỏng"),
            (165, 120, 100, 100, 140),
        )
        self.drift = self.table(
            "Drift (PSI)", ("Đặc trưng", "PSI", "Giá trị mới", "Cảnh báo"), (220, 110, 110, 110)
        )
        self.evaluation_tab = ttk.Frame(self.tabs, padding=14)
        self.tabs.add(self.evaluation_tab, text="Đánh giá model")
        ttk.Label(self.evaluation_tab, textvariable=self.details, wraplength=680, justify="left").pack(
            anchor="nw"
        )
        self.download = ttk.Button(
            panel, text="Tải kết quả (.zip)", command=self.download_results, state="disabled"
        )
        self.download.grid(row=6, column=0, sticky="e", pady=(10, 0))

        window.protocol("WM_DELETE_WINDOW", self.close)
        self.poll()

    def table(self, title, columns, widths):
        tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(tab, text=title)
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        rows = ttk.Treeview(tab, columns=columns, show="headings")
        for column, width in zip(columns, widths):
            rows.heading(column, text=column)
            rows.column(column, width=width, minwidth=85, anchor="w")
        scroll = ttk.Scrollbar(tab, orient="vertical", command=rows.yview)
        rows.configure(yscrollcommand=scroll.set)
        rows.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        return rows

    def file_field(self, frame, row, label, value):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w")
        ttk.Entry(frame, textvariable=value).grid(row=row, column=1, sticky="ew", padx=8)

        def pick():
            path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
            if path:
                value.set(path)

        ttk.Button(frame, text="Chọn CSV", command=pick).grid(row=row, column=2)

    def pick_root(self):
        path = filedialog.askdirectory(title="Chọn thư mục Mlops bên trong Google Drive")
        if path:
            self.drive_path.set(path)
            self.active_job = None
            self.last_result = None
            self.clear_result()

    def poll(self):
        root_text = self.drive_path.get().strip()
        key = (root_text, self.active_job)
        if self.submit_future is not None and self.submit_future.done():
            try:
                self.active_job = self.submit_future.result()
                self.progress.set("Đã gửi lô. Đang chờ Drive đồng bộ và Colab nhận.")
            except (OSError, ValueError) as error:
                self.progress.set(f"Gửi lô thất bại. {error}")
                self.set_busy(False)
            self.submit_future = None
            key = (root_text, self.active_job)
        if self.poll_future is not None and self.poll_future.done():
            if key == self.poll_key:
                self.refresh(*self.poll_future.result())
            self.poll_future = None
        if root_text and self.poll_future is None:
            self.poll_key = key
            self.poll_future = self.executor.submit(read_snapshot, Path(root_text), self.active_job)
        self.window.after(700, self.poll)

    def refresh(self, health, status, archive):
        if recent_signal(health):
            release = health.get("release", "–")
            if health.get("model_ok"):
                self.connection.set(
                    f"Colab đang chạy  ·  Model {release}  ·  Ưu tiên retrain: {health['train_device']}"
                )
            else:
                self.connection.set(f"Colab đang chạy  ·  {health.get('model_message', 'Chưa nạp được model')}")
        elif status.get("state") == "running":
            self.connection.set("Colab đã nhận lô. Đang chờ cập nhật từ phiên xử lý.")
        elif health.get("online"):
            self.connection.set(
                "Đã thấy tín hiệu Colab nhưng đồng bộ Drive đang trễ. Đang chờ bản cập nhật mới."
            )
        else:
            self.connection.set("Đang chờ tín hiệu Colab. Kiểm tra ô nhận yêu cầu và đồng bộ Drive.")

        runs = {run["label"]: run for run in health.get("runs", [])}
        if runs != self.runs:
            self.runs = runs
            self.runs_box.configure(values=list(runs))
            if self.selected_run.get() not in runs:
                self.selected_run.set(next(iter(runs), ""))

        if not status:
            return
        if status.get("state") not in {"done", "error"}:
            self.progress.set(status.get("message", "Colab đang xử lý..."))
            return
        self.progress.set(status["message"])
        self.set_busy(False)
        if status.get("state") == "error":
            return
        if self.last_result != self.active_job:
            self.show_result(status["summary"])
            self.last_result = self.active_job
        self.archive = archive
        self.download.configure(state="normal" if archive else "disabled")
        if archive is None:
            self.progress.set(f"{status['message']} Đang đồng bộ tệp ZIP.")

    def set_busy(self, active):
        state = "disabled" if active else "normal"
        for control in (self.score_button, self.eval_button, self.drive_entry, self.drive_button):
            control.configure(state=state)

    def clear_result(self):
        self.overview.set("")
        self.details.set("")
        for table in (self.predictions, self.drift):
            table.delete(*table.get_children())
        self.archive = None
        self.download.configure(state="disabled")

    def submit(self, kind):
        try:
            root_text = self.drive_path.get().strip()
            if not root_text or not Path(root_text).is_dir():
                raise ValueError("Hãy chọn thư mục Mlops trong Google Drive for desktop.")
            release = None
            if kind == "score":
                source_text = self.score_file.get().strip()
                as_of = self.period.get().strip()
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of):
                    raise ValueError("Nhập ngày chốt theo dạng YYYY-MM-DD.")
                try:
                    date.fromisoformat(as_of)
                except ValueError:
                    raise ValueError("Ngày chốt lô không hợp lệ.") from None
            else:
                run = self.runs.get(self.selected_run.get())
                if not run:
                    raise ValueError("Hãy chọn một lô đã chấm.")
                as_of, release = run["as_of"], run["release"]
                source_text = self.labels_file.get().strip()
            source = Path(source_text)
            if source.suffix.lower() != ".csv" or not source.is_file():
                raise ValueError("Hãy chọn tệp CSV hợp lệ.")
        except (OSError, ValueError) as error:
            messagebox.showerror("Kiểm tra dữ liệu", str(error))
            return
        self.active_job = None
        self.last_result = None
        self.clear_result()
        self.set_busy(True)
        self.progress.set("Đang gửi tệp CSV lên thư mục dùng chung...")
        self.submit_future = self.executor.submit(submit_job, Path(root_text), kind, source, as_of, release)

    def show_result(self, summary):
        if summary["kind"] == "score":
            self.overview.set(
                f"Model {summary['release']}  ·  {summary['scored_count']:,} khách  ·  "
                f"{summary['high_risk_count']:,} nguy cơ cao  ·  "
                f"{summary['psi_alert_count']} đặc trưng hoặc điểm có drift"
            )
            for row in summary["predictions"]:
                self.predictions.insert("", "end", values=(
                    row["customerID"], percent(row["p_churn"]), "Có" if row["flag"] else "–",
                    row["Scenario_ID"], percent(row["Prob_After"]),
                ))
            for row in summary["drift"]:
                self.drift.insert("", "end", values=(
                    row["field"], f"{row['PSI']:.4f}", row["unseen"], "Có" if row["alert"] else "–",
                ))
            self.tabs.select(0)
        else:
            data = summary["metrics"]
            ap = "–" if data.get("AP") is None else f"{data['AP']:.4f}"
            self.overview.set(f"{summary['decision']}  ·  Model đã chấm: {summary['release']}")
            details = [
                f"Độ phủ nhãn {percent(data.get('coverage'))}  ·  AP {ap}  ·  Recall {percent(data.get('recall'))}",
                summary["reason"],
            ]
            comparison = summary.get("candidate_comparison")
            if comparison:
                candidate = comparison["candidate"]
                details.append(
                    f"Kỳ kiểm định {comparison['holdout_as_of']}  ·  "
                    f"Thiết bị retrain: {comparison.get('train_device', '–')}  ·  "
                    f"AP ứng viên {candidate['AP']:.4f}  ·  Recall ứng viên {percent(candidate['recall'])}"
                )
            self.details.set("\n\n".join(details))
            self.tabs.select(self.evaluation_tab)

    def download_results(self):
        if not self.archive:
            return
        destination = filedialog.asksaveasfilename(
            defaultextension=".zip", initialfile="telco_ket_qua.zip", filetypes=[("ZIP", "*.zip")]
        )
        if destination:
            try:
                shutil.copyfile(self.archive, destination)
            except OSError as error:
                messagebox.showerror("Tải kết quả", str(error))
            else:
                self.progress.set(f"Đã lưu kết quả vào {destination}")

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.window.destroy()


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TELCO_DRIVE_ROOT", "")
    window = tk.Tk()
    DemoApp(window, root)
    window.mainloop()
