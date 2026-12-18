"""Ứng dụng Windows cho luồng Telco Churn trên máy local hoặc VPS."""

import ctypes
import json
import os
import queue
import re
import shutil
import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Event
from tkinter import filedialog, messagebox, ttk

from job_store import INITIAL_MODEL_REQUIRED, submit_local_job as submit_job
from remote_client import VpsClient


DEFAULT_ROOT = Path(__file__).resolve().parent.parent.parent / "Mlops"


WM_DESTROY = 0x0002
WM_COPYDATA = 0x004A
WM_COPYGLOBALDATA = 0x0049
WM_DROPFILES = 0x0233
GWLP_WNDPROC = -4
MSGFLT_ALLOW = 1


class Win32DropManager:
    """Đăng ký nhận sự kiện kéo thả tệp từ Windows Explorer cho widget Tkinter."""

    def __init__(self):
        self._hooks = {}
        self._pending = queue.SimpleQueue()
        self._enabled = sys.platform == "win32"
        if not self._enabled:
            return
        self._user32 = ctypes.windll.user32
        self._shell32 = ctypes.windll.shell32

        lresult = ctypes.c_ssize_t
        wparam = ctypes.c_size_t
        lparam = ctypes.c_ssize_t
        self._wndproc_type = ctypes.WINFUNCTYPE(lresult, wintypes.HWND, wintypes.UINT, wparam, lparam)

        is_64bit = ctypes.sizeof(ctypes.c_void_p) == 8
        self._set_wndproc = self._user32.SetWindowLongPtrW if is_64bit else self._user32.SetWindowLongW
        self._set_wndproc.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        self._set_wndproc.restype = ctypes.c_void_p

        self._call_wndproc = self._user32.CallWindowProcW
        self._call_wndproc.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wparam, lparam]
        self._call_wndproc.restype = lresult

        self._drag_accept = self._shell32.DragAcceptFiles
        self._drag_accept.argtypes = [wintypes.HWND, wintypes.BOOL]
        self._drag_accept.restype = None

        self._drag_query = self._shell32.DragQueryFileW
        self._drag_query.argtypes = [wintypes.HANDLE, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
        self._drag_query.restype = wintypes.UINT

        self._drag_finish = self._shell32.DragFinish
        self._drag_finish.argtypes = [wintypes.HANDLE]
        self._drag_finish.restype = None

        self._allow_msg = getattr(self._user32, "ChangeWindowMessageFilterEx", None)
        if self._allow_msg is not None:
            self._allow_msg.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.DWORD, ctypes.c_void_p]
            self._allow_msg.restype = wintypes.BOOL

    def _allow_drop_messages(self, hwnd):
        if self._allow_msg is None:
            return
        for msg in (WM_DROPFILES, WM_COPYDATA, WM_COPYGLOBALDATA):
            self._allow_msg(hwnd, msg, MSGFLT_ALLOW, None)

    def _read_dropped_paths(self, hdrop):
        try:
            count = self._drag_query(hdrop, 0xFFFFFFFF, None, 0)
            paths = []
            for idx in range(count):
                length = self._drag_query(hdrop, idx, None, 0)
                if length <= 0:
                    continue
                buf = ctypes.create_unicode_buffer(length + 1)
                self._drag_query(hdrop, idx, buf, length + 1)
                if buf.value:
                    paths.append(buf.value)
            return paths
        finally:
            self._drag_finish(hdrop)

    def register(self, widget, on_drop, include_children=True):
        """Gắn hỗ trợ kéo thả tệp cho widget (và các widget con nếu có)."""
        if not self._enabled:
            return
        targets = [widget]
        if include_children:
            stack = list(widget.winfo_children())
            while stack:
                child = stack.pop()
                targets.append(child)
                stack.extend(child.winfo_children())

        for target in targets:
            try:
                hwnd = int(target.winfo_id())
            except tk.TclError:
                continue
            if not hwnd or hwnd in self._hooks:
                continue
            self._allow_drop_messages(hwnd)
            self._drag_accept(hwnd, True)

            def make_proc(bound_hwnd):
                def wndproc(h, msg, wp, lp):
                    hook = self._hooks.get(bound_hwnd)
                    old_proc = hook[0] if hook else None
                    if msg == WM_DROPFILES:
                        paths = self._read_dropped_paths(wintypes.HANDLE(wp))
                        # Không gọi widget.after() trực tiếp trong WNDPROC vì mainloop đang nhả GIL.
                        self._pending.put((on_drop, paths))
                        return 0
                    if msg == WM_DESTROY:
                        self._hooks.pop(bound_hwnd, None)
                        if old_proc:
                            self._set_wndproc(bound_hwnd, GWLP_WNDPROC, old_proc)
                            return self._call_wndproc(old_proc, h, msg, wp, lp)
                        return 0
                    if old_proc:
                        return self._call_wndproc(old_proc, h, msg, wp, lp)
                    return 0

                return self._wndproc_type(wndproc)

            callback = make_proc(hwnd)
            old_proc = self._set_wndproc(hwnd, GWLP_WNDPROC, ctypes.cast(callback, ctypes.c_void_p))
            self._hooks[hwnd] = (old_proc, callback)

    def drain(self):
        """Xử lý các sự kiện kéo thả đang chờ trên luồng sự kiện Tkinter."""
        while True:
            try:
                on_drop, paths = self._pending.get_nowait()
            except queue.Empty:
                break
            on_drop(paths)

    def unregister_all(self):
        """Khôi phục WNDPROC gốc cho các cửa sổ đã gắn kéo thả."""
        if not self._enabled:
            return
        for hwnd, (old_proc, _callback) in list(self._hooks.items()):
            self._hooks.pop(hwnd, None)
            if old_proc:
                try:
                    self._set_wndproc(hwnd, GWLP_WNDPROC, old_proc)
                except OSError:
                    pass


class CsvDropZone(tk.Canvas):
    """Vùng kéo thả tệp CSV trực tiếp (có hỗ trợ bấm để chọn khi cần)."""

    def __init__(self, master, variable, empty_title, on_change=None, **kwargs):
        super().__init__(
            master,
            height=78,
            highlightthickness=0,
            bd=0,
            bg="#F8FAFC",
            cursor="hand2",
            **kwargs,
        )
        self.variable = variable
        self.empty_title = empty_title
        self.on_change = on_change
        self.enabled = True
        self.hovered = False
        self._trace_id = self.variable.trace_add("write", lambda *_: self.redraw())
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)
        self.bind("<Destroy>", self._on_destroy)

    def _on_destroy(self, event):
        if event.widget is self and self._trace_id:
            try:
                self.variable.trace_remove("write", self._trace_id)
            except tk.TclError:
                pass
            self._trace_id = None

    def _on_enter(self, _event):
        self.hovered = True
        self.redraw()

    def _on_leave(self, _event):
        self.hovered = False
        self.redraw()

    def _on_click(self, event):
        if not self.enabled:
            return
        if "clear" in self.gettags("current"):
            self.set_path("")
            return
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if path:
            self.set_path(path)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        self.configure(cursor="hand2" if self.enabled else "arrow")
        self.redraw()

    def set_path(self, path_text):
        cleaned = str(path_text).strip() if path_text else ""
        self.variable.set(cleaned)
        if self.on_change:
            self.on_change(cleaned)

    @staticmethod
    def _format_size(path):
        try:
            size = path.stat().st_size
        except OSError:
            return ""
        if size < 1024:
            return f"{size} B"
        if size < 1024 * 1024:
            return f"{size / 1024:.1f} KB"
        return f"{size / (1024 * 1024):.1f} MB"

    @staticmethod
    def _shorten_path(path, max_chars=48):
        text = str(path.parent)
        if len(text) <= max_chars:
            return text
        return "..." + text[-(max_chars - 3):]

    def redraw(self):
        self.delete("all")
        w = max(self.winfo_width(), 240)
        h = max(self.winfo_height(), 78)
        raw = self.variable.get().strip()
        has_file = bool(raw)

        if not self.enabled:
            fill = "#F1F5F9"
            border = "#CBD5E1"
            title_color = "#64748B"
            sub_color = "#94A3B8"
        elif has_file:
            fill = "#ECFDF5" if self.hovered else "#F0FDF4"
            border = "#16A34A"
            title_color = "#166534"
            sub_color = "#4B5563"
        elif self.hovered:
            fill = "#EFF6FF"
            border = "#3B82F6"
            title_color = "#1D4ED8"
            sub_color = "#475569"
        else:
            fill = "#F8FAFC"
            border = "#94A3B8"
            title_color = "#0F172A"
            sub_color = "#64748B"

        dash = () if has_file else (5, 4)
        self.create_rectangle(
            2, 2, w - 3, h - 3,
            fill=fill,
            outline=border,
            width=1.5 if (has_file or self.hovered) else 1.2,
            dash=dash,
        )

        if has_file:
            path = Path(raw)
            size_label = self._format_size(path)
            headline = f"{path.name}  ({size_label})" if size_label else path.name
            if len(headline) > 44:
                headline = headline[:41] + "..."
            subline = f"{self._shorten_path(path, 34)}  ·  Thả tệp khác để thay"
            self.create_text(
                14, h * 0.36,
                text=headline,
                anchor="w",
                fill=title_color,
                font=("Segoe UI", 10, "bold"),
            )
            self.create_text(
                14, h * 0.68,
                text=subline,
                anchor="w",
                fill=sub_color,
                font=("Segoe UI", 9),
            )
            if self.enabled:
                self.create_text(
                    w - 14, h * 0.36,
                    text="Bỏ chọn",
                    anchor="e",
                    fill="#B91C1C",
                    font=("Segoe UI", 9, "underline"),
                    tags=("clear",),
                )
        else:
            self.create_text(
                w / 2, h * 0.38,
                text=self.empty_title,
                anchor="center",
                fill=title_color,
                font=("Segoe UI", 10, "bold"),
            )
            self.create_text(
                w / 2, h * 0.68,
                text="Kéo tệp .csv từ Explorer thả vào đây (hoặc bấm để chọn)",
                anchor="center",
                fill=sub_color,
                font=("Segoe UI", 9),
            )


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


def run_local_worker(root, stop):
    from local_worker import serve_local_demo

    serve_local_demo(root, stop)


def percent(value):
    return "–" if value is None else f"{float(value):.1%}"


def extract_iso_date(path):
    match = re.search(r"(\d{4}-\d{2}-\d{2})", path.stem)
    if not match:
        return None
    try:
        date.fromisoformat(match.group(1))
        return match.group(1)
    except ValueError:
        return None


class DemoApp:
    def __init__(self, window, initial_root, remote=None):
        self.window = window
        self.remote = remote
        window.title("Telco Churn · Giám sát mô hình")
        window.geometry("960x740")
        window.minsize(760, 610)
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.worker_executor = ThreadPoolExecutor(max_workers=1)
        self.worker_stop = Event()
        self.worker_future = None
        self.poll_future = None
        self.poll_key = None
        self.submit_future = None
        self.download_future = None
        self.active_job = None
        self.last_result = None
        self.archive = None
        self.runs = {}
        self.is_busy = False
        self.model_ready = False
        self.needs_initial_model = False

        self.root_path = tk.StringVar(value=remote.url if remote else initial_root)
        self.connection = tk.StringVar(value="Đang kết nối API VPS." if remote else "Đang khởi động bộ xử lý trên máy.")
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
        ttk.Label(connect, text="Máy chủ VPS" if remote else "Thư mục dữ liệu").grid(row=0, column=0, padx=(0, 8))
        ttk.Entry(connect, textvariable=self.root_path, state="readonly").grid(row=0, column=1, sticky="ew")
        self.root_button = ttk.Button(connect, text="Chọn thư mục", command=self.pick_root)
        if not remote:
            self.root_button.grid(row=0, column=2, padx=(8, 0))
        ttk.Label(connect, textvariable=self.connection, wraplength=830).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(7, 0)
        )

        forms = ttk.Frame(panel)
        forms.grid(row=2, column=0, sticky="ew", pady=(4, 10))
        forms.columnconfigure((0, 1), weight=1, uniform="jobs")
        score = ttk.LabelFrame(forms, text="1. Chấm lô mới", padding=10)
        self.score_panel = score
        score.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        score.columnconfigure(1, weight=1)
        self.score_drop = CsvDropZone(
            score,
            self.score_file,
            "Thả tệp CSV khách hàng vào đây",
            on_change=self._on_score_file_change,
        )
        self.score_drop.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 8))
        self.period_controls = (ttk.Label(score, text="Ngày chốt"), ttk.Entry(score, textvariable=self.period),
                                ttk.Label(score, text="YYYY-MM-DD"))
        self.period_controls[0].grid(row=1, column=0, sticky="w", pady=5)
        self.period_controls[1].grid(row=1, column=1, sticky="ew", padx=8)
        self.period_controls[2].grid(row=1, column=2, sticky="w")
        self.score_button = ttk.Button(
            score, text="Dự đoán & kiểm tra drift",
            command=lambda: self.submit("init_train" if self.needs_initial_model else "score"),
        )
        self.score_button.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        evaluate = ttk.LabelFrame(forms, text="2. Đối chiếu kết quả thực tế", padding=10)
        evaluate.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        evaluate.columnconfigure(1, weight=1)
        self.labels_drop = CsvDropZone(
            evaluate,
            self.labels_file,
            "Thả tệp CSV nhãn churn vào đây",
            on_change=self._on_labels_file_change,
        )
        self.labels_drop.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 8))
        ttk.Label(evaluate, text="Lô đã chấm").grid(row=1, column=0, sticky="w", pady=5)
        self.runs_box = ttk.Combobox(evaluate, textvariable=self.selected_run, state="readonly")
        self.runs_box.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0))
        self.eval_button = ttk.Button(
            evaluate, text="Đối chiếu nhãn", command=lambda: self.submit("evaluate")
        )
        self.eval_button.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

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

        window.update_idletasks()
        self.drop_manager = Win32DropManager()
        self.drop_manager.register(score, lambda paths: self.handle_drop("score", paths))
        self.drop_manager.register(evaluate, lambda paths: self.handle_drop("evaluate", paths))

        window.protocol("WM_DELETE_WINDOW", self.close)
        if not remote:
            self.start_worker()
        self.set_busy(False)
        self._drain_drops()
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

    def _on_score_file_change(self, path_text):
        if not path_text or self.needs_initial_model:
            return
        detected = extract_iso_date(Path(path_text))
        if detected:
            self.period.set(detected)

    def _on_labels_file_change(self, path_text):
        if not path_text:
            return
        detected = extract_iso_date(Path(path_text))
        if detected:
            matches = [label for label, run in self.runs.items() if run.get("as_of") == detected]
            if self.remote and len(matches) != 1:
                self.selected_run.set("")
            elif matches:
                self.selected_run.set(matches[0])

    def handle_drop(self, kind, paths):
        if self.is_busy:
            return
        if not paths:
            return
        if len(paths) != 1:
            messagebox.showerror("Thả tệp CSV", "Vui lòng thả đúng 1 tệp CSV mỗi lần.")
            return
        candidate = Path(paths[0])
        if candidate.suffix.lower() != ".csv" or not candidate.is_file():
            messagebox.showerror("Thả tệp CSV", "Vui lòng thả tệp định dạng .csv hợp lệ.")
            return
        target = self.score_drop if kind == "score" else self.labels_drop
        if target.enabled:
            target.set_path(str(candidate))

    def _drain_drops(self):
        self.drop_manager.drain()
        self.window.after(50, self._drain_drops)

    def pick_root(self):
        path = filedialog.askdirectory(title="Chọn thư mục dữ liệu Mlops trên máy")
        if path:
            self.root_path.set(str(Path(path).resolve()))
            self.active_job = None
            self.last_result = None
            self.clear_result()
            self.start_worker()

    def start_worker(self):
        root = Path(self.root_path.get())
        self.worker_stop.set()
        self.worker_stop = Event()
        self.update_model_controls(False, False)
        if not root.is_dir():
            self.worker_future = None
            self.connection.set("Chọn thư mục dữ liệu Mlops có sẵn trên máy.")
            return
        self.connection.set("Đang khởi động bộ xử lý trên máy.")
        self.worker_future = self.worker_executor.submit(run_local_worker, root, self.worker_stop)

    def poll(self):
        root_text = self.root_path.get()
        key = (root_text, self.active_job)
        if self.submit_future is not None and self.submit_future.done():
            try:
                self.active_job = self.submit_future.result()
                self.progress.set("Đã lưu lô. Đang chờ bộ xử lý nhận.")
            except (OSError, ValueError) as error:
                self.progress.set(f"Gửi lô thất bại. {error}")
                self.set_busy(False)
            self.submit_future = None
            key = (root_text, self.active_job)
        if self.poll_future is not None and self.poll_future.done():
            if key == self.poll_key:
                try:
                    self.refresh(*self.poll_future.result())
                except (OSError, ValueError) as error:
                    self.connection.set(f"Kết nối VPS gặp lỗi. {error}")
                    self.update_model_controls(False, False)
            self.poll_future = None
        if root_text and self.poll_future is None:
            self.poll_key = key
            if self.remote:
                self.poll_future = self.executor.submit(self.remote.snapshot, self.active_job)
            else:
                self.poll_future = self.executor.submit(read_snapshot, Path(root_text), self.active_job)
        if self.download_future is not None and self.download_future.done():
            try:
                destination = self.download_future.result()
                self.progress.set(f"Đã lưu kết quả vào {destination}")
            except (OSError, ValueError) as error:
                messagebox.showerror("Tải kết quả", str(error))
            self.download_future = None
            self.download.configure(state="normal" if self.archive else "disabled")
        self.window.after(700, self.poll)

    def refresh(self, health, status, archive):
        online = health.get("worker_online") if self.remote else recent_signal(health)
        ready = bool(health.get("ready" if self.remote else "model_ok") and online)
        needs_initial_model = bool(online and health.get("needs_initial_model"))
        self.update_model_controls(ready, needs_initial_model)
        if self.remote:
            model = health.get("model_version") or health.get("release")
            self.connection.set(f"Đã kết nối VPS · Model {model}" if health.get("ready") else "Đã kết nối API · Đang chờ worker VPS.")
        elif self.worker_future is None:
            self.connection.set("Chọn thư mục dữ liệu Mlops có sẵn trên máy.")
        elif self.worker_future.done():
            error = self.worker_future.exception()
            self.connection.set(f"Bộ xử lý đã dừng. {error or 'Chọn lại thư mục dữ liệu để khởi động.'}")
            if self.is_busy and self.submit_future is None and status.get("state") not in {"done", "error"}:
                self.progress.set("Yêu cầu đã lưu và sẽ được tiếp tục khi mở lại bộ xử lý.")
                self.set_busy(False)
                return
        elif recent_signal(health):
            release = health.get("release", "–")
            if health.get("model_ok"):
                self.connection.set(
                    f"Đang chạy trên máy  ·  Model {release}  ·  {health['train_device']}"
                )
            else:
                self.connection.set(f"Đang chạy trên máy  ·  {health.get('model_message', 'Chưa nạp được model')}")
        elif status.get("state") == "running":
            self.connection.set("Bộ xử lý đã nhận lô và đang làm việc.")
        else:
            self.connection.set("Đang chờ bộ xử lý trên máy.")
        if needs_initial_model:
            self.connection.set(INITIAL_MODEL_REQUIRED)

        runs = {run["label"]: run for run in health.get("runs", [])}
        if runs != self.runs:
            self.runs = runs
            self.runs_box.configure(values=list(runs))
            if self.selected_run.get() not in runs:
                matched = ""
                labels_text = self.labels_file.get().strip()
                if labels_text:
                    detected = extract_iso_date(Path(labels_text))
                    if detected:
                        matches = [label for label, run in runs.items() if run.get("as_of") == detected]
                        if matches and (not self.remote or len(matches) == 1):
                            matched = matches[0]
                fallback = "" if self.remote and labels_text else next(iter(runs), "")
                self.selected_run.set(matched or fallback)

        if not status:
            return
        if status.get("state") not in {"done", "error"}:
            self.progress.set(status.get("message", "Đang xử lý..."))
            return
        self.progress.set(status["message"])
        self.set_busy(False)
        if status.get("state") == "error":
            return
        if self.last_result != self.active_job:
            self.show_result(status["summary"])
            self.last_result = self.active_job
        self.archive = archive
        self.download.configure(state="normal" if archive and self.download_future is None else "disabled")
        if archive is None:
            self.progress.set(f"{status['message']} Đang kiểm tra tệp ZIP.")

    def update_model_controls(self, ready, needs_initial_model):
        changed = (self.model_ready, self.needs_initial_model) != (ready, needs_initial_model)
        previous_init = self.needs_initial_model
        self.model_ready, self.needs_initial_model = ready, needs_initial_model
        if not changed:
            return
        if previous_init != needs_initial_model:
            self.score_panel.configure(text="1. Khởi tạo mô hình gốc" if needs_initial_model else "1. Chấm lô mới")
            self.score_button.configure(text="Khởi tạo mô hình gốc" if needs_initial_model else "Dự đoán & kiểm tra drift")
            self.score_drop.empty_title = ("Thả CSV lịch sử có nhãn Churn" if needs_initial_model
                                           else "Thả tệp CSV khách hàng vào đây")
            for control in self.period_controls:
                if needs_initial_model:
                    control.grid_remove()
                else:
                    control.grid()
            if ready and self.active_job:
                self.score_drop.set_path("")
        self.set_busy(self.is_busy)

    def set_busy(self, active):
        self.is_busy = bool(active)
        can_submit = not active and (self.model_ready or self.needs_initial_model)
        can_evaluate = not active and self.model_ready
        self.score_button.configure(state="normal" if can_submit else "disabled")
        self.eval_button.configure(state="normal" if can_evaluate else "disabled")
        self.root_button.configure(state="disabled" if active else "normal")
        self.runs_box.configure(state="readonly" if can_evaluate else "disabled")
        self.score_drop.set_enabled(can_submit)
        self.labels_drop.set_enabled(can_evaluate)

    def clear_result(self):
        self.overview.set("")
        self.details.set("")
        for table in (self.predictions, self.drift):
            table.delete(*table.get_children())
        self.archive = None
        self.download.configure(state="disabled")

    def submit(self, kind):
        try:
            root_text = self.root_path.get()
            if not self.remote and (not root_text or not Path(root_text).is_dir()):
                raise ValueError("Hãy chọn thư mục dữ liệu Mlops có sẵn trên máy.")
            if not self.remote and (self.worker_future is None or self.worker_future.done()):
                raise ValueError("Chọn lại thư mục dữ liệu để khởi động bộ xử lý trước khi gửi lô.")
            release = None
            score_run_id = None
            if kind == "init_train":
                source_text = self.score_file.get().strip()
                as_of = date.today().isoformat()
            elif not self.model_ready:
                raise ValueError(INITIAL_MODEL_REQUIRED if self.needs_initial_model else "Chờ worker và mô hình sẵn sàng.")
            elif kind == "score":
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
                score_run_id = run.get("score_run_id")
                source_text = self.labels_file.get().strip()
            if not source_text:
                raise ValueError("Hãy thả hoặc chọn tệp CSV hợp lệ.")
            source = Path(source_text)
            if source.suffix.lower() != ".csv" or not source.is_file():
                raise ValueError("Hãy thả hoặc chọn tệp CSV hợp lệ.")
        except (OSError, ValueError) as error:
            messagebox.showerror("Kiểm tra dữ liệu", str(error))
            return
        self.active_job = None
        self.last_result = None
        self.clear_result()
        self.set_busy(True)
        if self.remote:
            self.progress.set("Đang gửi CSV đến VPS...")
            self.submit_future = self.executor.submit(self.submit_remote, kind, source, as_of, score_run_id)
        else:
            self.progress.set("Đang gửi tệp CSV lên thư mục dùng chung...")
            self.submit_future = self.executor.submit(submit_job, Path(root_text), kind, source, as_of, release)

    def submit_remote(self, kind, source, as_of, score_run_id):
        return self.remote.submit(kind, source, as_of, score_run_id)["job_id"]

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
        elif summary["kind"] == "init_train":
            self.overview.set(f"Đã khởi tạo {summary['release']} · Phiên bản {summary['model_version']}")
            rows = [f"Ngưỡng dự đoán {summary['threshold']:.4f}"]
            for split, metrics in summary["baseline"].items():
                rows.append(f"{split} · {metrics['n']:,} khách · AP {metrics['AP']:.4f} · Recall {percent(metrics['recall'])}")
            self.details.set("\n".join(rows))
            self.tabs.select(self.evaluation_tab)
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
            if self.remote:
                self.download.configure(state="disabled")
                self.download_future = self.executor.submit(self.download_remote, self.archive, destination)
                return
            try:
                shutil.copyfile(self.archive, destination)
            except OSError as error: 
                messagebox.showerror("Tải kết quả", str(error))
            else:
                self.progress.set(f"Đã lưu kết quả vào {destination}")

    def download_remote(self, job_id, destination):
        self.remote.download(job_id, destination)
        return destination

    def close(self):
        self.drop_manager.unregister_all()
        self.worker_stop.set()
        self.worker_executor.shutdown(wait=False, cancel_futures=True)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.window.destroy()


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TELCO_ROOT") or DEFAULT_ROOT
    window = tk.Tk()
    try:
        remote = VpsClient.from_env()
    except ValueError as error:
        messagebox.showerror("Cấu hình VPS", str(error))
        window.destroy()
    else:
        DemoApp(window, str(Path(root).resolve()), remote)
        window.mainloop()
