import http.client
import json
import os
import queue
import re
import socket
import subprocess
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from tkinter import messagebox, ttk
from typing import Dict, List, Optional
from urllib.parse import urlparse


DEFAULT_BENCHMARK_PROMPT = (
    "Please write one concise paragraph explaining what a transistor does "
    "in plain English, for a first-year electronics student."
)

DEFAULT_MAX_PREDICT_TOKENS = 20000
BENCHMARK_VIEW_LIMIT = 12000
BENCHMARK_UPDATE_INTERVAL_S = 0.20
BENCHMARK_UPDATE_MIN_CHARS = 120
ANSI_TAIL_BUFFER_CHARS = 256
DEFAULT_OLLAMA_API_HOST = "http://127.0.0.1:11434"
API_CONNECT_TIMEOUT_S = 300.0


@dataclass
class ModelRecord:
    name: str
    model_id: str
    size_text: str
    size_bytes: int
    first_seen_text: str
    first_seen_sort_value: float
    loaded: bool = False
    processor_text: str = ""
    processor_sort_value: float = -1.0
    context_text: str = ""
    context_value: int = -1
    until_text: str = ""
    benchmark_total_s: Optional[float] = None
    benchmark_load_s: Optional[float] = None
    benchmark_prompt_rate: Optional[float] = None
    benchmark_eval_rate: Optional[float] = None
    benchmark_prompt_count: Optional[int] = None
    benchmark_eval_count: Optional[int] = None
    benchmarked_at: str = ""
    benchmark_incomplete: bool = False
    benchmark_stale: bool = False


class BenchmarkDialog:
    def __init__(self, owner, stop_current_callback, stop_run_callback):
        self.owner = owner
        self.stop_current_callback = stop_current_callback
        self.stop_run_callback = stop_run_callback
        self.window = tk.Toplevel(owner)
        self.window.title("Benchmark Running")
        self.window.geometry("900x520")
        self.window.minsize(720, 420)
        self.window.transient(owner)
        self.window.grab_set()
        self.window.protocol("WM_DELETE_WINDOW", self._on_close)

        outer = ttk.Frame(self.window, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        self.status_var = tk.StringVar(value="Preparing benchmark...")
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w", pady=(0, 6))

        self.model_var = tk.StringVar(value="")
        ttk.Label(outer, textvariable=self.model_var).pack(anchor="w", pady=(0, 8))

        body = ttk.Frame(outer)
        body.pack(fill=tk.BOTH, expand=True)

        self.text = tk.Text(body, wrap="word")
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.text.configure(state=tk.DISABLED)

        yscroll = ttk.Scrollbar(body, orient=tk.VERTICAL, command=self.text.yview)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.configure(yscrollcommand=yscroll.set)


        buttons = ttk.Frame(outer)
        buttons.pack(fill=tk.X, pady=(8, 0))

        self.stop_current_button = ttk.Button(buttons, text="Stop This Benchmark", command=self.stop_current_callback)
        self.stop_current_button.pack(side=tk.LEFT)

        self.stop_run_button = ttk.Button(buttons, text="Stop Benchmark Run", command=self.stop_run_callback)
        self.stop_run_button.pack(side=tk.LEFT, padx=(8, 0))

        self.close_button = ttk.Button(buttons, text="Close", command=self.close)
        self.close_button.pack(side=tk.RIGHT)
        self.close_button.configure(state=tk.DISABLED)

        self.finished = False
        self.display_font = tkfont.nametofont(self.text.cget("font"))

    def _wrap_display_text(self, content):
        if not content:
            return ""
        try:
            pixel_width = max(120, self.text.winfo_width() - 24)
        except Exception:
            pixel_width = 800

        wrapped_lines = []
        for raw_line in content.split("\n"):
            if not raw_line:
                wrapped_lines.append("")
                continue
            words = raw_line.split()
            if not words:
                wrapped_lines.append("")
                continue
            current = words[0]
            for word in words[1:]:
                trial = current + " " + word
                try:
                    fits = self.display_font.measure(trial) <= pixel_width
                except Exception:
                    fits = len(trial) <= 100
                if fits:
                    current = trial
                else:
                    wrapped_lines.append(current)
                    current = word
            if current:
                wrapped_lines.append(current)
        return "\n".join(wrapped_lines)

    def _on_close(self):
        if self.finished:
            self.close()

    def set_status(self, text):
        self.status_var.set(text)

    def set_model(self, text):
        self.model_var.set(text)

    def set_text(self, content):
        content = self._wrap_display_text(content)
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert(tk.END, content)
        self.text.see(tk.END)
        self.text.configure(state=tk.DISABLED)

    def append_text(self, content):
        content = self._wrap_display_text(content)
        self.text.configure(state=tk.NORMAL)
        self.text.insert(tk.END, content)
        self.text.see(tk.END)
        self.text.configure(state=tk.DISABLED)

    def mark_finished(self, status_text):
        self.finished = True
        self.status_var.set(status_text)
        self.stop_current_button.configure(state=tk.DISABLED)
        self.stop_run_button.configure(state=tk.DISABLED)
        self.close_button.configure(state=tk.NORMAL)

    def close(self):
        try:
            self.window.grab_release()
        except Exception:
            pass
        self.window.destroy()


class PlotDialog:
    METRICS = [
        ("Model Size (bytes)", "size_bytes"),
        ("First Seen (epoch)", "first_seen_sort_value"),
        ("Context", "context_value"),
        ("Processor GPU %", "processor_sort_value"),
        ("Benchmark Total (s)", "benchmark_total_s"),
        ("Benchmark Load (s)", "benchmark_load_s"),
        ("Prompt tok/s", "benchmark_prompt_rate"),
        ("Eval tok/s", "benchmark_eval_rate"),
        ("Prompt token count", "benchmark_prompt_count"),
        ("Eval token count", "benchmark_eval_count"),
    ]

    def __init__(self, owner, manager):
        self.owner = owner
        self.manager = manager
        self.window = tk.Toplevel(owner)
        self.window.title("Benchmark Scatter Plot")
        self.window.geometry("980x720")
        self.window.minsize(760, 520)
        self.window.transient(owner)

        self.metric_by_label = {label: key for label, key in self.METRICS}
        self.label_by_metric = {key: label for label, key in self.METRICS}
        self.points = []

        outer = ttk.Frame(self.window, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        controls = ttk.Frame(outer)
        controls.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(controls, text="X axis:").pack(side=tk.LEFT)
        self.x_var = tk.StringVar(value="Model Size (bytes)")
        self.x_combo = ttk.Combobox(controls, textvariable=self.x_var, values=[label for label, _ in self.METRICS], state="readonly", width=24)
        self.x_combo.pack(side=tk.LEFT, padx=(6, 12))

        ttk.Label(controls, text="Y axis:").pack(side=tk.LEFT)
        self.y_var = tk.StringVar(value="Eval tok/s")
        self.y_combo = ttk.Combobox(controls, textvariable=self.y_var, values=[label for label, _ in self.METRICS], state="readonly", width=24)
        self.y_combo.pack(side=tk.LEFT, padx=(6, 12))

        self.refresh_button = ttk.Button(controls, text="Redraw", command=self.redraw)
        self.refresh_button.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="")
        ttk.Label(controls, textvariable=self.status_var).pack(side=tk.RIGHT)

        canvas_frame = ttk.Frame(outer)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(canvas_frame, background="white", highlightthickness=1, highlightbackground="#b0b0b0")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        yscroll = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        xscroll = ttk.Scrollbar(outer, orient=tk.HORIZONTAL, command=self.canvas.xview)
        xscroll.pack(fill=tk.X)
        self.canvas.configure(xscrollcommand=xscroll.set, yscrollcommand=yscroll.set)

        self.tooltip = tk.Label(self.canvas, text="", background="#ffffe0", relief=tk.SOLID, borderwidth=1, padx=4, pady=2)
        self.tooltip.place_forget()

        self.x_combo.bind("<<ComboboxSelected>>", lambda event: self.redraw())
        self.y_combo.bind("<<ComboboxSelected>>", lambda event: self.redraw())
        self.canvas.bind("<Configure>", lambda event: self.redraw())
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda event: self.tooltip.place_forget())

        self.redraw()

    def _metric_value(self, record, metric_key):
        value = getattr(record, metric_key, None)
        if value is None:
            return None
        try:
            numeric = float(value)
        except Exception:
            return None
        if metric_key == "context_value" and numeric < 0:
            return None
        if metric_key == "processor_sort_value" and numeric < 0:
            return None
        return numeric

    def redraw(self):
        self.canvas.delete("all")
        self.tooltip.place_forget()
        self.points = []

        x_metric = self.metric_by_label.get(self.x_var.get())
        y_metric = self.metric_by_label.get(self.y_var.get())
        if not x_metric or not y_metric:
            self.status_var.set("Select X and Y metrics.")
            return

        width = max(640, self.canvas.winfo_width())
        height = max(420, self.canvas.winfo_height())
        left = 80
        right = 30
        top = 30
        bottom = 80

        usable_w = max(120, width - left - right)
        usable_h = max(120, height - top - bottom)

        rows = []
        for record in self.manager.records_by_name.values():
            x = self._metric_value(record, x_metric)
            y = self._metric_value(record, y_metric)
            if x is None or y is None:
                continue
            rows.append((record.name, x, y))

        if not rows:
            self.status_var.set("No models have both selected metrics.")
            self.canvas.create_text(width // 2, height // 2, text="No plottable data for the selected metrics.")
            return

        x_values = [row[1] for row in rows]
        y_values = [row[2] for row in rows]
        x_min = min(x_values)
        x_max = max(x_values)
        y_min = min(y_values)
        y_max = max(y_values)

        if x_min == x_max:
            spread = abs(x_min) * 0.05 if x_min else 1.0
            x_min -= spread
            x_max += spread
        if y_min == y_max:
            spread = abs(y_min) * 0.05 if y_min else 1.0
            y_min -= spread
            y_max += spread

        self.canvas.create_line(left, height - bottom, width - right, height - bottom)
        self.canvas.create_line(left, height - bottom, left, top)

        for i in range(6):
            frac = i / 5.0
            x_pixel = left + usable_w * frac
            y_pixel = height - bottom - usable_h * frac
            x_value = x_min + (x_max - x_min) * frac
            y_value = y_min + (y_max - y_min) * frac
            self.canvas.create_line(x_pixel, height - bottom - 4, x_pixel, height - bottom + 4)
            self.canvas.create_line(left - 4, y_pixel, left + 4, y_pixel)
            self.canvas.create_text(x_pixel, height - bottom + 18, text=self._format_axis_value(x_value), anchor="n")
            self.canvas.create_text(left - 8, y_pixel, text=self._format_axis_value(y_value), anchor="e")

        self.canvas.create_text(left + usable_w / 2, height - 24, text=self.x_var.get())
        self.canvas.create_text(24, top + usable_h / 2, text=self.y_var.get(), angle=90)

        for name, x_value, y_value in rows:
            px = left + ((x_value - x_min) / (x_max - x_min)) * usable_w
            py = height - bottom - ((y_value - y_min) / (y_max - y_min)) * usable_h
            item = self.canvas.create_oval(px - 4, py - 4, px + 4, py + 4, fill="black", outline="")
            self.points.append({
                "item": item,
                "name": name,
                "x": px,
                "y": py,
                "x_value": x_value,
                "y_value": y_value,
            })

        self.canvas.configure(scrollregion=(0, 0, width, height))
        self.status_var.set("Plotted %d model(s)." % len(rows))

    def _format_axis_value(self, value):
        value = float(value)
        abs_value = abs(value)
        if abs_value >= 1000000000:
            return "%.3g" % value
        if abs_value >= 1000000:
            return "%.3g" % value
        if abs_value >= 1000:
            return "%.4g" % value
        if abs_value >= 1:
            return "%.4g" % value
        if abs_value == 0:
            return "0"
        return "%.3g" % value

    def _on_motion(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        nearest = None
        nearest_dist2 = None
        for point in self.points:
            dx = canvas_x - point["x"]
            dy = canvas_y - point["y"]
            dist2 = dx * dx + dy * dy
            if nearest is None or dist2 < nearest_dist2:
                nearest = point
                nearest_dist2 = dist2

        if nearest is None or nearest_dist2 is None or nearest_dist2 > 10 * 10:
            self.tooltip.place_forget()
            return

        text = "%s\nX: %s\nY: %s" % (
            nearest["name"],
            self._format_axis_value(nearest["x_value"]),
            self._format_axis_value(nearest["y_value"]),
        )
        self.tooltip.configure(text=text)
        self.tooltip.place(x=event.x + 16, y=event.y + 16)


class OllamaModelManager:
    def __init__(self, root):
        self.root = root
        self.root.title("Ollama Model Manager")
        self.root.geometry("1520x840")
        self.root.minsize(1180, 680)

        self.records_by_name: Dict[str, ModelRecord] = {}
        self.sort_column = "name"
        self.sort_reverse = False

        self.worker_queue = queue.Queue()
        self.worker_thread = None
        self.busy = False
        self.ps_after_id = None

        self.benchmark_dialog = None
        self.plot_dialog = None
        self.current_benchmark_stop_event = None
        self.stop_benchmark_run_event = None
        self.current_benchmark_model_name = None

        self.data_dir = self._get_data_dir()
        self.benchmarks_path = os.path.join(self.data_dir, "benchmarks.json")
        self.benchmark_cache = self._load_benchmarks()
        self.install_times_path = os.path.join(self.data_dir, "model_first_seen.json")
        self.install_time_cache = self._load_install_times()

        self._build_ui()
        self.refresh_models()
        self.root.after(100, self._process_worker_queue)
        self.root.after(1000, self._schedule_ps_refresh)

    def _get_data_dir(self):
        appdata = os.getenv("APPDATA")
        base = appdata if appdata else os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base, "OllamaModelManager")
        os.makedirs(path, exist_ok=True)
        return path

    def _load_benchmarks(self):
        if not os.path.exists(self.benchmarks_path):
            return {}
        try:
            with open(self.benchmarks_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    def _save_benchmarks(self):
        temp_path = self.benchmarks_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(self.benchmark_cache, handle, indent=2)
        os.replace(temp_path, self.benchmarks_path)

    def _load_install_times(self):
        if not os.path.exists(self.install_times_path):
            return {}
        try:
            with open(self.install_times_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    def _save_install_times(self):
        temp_path = self.install_times_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(self.install_time_cache, handle, indent=2)
        os.replace(temp_path, self.install_times_path)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(main)
        top.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(top, text="Model name:").pack(side=tk.LEFT)
        self.model_entry = ttk.Entry(top, width=36)
        self.model_entry.pack(side=tk.LEFT, padx=(6, 8))
        self.model_entry.bind("<Return>", lambda event: self.pull_named_model())

        self.pull_button = ttk.Button(top, text="Pull / Update Named Model", command=self.pull_named_model)
        self.pull_button.pack(side=tk.LEFT, padx=(0, 8))

        self.refresh_button = ttk.Button(top, text="Refresh", command=self.refresh_models)
        self.refresh_button.pack(side=tk.LEFT, padx=(0, 8))

        self.refresh_ps_button = ttk.Button(top, text="Refresh Loaded Status", command=self.refresh_ps_only)
        self.refresh_ps_button.pack(side=tk.LEFT, padx=(0, 8))

        self.update_selected_button = ttk.Button(top, text="Update Selected", command=self.update_selected)
        self.update_selected_button.pack(side=tk.LEFT, padx=(0, 8))

        self.update_all_button = ttk.Button(top, text="Update All", command=self.update_all)
        self.update_all_button.pack(side=tk.LEFT, padx=(0, 8))

        self.remove_button = ttk.Button(top, text="Remove Selected", command=self.remove_selected)
        self.remove_button.pack(side=tk.LEFT)

        options = ttk.LabelFrame(main, text="Loaded-model refresh and benchmark settings", padding=8)
        options.pack(fill=tk.X, pady=(0, 8))

        ps_row = ttk.Frame(options)
        ps_row.pack(fill=tk.X, pady=(0, 6))

        self.auto_ps_var = tk.BooleanVar(value=True)
        self.auto_ps_check = ttk.Checkbutton(ps_row, text="Auto-refresh loaded model status", variable=self.auto_ps_var)
        self.auto_ps_check.pack(side=tk.LEFT)

        ttk.Label(ps_row, text="every").pack(side=tk.LEFT, padx=(10, 4))
        self.ps_interval_var = tk.StringVar(value="10")
        self.ps_interval_spin = tk.Spinbox(ps_row, from_=2, to=3600, width=6, textvariable=self.ps_interval_var)
        self.ps_interval_spin.pack(side=tk.LEFT)
        ttk.Label(ps_row, text="seconds").pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(ps_row, text="Benchmark data:").pack(side=tk.LEFT, padx=(16, 4))
        self.benchmark_file_var = tk.StringVar(value=self.benchmarks_path)
        ttk.Entry(ps_row, textvariable=self.benchmark_file_var, state="readonly", width=70).pack(side=tk.LEFT, fill=tk.X, expand=True)

        prompt_row = ttk.Frame(options)
        prompt_row.pack(fill=tk.BOTH, expand=False)

        budget_row = ttk.Frame(options)
        budget_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(budget_row, text="Benchmark max output tokens:").pack(side=tk.LEFT)
        self.max_predict_var = tk.StringVar(value=str(DEFAULT_MAX_PREDICT_TOKENS))
        self.max_predict_spin = tk.Spinbox(budget_row, from_=1, to=200000, increment=1000, width=10, textvariable=self.max_predict_var)
        self.max_predict_spin.pack(side=tk.LEFT, padx=(6, 6))
        ttk.Label(budget_row, text="(sent as num_predict; generation stops at this token budget)").pack(side=tk.LEFT)

        left_prompt = ttk.Frame(prompt_row)
        left_prompt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(left_prompt, text="Benchmark prompt:").pack(anchor="w")
        self.prompt_text = tk.Text(left_prompt, height=4, wrap="word")
        self.prompt_text.pack(fill=tk.X, expand=True, pady=(2, 0))
        self.prompt_text.insert("1.0", DEFAULT_BENCHMARK_PROMPT)

        right_prompt = ttk.Frame(prompt_row)
        right_prompt.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))

        self.benchmark_selected_button = ttk.Button(
            right_prompt,
            text="Benchmark Selected",
            command=self.benchmark_selected,
            width=22,
        )
        self.benchmark_selected_button.pack(fill=tk.X, pady=(0, 6))

        self.benchmark_all_button = ttk.Button(
            right_prompt,
            text="Benchmark All",
            command=self.benchmark_all,
            width=22,
        )
        self.benchmark_all_button.pack(fill=tk.X, pady=(0, 6))

        self.clear_benchmarks_button = ttk.Button(
            right_prompt,
            text="Clear Selected Benchmarks",
            command=self.clear_selected_benchmarks,
            width=22,
        )
        self.clear_benchmarks_button.pack(fill=tk.X, pady=(0, 6))

        self.scatter_plot_button = ttk.Button(
            right_prompt,
            text="Scatter Plot...",
            command=self.open_scatter_plot,
            width=22,
        )
        self.scatter_plot_button.pack(fill=tk.X)

        mid = ttk.Frame(main)
        mid.pack(fill=tk.BOTH, expand=True)

        columns = (
            "name",
            "id",
            "size",
            "modified",
            "loaded",
            "processor",
            "context",
            "until",
            "bench_total",
            "bench_load",
            "prompt_rate",
            "eval_rate",
            "bench_when",
        )

        self.tree = ttk.Treeview(mid, columns=columns, show="headings", selectmode="extended")
        headings = {
            "name": "Name",
            "id": "ID",
            "size": "Size",
            "modified": "First Seen",
            "loaded": "Loaded",
            "processor": "Processor",
            "context": "Context",
            "until": "Until",
            "bench_total": "Bench Total",
            "bench_load": "Bench Load",
            "prompt_rate": "Prompt tok/s",
            "eval_rate": "Eval tok/s",
            "bench_when": "Benchmarked",
        }
        for column, label in headings.items():
            self.tree.heading(column, text=label, command=lambda col=column: self.sort_tree(col))

        self.tree.column("name", width=260, anchor=tk.W, stretch=False)
        self.tree.column("id", width=125, anchor=tk.W, stretch=False)
        self.tree.column("size", width=90, anchor=tk.E, stretch=False)
        self.tree.column("modified", width=130, anchor=tk.W, stretch=False)
        self.tree.column("loaded", width=75, anchor=tk.CENTER, stretch=False)
        self.tree.column("processor", width=140, anchor=tk.W, stretch=False)
        self.tree.column("context", width=90, anchor=tk.E, stretch=False)
        self.tree.column("until", width=170, anchor=tk.W, stretch=False)
        self.tree.column("bench_total", width=110, anchor=tk.E, stretch=False)
        self.tree.column("bench_load", width=110, anchor=tk.E, stretch=False)
        self.tree.column("prompt_rate", width=110, anchor=tk.E, stretch=False)
        self.tree.column("eval_rate", width=110, anchor=tk.E, stretch=False)
        self.tree.column("bench_when", width=165, anchor=tk.W, stretch=False)

        yscroll = ttk.Scrollbar(mid, orient=tk.VERTICAL, command=self.tree.yview)
        xscroll = ttk.Scrollbar(main, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        xscroll.pack(fill=tk.X)

        bottom = ttk.Frame(main)
        bottom.pack(fill=tk.BOTH, expand=False, pady=(8, 0))

        status_row = ttk.Frame(bottom)
        status_row.pack(fill=tk.X, pady=(0, 6))

        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(status_row, textvariable=self.status_var)
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.progress = ttk.Progressbar(status_row, mode="indeterminate", length=180)
        self.progress.pack(side=tk.RIGHT)

        log_row = ttk.Frame(bottom)
        log_row.pack(fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(log_row, height=12, wrap="word")
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.log_text.configure(state=tk.DISABLED)

        log_scroll = ttk.Scrollbar(log_row, orient=tk.VERTICAL, command=self.log_text.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=log_scroll.set)

        action_row = ttk.Frame(bottom)
        action_row.pack(fill=tk.X, pady=(6, 0))
        self.clear_log_button = ttk.Button(action_row, text="Clear Log", command=self.clear_log)
        self.clear_log_button.pack(side=tk.LEFT)
        self.copy_log_button = ttk.Button(action_row, text="Copy Log", command=self.copy_log)
        self.copy_log_button.pack(side=tk.LEFT, padx=(8, 0))

    def _startupinfo(self):
        startupinfo = None
        creationflags = 0
        if hasattr(subprocess, "STARTUPINFO"):
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW
        return startupinfo, creationflags

    def _run_capture(self, args):
        startupinfo, creationflags = self._startupinfo()
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            startupinfo=startupinfo,
            creationflags=creationflags,
            check=False,
            shell=False,
        )

    def _run_streaming(self, args, log_prefix=None):
        startupinfo, creationflags = self._startupinfo()
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            startupinfo=startupinfo,
            creationflags=creationflags,
            shell=False,
        )

        try:
            while True:
                line = proc.stdout.readline()
                if line == "" and proc.poll() is not None:
                    break
                if line:
                    text = self._clean_output_text(line.rstrip("\r\n"))
                    if not text:
                        continue
                    if log_prefix:
                        text = "[%s] %s" % (log_prefix, text)
                    self.worker_queue.put(("log", text))
        finally:
            return_code = proc.wait()

        return return_code

    def _get_list_output(self):
        result = self._run_capture(["ollama", "ls"])
        if result.returncode == 0:
            return result.stdout
        error_text = result.stderr.strip() or result.stdout.strip() or "Could not run ollama ls"
        raise RuntimeError(error_text)

    def _get_ps_output(self):
        result = self._run_capture(["ollama", "ps"])
        if result.returncode == 0:
            return result.stdout
        error_text = result.stderr.strip() or result.stdout.strip() or "Could not run ollama ps"
        raise RuntimeError(error_text)

    def _stop_model(self, model_name):
        result = self._run_capture(["ollama", "stop", model_name])
        return result.returncode, self._clean_output_text((result.stdout or "") + "\n" + (result.stderr or ""))

    def _get_ollama_api_base(self):
        raw = os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_API_HOST).strip()
        if not raw:
            raw = DEFAULT_OLLAMA_API_HOST
        if not re.match(r"^https?://", raw, flags=re.IGNORECASE):
            raw = "http://" + raw

        parsed = urlparse(raw)
        scheme = parsed.scheme.lower() if parsed.scheme else "http"
        netloc = parsed.netloc or parsed.path
        path = parsed.path.rstrip("/")
        if not netloc:
            netloc = "127.0.0.1:11434"

        host = netloc
        port = None
        if netloc.startswith("["):
            closing = netloc.find("]")
            if closing != -1:
                host = netloc[:closing + 1]
                remainder = netloc[closing + 1:]
                if remainder.startswith(":"):
                    port = remainder[1:]
        elif ":" in netloc:
            host, port = netloc.rsplit(":", 1)

        host_normalized = host.strip().lower()
        local_host_aliases = {"0.0.0.0", "::", "[::]", "localhost", "127.0.0.1", "::1", "[::1]"}
        is_local_alias = host_normalized in local_host_aliases
        if is_local_alias:
            host = "127.0.0.1"

        if not port:
            if is_local_alias or host == "127.0.0.1":
                port = "11434"
            elif scheme == "https":
                port = "443"
            else:
                port = "80"

        netloc = "%s:%s" % (host, port)

        return scheme, netloc, path

    def _open_ollama_api_connection(self):
        scheme, netloc, path_prefix = self._get_ollama_api_base()
        if scheme == "https":
            connection = http.client.HTTPSConnection(netloc, timeout=API_CONNECT_TIMEOUT_S)
        else:
            connection = http.client.HTTPConnection(netloc, timeout=API_CONNECT_TIMEOUT_S)
        return connection, path_prefix

    def _set_response_read_timeout(self, response, timeout_s):
        try:
            if response is not None and getattr(response, "fp", None) is not None:
                raw = getattr(response.fp, "raw", None)
                sock = getattr(raw, "_sock", None)
                if sock is not None:
                    sock.settimeout(timeout_s)
                    return True
        except Exception:
            pass
        return False

    def _get_running_model_names(self):
        ps_output = self._get_ps_output()
        running = self.parse_ps(ps_output)
        names = sorted(running.keys())
        return names

    def _unload_running_models(self, worker_log=None, reason_text=None, max_rounds=4):
        last_names = []
        for round_index in range(max_rounds):
            names = self._get_running_model_names()
            last_names = names
            if not names:
                return []
            if worker_log is not None and reason_text and round_index == 0:
                worker_log("Unloading currently loaded model(s) %s: %s" % (reason_text, ", ".join(names)))
            for name in names:
                rc, stop_text = self._stop_model(name)
                if worker_log is not None:
                    if stop_text.strip():
                        worker_log("[%s] ollama stop: %s" % (name, stop_text.strip()))
                    elif rc == 0:
                        worker_log("[%s] Model unloaded." % name)
                time.sleep(0.15)
            time.sleep(0.30)
        remaining = self._get_running_model_names()
        if remaining:
            raise RuntimeError("Could not unload model(s): %s" % ", ".join(remaining))
        return last_names

    def _clean_output_text(self, text):
        ansi_pattern = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
        osc_pattern = re.compile(r"\x1b\].*?(?:\x07|\x1b\\)", re.DOTALL)
        text = osc_pattern.sub("", text)
        text = ansi_pattern.sub("", text)
        text = text.replace("\x00", "")
        text = text.replace("\r\n", "\n")
        return text

    def _sanitize_terminal_text(self, text):
        text = self._clean_output_text(text)
        text = re.sub(r"\x1b[P^_].*?(?:\x1b\\)", "", text, flags=re.DOTALL)
        lines = []
        current = []

        for ch in text:
            if ch == "\r":
                current = []
            elif ch == "\n":
                line = "".join(current).rstrip()
                if line:
                    lines.append(line)
                elif lines and lines[-1] != "":
                    lines.append("")
                current = []
            elif ch == "\b":
                if current:
                    current.pop()
            elif ch == "\t":
                current.append("\t")
            elif ord(ch) < 32 or ord(ch) == 127:
                continue
            elif 0x2800 <= ord(ch) <= 0x28FF:
                continue
            else:
                category = unicodedata.category(ch)
                if category.startswith("C"):
                    continue
                current.append(ch)

        tail = "".join(current).rstrip()
        if tail:
            lines.append(tail)

        cleaned_lines = []
        blank_run = 0
        for line in lines:
            if line.strip():
                cleaned_lines.append(line)
                blank_run = 0
            else:
                blank_run += 1
                if blank_run <= 1:
                    cleaned_lines.append("")

        return "\n".join(cleaned_lines)

    def _install_cache_key(self, name, model_id):
        return "%s||%s" % (name, model_id)

    def _iso_to_epoch(self, iso_text):
        if not iso_text:
            return 0.0
        try:
            fixed = iso_text.replace("Z", "+00:00")
            return datetime.fromisoformat(fixed).timestamp()
        except Exception:
            return 0.0

    def _epoch_to_display(self, epoch_value):
        try:
            if not epoch_value:
                return ""
            return datetime.fromtimestamp(float(epoch_value)).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return ""

    def _apply_first_seen_to_record(self, record):
        key = self._install_cache_key(record.name, record.model_id)
        first_seen = self.install_time_cache.get(key)
        if not isinstance(first_seen, dict):
            now_iso = datetime.now().isoformat(timespec="seconds")
            first_seen = {"first_seen_at": now_iso}
            self.install_time_cache[key] = first_seen
        iso_text = str(first_seen.get("first_seen_at", "")).strip()
        record.first_seen_text = self._epoch_to_display(self._iso_to_epoch(iso_text)) or iso_text
        record.first_seen_sort_value = self._iso_to_epoch(iso_text)

    def _update_first_seen_cache(self, records):
        changed = False
        seen_keys = set()
        for record in records:
            key = self._install_cache_key(record.name, record.model_id)
            seen_keys.add(key)
            if key not in self.install_time_cache:
                self.install_time_cache[key] = {"first_seen_at": datetime.now().isoformat(timespec="seconds")}
                changed = True
            self._apply_first_seen_to_record(record)
        if changed:
            self._save_install_times()

    def parse_models(self, text):
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        if len(lines) <= 1:
            return []

        records = []
        for line in lines[1:]:
            parts = re.split(r"\s{2,}", line.strip())
            if len(parts) < 4:
                continue

            name = parts[0].strip()
            model_id = parts[1].strip()
            size_text = parts[2].strip()
            modified_text = " ".join(part.strip() for part in parts[3:])

            record = ModelRecord(
                name=name,
                model_id=model_id,
                size_text=size_text,
                size_bytes=self._size_to_bytes(size_text),
                first_seen_text="",
                first_seen_sort_value=0.0,
            )
            self._apply_benchmark_to_record(record)
            records.append(record)

        self._update_first_seen_cache(records)
        return records

    def parse_ps(self, text):
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        if len(lines) <= 1:
            return {}

        header = re.split(r"\s{2,}", lines[0].strip())
        header_map = {name.upper(): index for index, name in enumerate(header)}
        running = {}

        for line in lines[1:]:
            parts = re.split(r"\s{2,}", line.strip())
            if len(parts) < 4:
                continue

            name = parts[header_map.get("NAME", 0)].strip() if len(parts) > header_map.get("NAME", 0) else ""
            processor_text = parts[header_map.get("PROCESSOR", 3)].strip() if len(parts) > header_map.get("PROCESSOR", 3) else ""
            context_text = parts[header_map.get("CONTEXT", 4)].strip() if "CONTEXT" in header_map and len(parts) > header_map["CONTEXT"] else ""
            until_text = parts[header_map.get("UNTIL", len(parts) - 1)].strip() if len(parts) > header_map.get("UNTIL", len(parts) - 1) else ""

            if name:
                running[name] = {
                    "processor_text": processor_text,
                    "processor_sort_value": self._processor_to_value(processor_text),
                    "context_text": context_text,
                    "context_value": self._context_to_int(context_text),
                    "until_text": until_text,
                }

        return running

    def _apply_ps_to_records(self, running):
        for record in self.records_by_name.values():
            info = running.get(record.name)
            if info:
                record.loaded = True
                record.processor_text = info.get("processor_text", "")
                record.processor_sort_value = info.get("processor_sort_value", -1.0)
                record.context_text = info.get("context_text", "")
                record.context_value = info.get("context_value", -1)
                record.until_text = info.get("until_text", "")
            else:
                record.loaded = False
                record.processor_text = ""
                record.processor_sort_value = -1.0
                record.context_text = ""
                record.context_value = -1
                record.until_text = ""

    def _apply_benchmark_to_record(self, record):
        info = self.benchmark_cache.get(record.name)
        if not isinstance(info, dict):
            return
        record.benchmark_total_s = self._safe_float(info.get("total_duration_s"))
        record.benchmark_load_s = self._safe_float(info.get("load_duration_s"))
        record.benchmark_prompt_rate = self._safe_float(info.get("prompt_eval_rate"))
        record.benchmark_eval_rate = self._safe_float(info.get("eval_rate"))
        record.benchmark_prompt_count = self._safe_int(info.get("prompt_eval_count"))
        record.benchmark_eval_count = self._safe_int(info.get("eval_count"))
        record.benchmarked_at = str(info.get("benchmarked_at", ""))
        record.benchmark_incomplete = bool(info.get("incomplete", False))
        cached_model_id = str(info.get("benchmark_model_id", "")).strip()
        record.benchmark_stale = bool(info.get("stale", False)) or bool(cached_model_id and cached_model_id != record.model_id)

    def _safe_float(self, value):
        try:
            if value is None:
                return None
            return float(value)
        except Exception:
            return None

    def _safe_int(self, value):
        try:
            if value is None:
                return None
            return int(value)
        except Exception:
            return None

    def _size_to_bytes(self, size_text):
        text = size_text.strip().upper().replace("IB", "B")
        match = re.match(r"([0-9]*\.?[0-9]+)\s*([KMGTPE]?B)", text)
        if not match:
            return -1

        value = float(match.group(1))
        unit = match.group(2)
        factors = {
            "B": 1,
            "KB": 1024,
            "MB": 1024 ** 2,
            "GB": 1024 ** 3,
            "TB": 1024 ** 4,
            "PB": 1024 ** 5,
            "EB": 1024 ** 6,
        }
        return int(value * factors.get(unit, 1))

    def _relative_age_to_seconds(self, text):
        raw = text.strip().lower()
        if raw in ("now", "just now"):
            return 0

        raw = raw.replace(",", " ")
        raw = re.sub(r"\bago\b", " ", raw)
        raw = re.sub(r"\b(updated|modified)\b", " ", raw)
        raw = re.sub(r"\b(about|around|approximately|approx\.?|over|under|less|than|more|almost|nearly)\b", " ", raw)
        raw = re.sub(r"\s+", " ", raw).strip()

        if raw in ("now", "just now"):
            return 0

        amount_map = {
            "a": 1,
            "an": 1,
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
            "couple": 2,
            "few": 3,
            "several": 4,
        }
        unit_seconds = {
            "sec": 1,
            "second": 1,
            "min": 60,
            "minute": 60,
            "hour": 3600,
            "day": 86400,
            "week": 7 * 86400,
            "month": 30 * 86400,
            "year": 365 * 86400,
        }

        match = re.search(r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|couple|few|several)\s+([a-z]+)", raw)
        if not match:
            return 10 ** 18

        amount_word = match.group(1)
        unit_word = match.group(2).rstrip("s")
        if amount_word.isdigit():
            amount = int(amount_word)
        else:
            amount = amount_map.get(amount_word)
        if amount is None:
            return 10 ** 18
        return amount * unit_seconds.get(unit_word, 10 ** 18)

    def _processor_to_value(self, text):
        raw = text.strip().upper()
        if not raw:
            return -1.0
        if raw == "100% GPU":
            return 100.0
        if raw == "100% CPU":
            return 0.0
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)%\s*/\s*([0-9]+(?:\.[0-9]+)?)%\s*CPU\s*/\s*GPU", raw)
        if match:
            return float(match.group(2))
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)%\s*GPU", raw)
        if match:
            return float(match.group(1))
        return -1.0

    def _context_to_int(self, text):
        raw = text.strip().replace(",", "")
        if raw.isdigit():
            return int(raw)
        return -1

    def _duration_text_to_seconds(self, text):
        raw = text.strip().lower().replace("μs", "us").replace("µs", "us")
        pairs = re.findall(r"([0-9]*\.?[0-9]+)\s*(ns|us|ms|s|m|h)", raw)
        if not pairs:
            raise ValueError("Unrecognized duration: %s" % text)

        total = 0.0
        scale = {
            "ns": 1e-9,
            "us": 1e-6,
            "ms": 1e-3,
            "s": 1.0,
            "m": 60.0,
            "h": 3600.0,
        }
        consumed = "".join("%s%s" % pair for pair in pairs)
        cleaned = raw.replace(" ", "")
        if consumed != cleaned:
            if not re.fullmatch(r"(?:[0-9]*\.?[0-9]+(?:ns|us|ms|s|m|h))+", cleaned):
                raise ValueError("Unrecognized duration: %s" % text)

        for value_text, unit in pairs:
            total += float(value_text) * scale[unit]
        return total

    def _append_benchmark_markers(self, text, incomplete=False, stale=False):
        if not text:
            return text
        if incomplete:
            text += " *"
        if stale:
            text += " (stale)"
        return text

    def _format_seconds(self, value, incomplete=False, stale=False):
        if value is None:
            return ""
        value = float(value)
        if value < 1e-6:
            text = "%.1f ns" % (value * 1e9)
        elif value < 1e-3:
            text = "%.1f us" % (value * 1e6)
        elif value < 1:
            text = "%.1f ms" % (value * 1e3)
        elif value < 60:
            text = "%.2f s" % value
        else:
            minutes = value / 60.0
            if minutes < 60:
                text = "%.2f min" % minutes
            else:
                hours = minutes / 60.0
                text = "%.2f h" % hours
        return self._append_benchmark_markers(text, incomplete, stale)

    def _format_rate(self, value, incomplete=False, stale=False):
        if value is None:
            return ""
        text = "%.2f" % float(value)
        return self._append_benchmark_markers(text, incomplete, stale)

    def _format_bench_when(self, iso_text, incomplete=False, stale=False):
        if not iso_text:
            return ""
        try:
            dt = datetime.fromisoformat(iso_text)
            text = dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            text = iso_text
        return self._append_benchmark_markers(text, incomplete, stale)

    def set_busy(self, busy, status_text=None):
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for widget in (
            self.pull_button,
            self.refresh_button,
            self.refresh_ps_button,
            self.update_selected_button,
            self.update_all_button,
            self.remove_button,
            self.benchmark_selected_button,
            self.benchmark_all_button,
            self.clear_benchmarks_button,
            self.scatter_plot_button,
            self.auto_ps_check,
            self.ps_interval_spin,
            self.max_predict_spin,
        ):
            widget.configure(state=state)

        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()

        if status_text is not None:
            self.status_var.set(status_text)

    def append_log(self, message):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def clear_log(self):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def copy_log(self):
        content = self.log_text.get("1.0", tk.END)
        if not content.strip():
            self.status_var.set("Log is empty.")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.status_var.set("Log copied to clipboard.")

    def sort_tree(self, column):
        if self.sort_column == column:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_column = column
            self.sort_reverse = False
        self._repopulate_tree()

    def _sort_key(self, record):
        if self.sort_column == "name":
            return record.name.lower()
        if self.sort_column == "id":
            return record.model_id.lower()
        if self.sort_column == "size":
            return record.size_bytes
        if self.sort_column == "modified":
            return record.first_seen_sort_value
        if self.sort_column == "loaded":
            return 1 if record.loaded else 0
        if self.sort_column == "processor":
            return record.processor_sort_value
        if self.sort_column == "context":
            return record.context_value
        if self.sort_column == "until":
            return record.until_text.lower()
        if self.sort_column == "bench_total":
            return -1 if record.benchmark_total_s is None else record.benchmark_total_s
        if self.sort_column == "bench_load":
            return -1 if record.benchmark_load_s is None else record.benchmark_load_s
        if self.sort_column == "prompt_rate":
            return -1 if record.benchmark_prompt_rate is None else record.benchmark_prompt_rate
        if self.sort_column == "eval_rate":
            return -1 if record.benchmark_eval_rate is None else record.benchmark_eval_rate
        if self.sort_column == "bench_when":
            return record.benchmarked_at
        return record.name.lower()

    def _repopulate_tree(self):
        selected_names = set(self.get_selected_model_names())
        for item in self.tree.get_children():
            self.tree.delete(item)

        records = list(self.records_by_name.values())
        records.sort(key=self._sort_key, reverse=self.sort_reverse)

        for record in records:
            item_id = self.tree.insert(
                "",
                tk.END,
                values=(
                    record.name,
                    record.model_id,
                    record.size_text,
                    record.first_seen_text,
                    "Yes" if record.loaded else "",
                    record.processor_text,
                    record.context_text,
                    record.until_text,
                    self._format_seconds(record.benchmark_total_s, record.benchmark_incomplete, record.benchmark_stale),
                    self._format_seconds(record.benchmark_load_s, record.benchmark_incomplete, record.benchmark_stale),
                    self._format_rate(record.benchmark_prompt_rate, record.benchmark_incomplete, record.benchmark_stale),
                    self._format_rate(record.benchmark_eval_rate, record.benchmark_incomplete, record.benchmark_stale),
                    self._format_bench_when(record.benchmarked_at, record.benchmark_incomplete, record.benchmark_stale),
                ),
            )
            if record.name in selected_names:
                self.tree.selection_add(item_id)

        try:
            if self.plot_dialog is not None and self.plot_dialog.window.winfo_exists():
                self.plot_dialog.redraw()
        except Exception:
            self.plot_dialog = None

    def _refresh_worker(self):
        self.worker_queue.put(("status", "Refreshing model list..."))
        try:
            list_output = self._get_list_output()
            records = self.parse_models(list_output)
            self.worker_queue.put(("models", records))

            try:
                ps_output = self._get_ps_output()
                running = self.parse_ps(ps_output)
                self.worker_queue.put(("ps_data", running))
            except Exception as ps_exc:
                self.worker_queue.put(("log", "Loaded-model status refresh failed: %s" % ps_exc))

            self.worker_queue.put(("status", "Loaded %d model(s)." % len(records)))
        except Exception as exc:
            self.worker_queue.put(("error", "Refresh failed: %s" % exc))
        finally:
            self.worker_queue.put(("done", None))

    def _ps_refresh_worker(self):
        self.worker_queue.put(("status", "Refreshing loaded model status..."))
        try:
            ps_output = self._get_ps_output()
            running = self.parse_ps(ps_output)
            self.worker_queue.put(("ps_data", running))
            self.worker_queue.put(("status", "Loaded-model status updated: %d running model(s)." % len(running)))
        except Exception as exc:
            self.worker_queue.put(("error", "Loaded-model status refresh failed: %s" % exc))
        finally:
            self.worker_queue.put(("done", None))

    def refresh_models(self):
        if self.busy:
            return
        self.set_busy(True, "Refreshing model list...")
        self.worker_thread = threading.Thread(target=self._refresh_worker, daemon=True)
        self.worker_thread.start()

    def refresh_ps_only(self):
        if self.busy:
            return
        self.set_busy(True, "Refreshing loaded model status...")
        self.worker_thread = threading.Thread(target=self._ps_refresh_worker, daemon=True)
        self.worker_thread.start()

    def _schedule_ps_refresh(self):
        self.ps_after_id = None
        try:
            seconds = max(2, int(self.ps_interval_var.get().strip()))
        except Exception:
            seconds = 10
            self.ps_interval_var.set("10")

        if self.auto_ps_var.get() and not self.busy:
            self.refresh_ps_only()

        self.ps_after_id = self.root.after(seconds * 1000, self._schedule_ps_refresh)

    def get_selected_model_names(self):
        names = []
        for item_id in self.tree.selection():
            values = self.tree.item(item_id, "values")
            if values:
                names.append(values[0])
        return names

    def _get_tree_order_model_names(self, selected_only=False):
        selected = set(self.get_selected_model_names()) if selected_only else None
        names = []
        for item_id in self.tree.get_children(""):
            values = self.tree.item(item_id, "values")
            if not values:
                continue
            name = values[0]
            if selected is None or name in selected:
                names.append(name)
        return names

    def _clear_benchmark_for_models(self, names):
        changed = False
        for name in names:
            if name in self.benchmark_cache:
                del self.benchmark_cache[name]
                changed = True
            record = self.records_by_name.get(name)
            if record:
                record.benchmark_total_s = None
                record.benchmark_load_s = None
                record.benchmark_prompt_rate = None
                record.benchmark_eval_rate = None
                record.benchmark_prompt_count = None
                record.benchmark_eval_count = None
                record.benchmarked_at = ""
                record.benchmark_incomplete = False
                record.benchmark_stale = False
        if changed:
            self._save_benchmarks()
        self._repopulate_tree()

    def pull_named_model(self):
        if self.busy:
            return
        name = self.model_entry.get().strip()
        if not name:
            messagebox.showinfo("Ollama Model Manager", "Enter a model name first.")
            return
        self._start_worker(self._pull_models_worker, [name], "Pulling/updating named model...")

    def update_selected(self):
        if self.busy:
            return
        names = self._get_tree_order_model_names(selected_only=True)
        if not names:
            messagebox.showinfo("Ollama Model Manager", "Select one or more models to update.")
            return
        self._start_worker(self._pull_models_worker, names, "Updating selected model(s)...")

    def update_all(self):
        if self.busy:
            return
        names = [record.name for record in self.records_by_name.values()]
        if not names:
            messagebox.showinfo("Ollama Model Manager", "No models are currently listed.")
            return
        if not messagebox.askyesno(
            "Ollama Model Manager",
            "Update all %d currently-downloaded model(s)?" % len(names),
        ):
            return
        self._start_worker(self._pull_models_worker, names, "Updating all listed model(s)...")

    def remove_selected(self):
        if self.busy:
            return
        names = self.get_selected_model_names()
        if not names:
            messagebox.showinfo("Ollama Model Manager", "Select one or more models to remove.")
            return
        if not messagebox.askyesno(
            "Confirm Removal",
            "Remove the selected model(s)?\n\n" + "\n".join(names),
        ):
            return
        self._start_worker(self._remove_models_worker, names, "Removing selected model(s)...")

    def _confirm_benchmark_unload_if_needed(self, names):
        try:
            running = self._get_running_model_names()
        except Exception as exc:
            messagebox.showerror("Ollama Model Manager", "Could not check loaded models before benchmarking: %s" % exc)
            return False

        if running:
            message = (
                "Benchmarking will unload all currently loaded Ollama model(s) before each test.\n\n"
                "Currently loaded:\n" + "\n".join(running) + "\n\n"
                "Continue benchmarking and unload them?"
            )
            if not messagebox.askyesno("Unload Loaded Models", message):
                self.status_var.set("Benchmarking cancelled; loaded models left running.")
                return False

        if len(names) > 1:
            if not messagebox.askyesno(
                "Start Benchmark Run",
                "Benchmark %d model(s)?\n\nAll currently loaded models will be unloaded before each test, and each benchmarked model will be unloaded afterward." % len(names),
            ):
                return False

        return True

    def benchmark_selected(self):
        if self.busy:
            return
        names = self._get_tree_order_model_names(selected_only=True)
        if not names:
            messagebox.showinfo("Ollama Model Manager", "Select one or more models to benchmark.")
            return
        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showinfo("Ollama Model Manager", "Enter a benchmark prompt first.")
            return
        if not self._confirm_benchmark_unload_if_needed(names):
            return
        try:
            max_predict = self._get_max_predict_tokens()
        except Exception:
            return
        self._start_benchmark_worker(names, prompt, max_predict, "Benchmarking selected model(s)...")

    def benchmark_all(self):
        if self.busy:
            return
        names = self._get_tree_order_model_names(selected_only=False)
        if not names:
            messagebox.showinfo("Ollama Model Manager", "No models are currently listed.")
            return
        prompt = self.prompt_text.get("1.0", tk.END).strip()
        if not prompt:
            messagebox.showinfo("Ollama Model Manager", "Enter a benchmark prompt first.")
            return
        if not messagebox.askyesno(
            "Ollama Model Manager",
            "Benchmark all %d currently-downloaded model(s)?\n\nThis may take a very long time." % len(names),
        ):
            return
        if not self._confirm_benchmark_unload_if_needed(names):
            return
        try:
            max_predict = self._get_max_predict_tokens()
        except Exception:
            return
        self._start_benchmark_worker(names, prompt, max_predict, "Benchmarking all listed model(s)...")

    def clear_selected_benchmarks(self):
        if self.busy:
            return
        names = self.get_selected_model_names()
        if not names:
            messagebox.showinfo("Ollama Model Manager", "Select one or more models first.")
            return
        if not messagebox.askyesno(
            "Clear Benchmarks",
            "Clear saved benchmark data for the selected model(s)?\n\n" + "\n".join(names),
        ):
            return
        self._clear_benchmark_for_models(names)
        self.status_var.set("Cleared benchmark data for %d model(s)." % len(names))

    def open_scatter_plot(self):
        if self.busy:
            return
        try:
            if self.plot_dialog is not None and self.plot_dialog.window.winfo_exists():
                self.plot_dialog.window.lift()
                self.plot_dialog.window.focus_force()
                self.plot_dialog.redraw()
                return
        except Exception:
            self.plot_dialog = None
        self.plot_dialog = PlotDialog(self.root, self)
        self.plot_dialog.window.protocol("WM_DELETE_WINDOW", self._close_plot_dialog)

    def _close_plot_dialog(self):
        if self.plot_dialog is None:
            return
        try:
            self.plot_dialog.window.destroy()
        except Exception:
            pass
        self.plot_dialog = None

    def _get_max_predict_tokens(self):
        raw = self.max_predict_var.get().strip()
        if not raw:
            return DEFAULT_MAX_PREDICT_TOKENS
        try:
            value = int(raw.replace(",", ""))
        except Exception:
            messagebox.showerror("Ollama Model Manager", "Benchmark max output tokens must be an integer.")
            raise
        if value <= 0:
            messagebox.showerror("Ollama Model Manager", "Benchmark max output tokens must be greater than zero.")
            raise ValueError("invalid token budget")
        return value

    def _start_worker(self, target, names, status_text):
        self.set_busy(True, status_text)
        self.worker_thread = threading.Thread(target=target, args=(names,), daemon=True)
        self.worker_thread.start()

    def _open_benchmark_dialog(self):
        if self.benchmark_dialog is not None:
            try:
                self.benchmark_dialog.close()
            except Exception:
                pass
            self.benchmark_dialog = None
        self.current_benchmark_stop_event = threading.Event()
        self.stop_benchmark_run_event = threading.Event()
        self.benchmark_dialog = BenchmarkDialog(
            self.root,
            self.request_stop_current_benchmark,
            self.request_stop_benchmark_run,
        )

    def _start_benchmark_worker(self, names, prompt, max_predict, status_text):
        self.set_busy(True, status_text)
        self._open_benchmark_dialog()
        self.worker_thread = threading.Thread(target=self._benchmark_models_worker, args=(names, prompt, max_predict), daemon=True)
        self.worker_thread.start()

    def request_stop_current_benchmark(self):
        if self.current_benchmark_stop_event is not None:
            self.current_benchmark_stop_event.set()
            if self.current_benchmark_model_name:
                threading.Thread(target=self._stop_model_safely, args=(self.current_benchmark_model_name,), daemon=True).start()
            self.append_log("Stop requested for current benchmark.")
            if self.benchmark_dialog is not None:
                self.benchmark_dialog.set_status("Stopping current benchmark...")

    def request_stop_benchmark_run(self):
        if self.stop_benchmark_run_event is not None:
            self.stop_benchmark_run_event.set()
        if self.current_benchmark_stop_event is not None:
            self.current_benchmark_stop_event.set()
        if self.current_benchmark_model_name:
            threading.Thread(target=self._stop_model_safely, args=(self.current_benchmark_model_name,), daemon=True).start()
        self.append_log("Stop requested for benchmark run.")
        if self.benchmark_dialog is not None:
            self.benchmark_dialog.set_status("Stopping benchmark run...")

    def _stop_model_safely(self, model_name):
        try:
            rc, stop_text = self._stop_model(model_name)
            if stop_text.strip():
                self.worker_queue.put(("log", "[%s] ollama stop: %s" % (model_name, stop_text.strip())))
            elif rc == 0:
                self.worker_queue.put(("log", "[%s] Model unloaded." % model_name))
        except Exception as exc:
            self.worker_queue.put(("log", "[%s] Stop request failed: %s" % (model_name, exc)))

    def _pull_models_worker(self, names):
        try:
            for index, name in enumerate(names, start=1):
                self.worker_queue.put(("status", "Pulling %s (%d/%d)..." % (name, index, len(names))))
                self.worker_queue.put(("log", "> ollama pull %s" % name))
                rc = self._run_streaming(["ollama", "pull", name], log_prefix=name)
                if rc != 0:
                    raise RuntimeError("ollama pull %s failed with exit code %d" % (name, rc))
            self.worker_queue.put(("refresh_needed", None))
            self.worker_queue.put(("status", "Pull/update finished."))
        except Exception as exc:
            self.worker_queue.put(("error", "Pull/update failed: %s" % exc))
        finally:
            self.worker_queue.put(("done", None))

    def _remove_models_worker(self, names):
        try:
            for index, name in enumerate(names, start=1):
                self.worker_queue.put(("status", "Removing %s (%d/%d)..." % (name, index, len(names))))
                self.worker_queue.put(("log", "> ollama rm %s" % name))
                rc = self._run_streaming(["ollama", "rm", name], log_prefix=name)
                if rc != 0:
                    raise RuntimeError("ollama rm %s failed with exit code %d" % (name, rc))
            self.worker_queue.put(("clear_benchmarks", names))
            self.worker_queue.put(("refresh_needed", None))
            self.worker_queue.put(("status", "Removal finished."))
        except Exception as exc:
            self.worker_queue.put(("error", "Removal failed: %s" % exc))
        finally:
            self.worker_queue.put(("done", None))

    def _benchmark_models_worker(self, names, prompt, max_predict):
        failures = []
        stopped_models = []
        prompt_preview = prompt.strip().replace("\n", " ")
        if len(prompt_preview) > 90:
            prompt_preview = prompt_preview[:87] + "..."
        self.worker_queue.put(("log", "Benchmark prompt: %s" % prompt_preview))
        self.worker_queue.put(("log", "Benchmark max output tokens: %d" % max_predict))
        self.worker_queue.put(("benchmark_status", "Benchmark running..."))

        try:
            total_count = len(names)
            self.worker_queue.put(("benchmark_status", "Preparing benchmark run..."))
            self._unload_running_models(worker_log=lambda m: self.worker_queue.put(("log", m)), reason_text="before benchmark run")

            for index, name in enumerate(names, start=1):
                if self.stop_benchmark_run_event.is_set():
                    self.worker_queue.put(("log", "Benchmark run stopped before starting %s." % name))
                    break

                self.current_benchmark_stop_event = threading.Event()
                self.current_benchmark_model_name = name
                self.worker_queue.put(("benchmark_model", (name, index, total_count)))
                self.worker_queue.put(("status", "Benchmarking %s (%d/%d)..." % (name, index, total_count)))
                self.worker_queue.put(("benchmark_status", "Preparing %s..." % name))
                self._unload_running_models(worker_log=lambda m: self.worker_queue.put(("log", m)), reason_text="before benchmarking %s" % name)
                self.worker_queue.put(("log", "> POST /api/generate model=%s stream=true keep_alive=0 num_predict=%d" % (name, max_predict)))

                try:
                    result = self._run_benchmark_process(name, prompt, max_predict, self.current_benchmark_stop_event)
                except Exception as exc:
                    failures.append(name)
                    self.worker_queue.put(("log", "[%s] Benchmark failed: %s" % (name, exc)))
                    self.worker_queue.put(("benchmark_status", "Skipping %s after error..." % name))
                    try:
                        self._unload_running_models(worker_log=lambda m: self.worker_queue.put(("log", m)), reason_text="after failed benchmark for %s" % name)
                    except Exception as unload_exc:
                        self.worker_queue.put(("log", "[%s] Warning while unloading after failed benchmark: %s" % (name, unload_exc)))
                    continue

                combined = result["output"]
                stopped = result["stopped"]
                exit_code = result["returncode"]

                self.worker_queue.put(("benchmark_status", "Unloading %s..." % name))
                try:
                    self._unload_running_models(worker_log=lambda m: self.worker_queue.put(("log", m)), reason_text="after benchmarking %s" % name)
                except Exception as unload_exc:
                    self.worker_queue.put(("log", "[%s] Warning while unloading after benchmark: %s" % (name, unload_exc)))

                if stopped:
                    stopped_models.append(name)

                if exit_code not in (0, None) and not stopped:
                    failures.append(name)
                    tail = combined[-700:] if combined else "Exit code %s" % exit_code
                    self.worker_queue.put(("log", "[%s] Benchmark failed. %s" % (name, tail)))
                    continue

                metrics = result.get("metrics")
                parse_exc = "Missing final API metrics."

                if metrics is None:
                    if stopped:
                        self.worker_queue.put(("log", "[%s] Benchmark stopped before final API metrics were available." % name))
                    else:
                        failures.append(name)
                        tail = combined[-700:] if combined else "No output captured."
                        self.worker_queue.put(("log", "[%s] Could not parse benchmark metrics: %s" % (name, parse_exc)))
                        self.worker_queue.put(("log", "[%s] Output tail: %s" % (name, tail)))
                    continue

                bench_info = {
                    "benchmarked_at": datetime.now().isoformat(timespec="seconds"),
                    "prompt": prompt,
                    "benchmark_model_id": self.records_by_name.get(name).model_id if self.records_by_name.get(name) else "",
                    "total_duration_s": metrics.get("total_duration_s"),
                    "load_duration_s": metrics.get("load_duration_s"),
                    "prompt_eval_count": metrics.get("prompt_eval_count"),
                    "prompt_eval_duration_s": metrics.get("prompt_eval_duration_s"),
                    "prompt_eval_rate": metrics.get("prompt_eval_rate"),
                    "eval_count": metrics.get("eval_count"),
                    "eval_duration_s": metrics.get("eval_duration_s"),
                    "eval_rate": metrics.get("eval_rate"),
                    "incomplete": bool(stopped),
                    "stale": False,
                }
                self.worker_queue.put(("benchmark_result", (name, bench_info)))
                self.worker_queue.put((
                    "log",
                    "[%s] total=%s, load=%s, prompt=%s tok/s, eval=%s tok/s%s" % (
                        name,
                        self._format_seconds(bench_info["total_duration_s"], bool(stopped)),
                        self._format_seconds(bench_info["load_duration_s"], bool(stopped)),
                        self._format_rate(bench_info["prompt_eval_rate"], bool(stopped)),
                        self._format_rate(bench_info["eval_rate"], bool(stopped)),
                        " (stopped early)" if stopped else "",
                    ),
                ))

                if self.stop_benchmark_run_event.is_set():
                    self.worker_queue.put(("log", "Benchmark run stop requested; remaining models will be skipped."))
                    break

            self.worker_queue.put(("refresh_needed", None))
            if failures:
                self.worker_queue.put(("status", "Benchmarking finished with %d failure(s)." % len(failures)))
                self.worker_queue.put(("log", "Benchmark failures: " + ", ".join(failures)))
            elif stopped_models:
                self.worker_queue.put(("status", "Benchmarking stopped or finished with partial results."))
            else:
                self.worker_queue.put(("status", "Benchmarking finished."))
        except Exception as exc:
            self.worker_queue.put(("error", "Benchmarking failed: %s" % exc))
        finally:
            self.current_benchmark_model_name = None
            self.worker_queue.put(("benchmark_finished", None))
            self.worker_queue.put(("done", None))

    def _run_benchmark_process(self, model_name, prompt, max_predict, stop_event):
        connection, path_prefix = self._open_ollama_api_connection()
        api_path = (path_prefix + "/api/generate") if path_prefix else "/api/generate"
        request_body = {
            "model": model_name,
            "prompt": prompt,
            "stream": True,
            "keep_alive": 0,
            "options": {"num_predict": int(max_predict)},
        }

        response_text_parts = []
        thinking_text_parts = []
        response_display_parts = []
        thinking_display_parts = []
        response_pending = ""
        thinking_pending = ""
        final_event = None
        stopped = False
        status_line = ""
        last_gui_push = 0.0
        last_publish_text = ""
        response = None

        try:
            body_bytes = json.dumps(request_body).encode("utf-8")
            connection.request("POST", api_path, body=body_bytes, headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            try:
                response.fp.raw._sock.settimeout(None)
            except Exception:
                pass
            if response.status != 200:
                error_text = response.read().decode("utf-8", "replace")
                raise RuntimeError("Ollama API error %s %s: %s" % (response.status, response.reason, error_text.strip() or "request failed"))

            while True:
                raw_line = response.readline()
                if not raw_line:
                    break

                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", "replace").strip()
                else:
                    line = str(raw_line).strip()
                if not line:
                    continue

                try:
                    event = json.loads(line)
                except Exception:
                    continue

                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    raise RuntimeError(str(event.get("error")))

                chunk_text = event.get("response", "")
                if chunk_text is not None:
                    chunk_text = str(chunk_text)
                    if chunk_text:
                        response_text_parts.append(chunk_text)
                        completed, response_pending = self._split_complete_tokens(response_pending + chunk_text)
                        if completed:
                            response_display_parts.append(completed)

                thinking_text = event.get("thinking", "")
                if thinking_text is not None:
                    thinking_text = str(thinking_text)
                    if thinking_text:
                        thinking_text_parts.append(thinking_text)
                        completed, thinking_pending = self._split_complete_tokens(thinking_pending + thinking_text)
                        if completed:
                            thinking_display_parts.append(completed)

                done_reason = event.get("done_reason")
                if done_reason is not None and str(done_reason):
                    status_line = "[done_reason: %s]" % str(done_reason)

                if stop_event.is_set() and not stopped:
                    stopped = True

                now = time.monotonic()
                if (now - last_gui_push) >= BENCHMARK_UPDATE_INTERVAL_S:
                    view_text = self._compose_benchmark_view(
                        "".join(thinking_display_parts),
                        thinking_pending,
                        "".join(response_display_parts),
                        response_pending,
                        status_line,
                    )
                    if len(view_text) > BENCHMARK_VIEW_LIMIT:
                        view_text = view_text[-BENCHMARK_VIEW_LIMIT:]
                    if view_text != last_publish_text:
                        self.worker_queue.put(("benchmark_output", view_text))
                        last_publish_text = view_text
                    last_gui_push = now

                if event.get("done"):
                    final_event = event
                    break

                if stopped:
                    break
        finally:
            try:
                if response is not None:
                    response.close()
            except Exception:
                pass
            try:
                connection.close()
            except Exception:
                pass

        final_view_text = self._compose_benchmark_view(
            "".join(thinking_display_parts) + thinking_pending,
            "",
            "".join(response_display_parts) + response_pending,
            "",
            status_line,
        )
        if len(final_view_text) > BENCHMARK_VIEW_LIMIT:
            final_view_text = final_view_text[-BENCHMARK_VIEW_LIMIT:]
        self.worker_queue.put(("benchmark_output", final_view_text))

        return {
            "returncode": 0 if (final_event is not None or stopped) else 1,
            "output": "".join(response_text_parts),
            "stopped": bool(stopped and final_event is None) or (final_event is not None and str(final_event.get("done_reason", "")).lower() in {"stop", "unload"} and stop_event.is_set()),
            "metrics": self._parse_benchmark_metrics(final_event) if final_event is not None else None,
        }

    def _split_complete_tokens(self, text):
        if not text:
            return "", ""
        matches = list(re.finditer(r"\s", text))
        if not matches:
            return "", text
        last = matches[-1].end()
        return text[:last], text[last:]

    def _compose_benchmark_view(self, thinking_text, thinking_pending, response_text, response_pending, status_line):
        sections = []
        thinking_full = (thinking_text or "") + (thinking_pending or "")
        response_full = (response_text or "") + (response_pending or "")
        if thinking_full:
            sections.append("[thinking]\n" + thinking_full.rstrip())
        if response_full:
            sections.append("[response]\n" + response_full.rstrip())
        view_text = "\n\n".join(section for section in sections if section)
        if status_line:
            view_text = (view_text + "\n\n" + status_line) if view_text else status_line
        return view_text

    def _parse_benchmark_metrics(self, event):
        if not isinstance(event, dict):
            raise ValueError("Missing final API metrics event.")

        metrics = {
            "total_duration_s": self._nanoseconds_to_seconds(event.get("total_duration")),
            "load_duration_s": self._nanoseconds_to_seconds(event.get("load_duration")),
            "prompt_eval_count": self._safe_int(event.get("prompt_eval_count")),
            "prompt_eval_duration_s": self._nanoseconds_to_seconds(event.get("prompt_eval_duration")),
            "prompt_eval_rate": None,
            "eval_count": self._safe_int(event.get("eval_count")),
            "eval_duration_s": self._nanoseconds_to_seconds(event.get("eval_duration")),
            "eval_rate": None,
        }

        prompt_count = metrics.get("prompt_eval_count")
        prompt_duration_s = metrics.get("prompt_eval_duration_s")
        if prompt_count is not None and prompt_duration_s and prompt_duration_s > 0:
            metrics["prompt_eval_rate"] = prompt_count / prompt_duration_s

        eval_count = metrics.get("eval_count")
        eval_duration_s = metrics.get("eval_duration_s")
        if eval_count is not None and eval_duration_s and eval_duration_s > 0:
            metrics["eval_rate"] = eval_count / eval_duration_s

        if metrics.get("total_duration_s") is None or metrics.get("eval_rate") is None:
            raise ValueError("Missing one or more expected API usage metrics.")

        return metrics

    def _nanoseconds_to_seconds(self, value):
        try:
            if value is None:
                return None
            return float(value) / 1000000000.0
        except Exception:
            return None

    def _parse_token_count(self, text):
        match = re.search(r"(\d+)", text.replace(",", ""))
        if not match:
            raise ValueError("Unrecognized token count: %s" % text)
        return int(match.group(1))

    def _parse_rate(self, text):
        match = re.search(r"([0-9]*\.?[0-9]+)", text)
        if not match:
            raise ValueError("Unrecognized rate: %s" % text)
        return float(match.group(1))

    def _refresh_all_now(self):
        list_output = self._get_list_output()
        records = self.parse_models(list_output)
        self.records_by_name = {record.name: record for record in records}
        try:
            ps_output = self._get_ps_output()
            running = self.parse_ps(ps_output)
            self._apply_ps_to_records(running)
        except Exception as exc:
            self.append_log("Loaded-model status refresh failed: %s" % exc)
        self._repopulate_tree()

    def _process_worker_queue(self):
        try:
            while True:
                kind, payload = self.worker_queue.get_nowait()
                if kind == "log":
                    self.append_log(payload)
                elif kind == "status":
                    self.status_var.set(payload)
                elif kind == "models":
                    self.records_by_name = {record.name: record for record in payload}
                    self._repopulate_tree()
                elif kind == "ps_data":
                    self._apply_ps_to_records(payload)
                    self._repopulate_tree()
                elif kind == "benchmark_result":
                    name, info = payload
                    self.benchmark_cache[name] = info
                    self._save_benchmarks()
                    record = self.records_by_name.get(name)
                    if record:
                        self._apply_benchmark_to_record(record)
                        self._repopulate_tree()
                elif kind == "clear_benchmarks":
                    self._clear_benchmark_for_models(payload)
                elif kind == "refresh_needed":
                    try:
                        self._refresh_all_now()
                    except Exception as exc:
                        self.append_log("Refresh after operation failed: %s" % exc)
                elif kind == "benchmark_output":
                    if self.benchmark_dialog is not None:
                        self.benchmark_dialog.set_text(payload)
                elif kind == "benchmark_status":
                    if self.benchmark_dialog is not None:
                        self.benchmark_dialog.set_status(payload)
                elif kind == "benchmark_model":
                    name, index, total_count = payload
                    if self.benchmark_dialog is not None:
                        self.benchmark_dialog.set_status("Benchmark running...")
                        self.benchmark_dialog.set_model("Model %d of %d: %s" % (index, total_count, name))
                        self.benchmark_dialog.set_text("")
                elif kind == "benchmark_finished":
                    if self.benchmark_dialog is not None:
                        self.benchmark_dialog.mark_finished("Benchmark run finished.")
                elif kind == "error":
                    self.append_log(payload)
                    self.status_var.set(payload)
                    messagebox.showerror("Ollama Model Manager", payload)
                elif kind == "done":
                    self.set_busy(False)
                    self.current_benchmark_stop_event = None
                    self.stop_benchmark_run_event = None
                    self.current_benchmark_model_name = None
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._process_worker_queue)


def main():
    root = tk.Tk()
    style = ttk.Style(root)
    try:
        style.theme_use("vista")
    except tk.TclError:
        pass
    OllamaModelManager(root)
    root.mainloop()


if __name__ == "__main__":
    main()
