"""
Saturn v0.2.0 — Open-Source Continuous-Dynamical Ising & Annealing Lab.

Built for universities, students, and researchers running combinatorial optimization
and dynamical bifurcation experiments on standard laptops and consumer GPUs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

# Ensure local Saturn packages resolve even when launched via UNC path or external cwd
_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

from core.benchmarks import (
    IsingProblem,
    load_graph_text_file,
    make_erdos_renyi_maxcut,
    make_frustrated_hub_16,
    make_sk_spin_glass,
    make_toroidal_grid_maxcut,
)
from core.metrics import compute_tts99, maxcut_value_batch
from core.problems import (
    RealWorldProblem,
    decode_real_world_solution,
    make_graph_coloring_problem,
    make_max2sat_problem,
    make_tsp_qubo_problem,
)
from core.solvers import (
    RunTrace,
    resolve_torch_device,
    run_solver_by_key,
)
from gui.plots import (
    build_four_panel_figure,
    build_parameter_sweep_figure,
    build_partition_matrix_figure,
)


class BenchmarkWorker(QThread):
    finished_run = pyqtSignal(object, list)
    failed_run = pyqtSignal(str)
    status_update = pyqtSignal(str)

    def __init__(self, prob: IsingProblem, cfg: dict):
        super().__init__()
        self.prob = prob
        self.cfg = cfg

    def run(self):
        try:
            runs: list[RunTrace] = []
            c = self.cfg
            J, h = self.prob.J, self.prob.h
            plan = [
                ("use_sa", "sa", "Simulated Annealing (SA)"),
                ("use_bsb", "bsb", "Ballistic Simulated Bifurcation (bSB)"),
                ("use_dsb", "dsb", "Discrete Simulated Bifurcation (dSB)"),
                ("use_oim", "oim", "Oscillator-Based Ising Machine (OIM)"),
                ("use_cac", "cac", "Chaotic Amplitude Control (CIM-CAC)"),
                ("use_sf", "sf", "Saturn Soft-Flood (no curl)"),
                ("use_sf_curl", "sf_curl", f"Saturn Soft-Flood (curl={c['curl']:.2f})"),
            ]
            for flag, key, label in plan:
                if not c[flag]:
                    continue
                self.status_update.emit(f"Running {label}...")
                shots = c["n_shots"]
                steps = c["n_steps"]
                if key == "sa":
                    shots = min(shots, 32 if self.prob.n >= 200 else 64)
                    steps = min(steps, 150 if self.prob.n >= 400 else 250)
                runs.append(
                    run_solver_by_key(
                        key,
                        J,
                        h,
                        n_shots=shots,
                        n_steps=steps,
                        curl_strength=c["curl"],
                        cac_beta=c["cac_beta"],
                        oim_noise=c["oim_noise"],
                        device=c["device"],
                        seed=c["seed"],
                    )
                )
            self.finished_run.emit(self.prob, runs)
        except Exception as exc:
            self.failed_run.emit(str(exc))


class SweepWorker(QThread):
    finished_sweep = pyqtSignal(dict)
    failed_sweep = pyqtSignal(str)
    status_update = pyqtSignal(str)

    def __init__(self, prob: IsingProblem, solver_key: str, solver_label: str, param_kind: str, n_shots: int, device: str, seed: int):
        super().__init__()
        self.prob = prob
        self.solver_key = solver_key
        self.solver_label = solver_label
        self.param_kind = param_kind
        self.n_shots = n_shots
        self.device = device
        self.seed = seed

    def run(self):
        try:
            if self.param_kind == "steps":
                vals = [50, 100, 150, 250, 400, 600, 850]
                pname = "Iteration Steps"
            elif self.param_kind == "curl":
                vals = [0.0, 0.05, 0.10, 0.18, 0.28, 0.40, 0.55]
                pname = "Non-Reciprocal Curl Strength"
            elif self.param_kind == "cac_beta":
                vals = [0.05, 0.12, 0.20, 0.30, 0.45, 0.65, 0.90]
                pname = "CAC Feedback Rate (beta)"
            else:
                vals = [0.0, 0.03, 0.06, 0.10, 0.16, 0.24, 0.35]
                pname = "OIM Phase Noise"

            runs = []
            for idx, v in enumerate(vals):
                self.status_update.emit(f"Sweep {idx + 1}/{len(vals)}: {pname} = {v}")
                steps = int(v) if self.param_kind == "steps" else 400
                curl = float(v) if self.param_kind == "curl" else 0.18
                beta = float(v) if self.param_kind == "cac_beta" else 0.25
                noise = float(v) if self.param_kind == "oim_noise" else 0.08
                runs.append(
                    run_solver_by_key(
                        self.solver_key,
                        self.prob.J,
                        self.prob.h,
                        n_shots=self.n_shots,
                        n_steps=steps,
                        curl_strength=curl,
                        cac_beta=beta,
                        oim_noise=noise,
                        device=self.device,
                        seed=self.seed,
                    )
                )

            best_overall_e = min(r.best_energy for r in runs)
            e_target = self.prob.exact_energy + 1e-4 if self.prob.exact_energy is not None else best_overall_e * 0.995
            is_cut = self.prob.W is not None
            bests, means, phits, ttss = [], [], [], []
            for r in runs:
                p_hit = float(np.mean(r.final_energies <= e_target))
                tts = compute_tts99(r.wall_time_s / r.n_shots, p_hit) * 1000.0
                if is_cut:
                    cuts = maxcut_value_batch(r.final_spins, self.prob.W)
                    bests.append(float(cuts.max()))
                    means.append(float(cuts.mean()))
                else:
                    bests.append(float(r.best_energy))
                    means.append(float(r.final_energies.mean()))
                phits.append(p_hit)
                ttss.append(tts)

            self.finished_sweep.emit({
                "prob": self.prob,
                "solver_label": self.solver_label,
                "param_name": pname,
                "param_vals": vals,
                "best_vals": bests,
                "mean_vals": means,
                "p_hits": phits,
                "tts_ms": ttss,
            })
        except Exception as exc:
            self.failed_sweep.emit(str(exc))


class SaturnWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Saturn v0.2 — Continuous-Dynamical Ising & Annealing Lab")
        self.resize(1400, 880)
        self.setAcceptDrops(True)

        self.custom_problem: IsingProblem | None = None
        self.active_real_world: RealWorldProblem | None = None
        self.last_problem: IsingProblem | None = None
        self.last_runs: list[RunTrace] = []
        self.last_four_fig = None
        self.last_part_fig = None
        self.last_sweep_fig = None
        self.worker: BenchmarkWorker | None = None
        self.sweep_worker: SweepWorker | None = None

        self._build_ui()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_lay = QHBoxLayout(root)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_lay.addWidget(splitter)

        # ================= LEFT PANEL: CONTROLS =================
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left.setMaximumWidth(375)

        title = QLabel("SATURN v0.2")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #1A3A5C;")
        subtitle = QLabel("Open-Source GPU Ising & Bifurcation Lab")
        subtitle.setStyleSheet("font-size: 11px; color: #555555; margin-bottom: 4px;")
        left_lay.addWidget(title)
        left_lay.addWidget(subtitle)

        dev_now = resolve_torch_device("auto")
        self.lbl_device = QLabel(f"Compute backend: {str(dev_now).upper()}")
        self.lbl_device.setStyleSheet("font-weight: bold; color: #1E7E34; margin-bottom: 4px;")
        left_lay.addWidget(self.lbl_device)

        # Problem box
        gb_prob = QGroupBox("1. Benchmark Problem")
        p_lay = QVBoxLayout(gb_prob)
        self.cmb_problem = QComboBox()
        self.cmb_problem.addItems([
            "Stanford Gset G1 (Real, N=800, Best=11,624)",
            "Stanford Gset G11 (Real, N=800 Torus, Best=564)",
            "Frustrated Hub-16 Max-Cut (Exact=48)",
            "SK-16 Spin Glass (Exact=-42)",
            "SK-200 Dense Spin Glass (19,900 edges)",
            "Torus 16x16 Spin Glass (N=256)",
        ])
        self.cmb_problem.setCurrentIndex(0)
        self.cmb_problem.activated.connect(self._on_preset_changed)
        p_lay.addWidget(self.cmb_problem)

        self.btn_load_gset = QPushButton("Load .txt / .csv Graph File...")
        self.btn_load_gset.setStyleSheet("QPushButton { font-weight: bold; padding: 6px; }")
        self.btn_load_gset.clicked.connect(self._load_txt_dialog)
        p_lay.addWidget(self.btn_load_gset)
        self.lbl_custom = QLabel("Tip: Pick a real Stanford Gset benchmark above, or drag & drop any .txt graph file.")
        self.lbl_custom.setWordWrap(True)
        self.lbl_custom.setStyleSheet("font-size: 11px; color: #555555;")
        p_lay.addWidget(self.lbl_custom)
        left_lay.addWidget(gb_prob)

        # Solvers box
        gb_solv = QGroupBox("2. Solvers to Compare")
        s_lay = QVBoxLayout(gb_solv)
        self.chk_sa = QCheckBox("Simulated Annealing (SA — CPU baseline)")
        self.chk_bsb = QCheckBox("bSB — Ballistic Simulated Bifurcation (Goto)")
        self.chk_dsb = QCheckBox("dSB — Discrete Simulated Bifurcation (Goto)")
        self.chk_oim = QCheckBox("OIM — Oscillator Ising Machine (Wang)")
        self.chk_cac = QCheckBox("CIM-CAC — Chaotic Amplitude Control (Leleu)")
        self.chk_sf = QCheckBox("Saturn Soft-Flood (Analog Op-Amp Twin)")
        self.chk_sf_curl = QCheckBox("Saturn Soft-Flood + Non-Reciprocal Curl")
        for chk in (self.chk_sa, self.chk_bsb, self.chk_dsb, self.chk_oim, self.chk_cac, self.chk_sf, self.chk_sf_curl):
            chk.setChecked(True)
            s_lay.addWidget(chk)
        left_lay.addWidget(gb_solv)

        # Parameters box
        gb_par = QGroupBox("3. Run Parameters")
        form = QFormLayout(gb_par)
        self.spn_shots = QSpinBox()
        self.spn_shots.setRange(8, 2048)
        self.spn_shots.setValue(128)
        self.spn_shots.setSingleStep(32)
        form.addRow("Parallel Shots:", self.spn_shots)

        self.spn_steps = QSpinBox()
        self.spn_steps.setRange(50, 5000)
        self.spn_steps.setValue(500)
        self.spn_steps.setSingleStep(100)
        form.addRow("Steps:", self.spn_steps)

        self.spn_curl = QDoubleSpinBox()
        self.spn_curl.setRange(0.0, 1.0)
        self.spn_curl.setDecimals(2)
        self.spn_curl.setSingleStep(0.05)
        self.spn_curl.setValue(0.18)
        form.addRow("Curl Strength:", self.spn_curl)

        self.spn_cac_beta = QDoubleSpinBox()
        self.spn_cac_beta.setRange(0.02, 2.0)
        self.spn_cac_beta.setDecimals(2)
        self.spn_cac_beta.setSingleStep(0.05)
        self.spn_cac_beta.setValue(0.25)
        form.addRow("CAC Beta:", self.spn_cac_beta)

        self.spn_seed = QSpinBox()
        self.spn_seed.setRange(1, 999999)
        self.spn_seed.setValue(42)
        form.addRow("Random Seed:", self.spn_seed)

        self.cmb_dev = QComboBox()
        self.cmb_dev.addItems(["auto", "cuda", "cpu"])
        form.addRow("Device:", self.cmb_dev)
        left_lay.addWidget(gb_par)

        # Action buttons
        self.btn_run = QPushButton("Run Annealing Benchmark")
        self.btn_run.setStyleSheet(
            "QPushButton { background-color: #1A5FB4; color: white; font-weight: bold; padding: 10px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #1C71D8; }"
            "QPushButton:disabled { background-color: #888888; }"
        )
        self.btn_run.clicked.connect(self._start_run)
        left_lay.addWidget(self.btn_run)

        self.btn_export = QPushButton("Export Paper Figures (300 dpi) & JSON...")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_outputs)
        left_lay.addWidget(self.btn_export)

        self.lbl_status = QLabel("Ready. Click 'Run Annealing Benchmark' to start.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #333333; margin-top: 4px;")
        left_lay.addWidget(self.lbl_status)
        left_lay.addStretch()

        splitter.addWidget(left)

        # ================= RIGHT PANEL: TABS =================
        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)

        # Tab 1: 4-Panel Publication Figures + Panel A Solver Switcher
        self.tab_fig = QWidget()
        self.tab_fig_lay = QVBoxLayout(self.tab_fig)

        panel_a_bar = QHBoxLayout()
        panel_a_bar.addWidget(QLabel("Panel A Bifurcation Solver:"))
        self.cmb_panel_a = QComboBox()
        self.cmb_panel_a.setEnabled(False)
        self.cmb_panel_a.currentIndexChanged.connect(self._redraw_four_panel)
        panel_a_bar.addWidget(self.cmb_panel_a)
        panel_a_bar.addStretch()
        self.tab_fig_lay.addLayout(panel_a_bar)

        self.fig_scroll = QScrollArea()
        self.fig_scroll.setWidgetResizable(True)
        self.fig_host = QWidget()
        self.fig_host_lay = QVBoxLayout(self.fig_host)
        self.fig_scroll.setWidget(self.fig_host)
        self.tab_fig_lay.addWidget(self.fig_scroll)
        self.tabs.addTab(self.tab_fig, "4-Panel Figures")

        # Tab 2: Summary Report
        self.txt_report = QTextEdit()
        self.txt_report.setReadOnly(True)
        self.txt_report.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
        self.txt_report.setPlaceholderText("Benchmark summary table (Cut / Energy / P_hit / Wall ms / TTS_99) will appear here...")
        self.tabs.addTab(self.txt_report, "Metrics & TTS_99")

        # Tab 3: Spin Partition Matrix
        self.tab_part = QWidget()
        self.tab_part_lay = QVBoxLayout(self.tab_part)
        self.tabs.addTab(self.tab_part, "Spin Partition")

        # Tab 4: Parameter Sweep Lab
        self.tab_sweep = QWidget()
        sw_lay = QVBoxLayout(self.tab_sweep)
        sw_bar = QHBoxLayout()
        sw_bar.addWidget(QLabel("Solver:"))
        self.cmb_sw_solver = QComboBox()
        self.cmb_sw_solver.addItems([
            "bSB (Goto 2021)",
            "dSB (Goto 2021)",
            "CIM-CAC (Leleu 2019)",
            "OIM (Wang 2019)",
            "Saturn Soft-Flood + Curl",
        ])
        sw_bar.addWidget(self.cmb_sw_solver)
        sw_bar.addWidget(QLabel("Sweep Knob:"))
        self.cmb_sw_param = QComboBox()
        self.cmb_sw_param.addItems([
            "Iteration Steps (50 -> 850)",
            "Non-Reciprocal Curl (0.0 -> 0.55)",
            "CAC Beta (0.05 -> 0.90)",
            "OIM Noise (0.0 -> 0.35)",
        ])
        sw_bar.addWidget(self.cmb_sw_param)
        self.btn_sweep = QPushButton("Run Parameter Sweep")
        self.btn_sweep.setStyleSheet("QPushButton { background-color: #2E7D32; color: white; font-weight: bold; padding: 6px 12px; border-radius: 4px; }")
        self.btn_sweep.clicked.connect(self._start_sweep)
        sw_bar.addWidget(self.btn_sweep)
        sw_bar.addStretch()
        sw_lay.addLayout(sw_bar)

        self.sw_canvas_host = QWidget()
        self.sw_canvas_lay = QVBoxLayout(self.sw_canvas_host)
        sw_lay.addWidget(self.sw_canvas_host, stretch=1)
        self.txt_sweep = QTextEdit()
        self.txt_sweep.setReadOnly(True)
        self.txt_sweep.setMaximumHeight(170)
        self.txt_sweep.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        self.txt_sweep.setPlaceholderText("Run a parameter sweep to see the tuning table (sweet-spot curve) here...")
        sw_lay.addWidget(self.txt_sweep)
        self.tabs.addTab(self.tab_sweep, "Parameter Sweep Lab")

        # Tab 5: Real-World Problem Builder
        self.tab_builder = QWidget()
        b_lay = QVBoxLayout(self.tab_builder)
        b_top = QHBoxLayout()
        b_top.addWidget(QLabel("Real-World Puzzle:"))
        self.cmb_rw_kind = QComboBox()
        self.cmb_rw_kind.addItems([
            "Graph 3-Coloring — Petersen Graph (10 nodes, 30 spins)",
            "Graph 3-Coloring — Random 14-Node Map (42 spins)",
            "Max-2-SAT Logic Constraints (24 vars, 60 clauses)",
            "Delivery Routing TSP (6 cities, 36 spins)",
        ])
        b_top.addWidget(self.cmb_rw_kind)
        self.btn_rw_solve = QPushButton("Build QUBO & Solve on GPU")
        self.btn_rw_solve.setStyleSheet("QPushButton { background-color: #6A1B9A; color: white; font-weight: bold; padding: 6px 14px; border-radius: 4px; }")
        self.btn_rw_solve.clicked.connect(self._build_and_solve_real_world)
        b_top.addWidget(self.btn_rw_solve)
        b_top.addStretch()
        b_lay.addLayout(b_top)

        self.txt_rw = QTextEdit()
        self.txt_rw.setReadOnly(True)
        self.txt_rw.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
        self.txt_rw.setPlaceholderText(
            "Choose a real-world combinatorial problem above and click 'Build QUBO & Solve on GPU'.\n"
            "Saturn encodes the problem into an Ising Hamiltonian H(s) = -0.5 s^T J s - h^T s,\n"
            "runs every selected solver, and decodes the winning spin vector back into colors, logic bits, or city routes."
        )
        b_lay.addWidget(self.txt_rw)
        self.tabs.addTab(self.tab_builder, "Real-World Problem Builder")

        # Tab 6: PySINDy Bifurcation Inspector
        self.tab_sindy = QWidget()
        sindy_lay = QVBoxLayout(self.tab_sindy)
        sindy_top = QHBoxLayout()
        self.btn_sindy = QPushButton("Extract Effective Spin ODE with PySINDy")
        self.btn_sindy.setEnabled(False)
        self.btn_sindy.clicked.connect(self._run_sindy_inspector)
        sindy_top.addWidget(self.btn_sindy)
        sindy_top.addStretch()
        sindy_lay.addLayout(sindy_top)
        self.txt_sindy = QTextEdit()
        self.txt_sindy.setReadOnly(True)
        self.txt_sindy.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
        self.txt_sindy.setPlaceholderText(
            "Run a benchmark first, then click 'Extract Effective Spin ODE with PySINDy' to inspect "
            "the continuous pitchfork bifurcation dynamics da/dp recovered from the annealing trace."
        )
        sindy_lay.addWidget(self.txt_sindy)
        self.tabs.addTab(self.tab_sindy, "PySINDy Inspector")

        splitter.setSizes([355, 1035])

    def _clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path:
                self._load_txt_path(path)

    def _on_preset_changed(self):
        self.custom_problem = None
        self.active_real_world = None
        self.lbl_custom.setStyleSheet("font-size: 11px; color: #555555;")
        self.lbl_custom.setText("Using selected benchmark preset (or drag & drop any .txt graph file).")

    def _load_txt_dialog(self):
        start_dir = str(Path(_APP_DIR) / "examples") if (Path(_APP_DIR) / "examples").exists() else _APP_DIR
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "Open Graph File (.txt / .csv / Gset)",
            start_dir,
            "Graph Text Files (*.txt *.csv *.gset *.edgelist);;All Files (*.*)",
        )
        if fname:
            self._load_txt_path(fname)

    def _load_txt_path(self, fname: str):
        try:
            prob = load_graph_text_file(fname)
            self.custom_problem = prob
            self.active_real_world = None
            self.lbl_custom.setStyleSheet("font-size: 11px; color: #1A5FB4; font-weight: bold;")
            self.lbl_custom.setText(f"Active TXT file: {prob.description}")
            self.lbl_status.setText(f"Loaded {prob.name}. Click 'Run Annealing Benchmark' to solve it.")
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to parse graph text file:\n{exc}")

    def _selected_problem(self) -> IsingProblem:
        if self.custom_problem is not None:
            return self.custom_problem
        idx = self.cmb_problem.currentIndex()
        ex_dir = Path(_APP_DIR) / "examples"
        if idx == 0 and (ex_dir / "G1.txt").exists():
            return load_graph_text_file(ex_dir / "G1.txt")
        if idx == 1 and (ex_dir / "G11.txt").exists():
            return load_graph_text_file(ex_dir / "G11.txt")
        if idx == 2:
            return make_frustrated_hub_16()
        if idx == 3:
            return make_sk_spin_glass(16, seed=2026)
        if idx == 4:
            return make_sk_spin_glass(200, seed=2026)
        if idx == 5:
            return make_toroidal_grid_maxcut(16, signed=True, seed=7)
        return make_erdos_renyi_maxcut(800, edge_prob=0.06, signed=False, seed=1)

    def _collect_cfg(self) -> dict:
        return {
            "use_sa": self.chk_sa.isChecked(),
            "use_bsb": self.chk_bsb.isChecked(),
            "use_dsb": self.chk_dsb.isChecked(),
            "use_oim": self.chk_oim.isChecked(),
            "use_cac": self.chk_cac.isChecked(),
            "use_sf": self.chk_sf.isChecked(),
            "use_sf_curl": self.chk_sf_curl.isChecked(),
            "n_shots": self.spn_shots.value(),
            "n_steps": self.spn_steps.value(),
            "curl": self.spn_curl.value(),
            "cac_beta": self.spn_cac_beta.value(),
            "oim_noise": 0.08,
            "seed": self.spn_seed.value(),
            "device": self.cmb_dev.currentText(),
        }

    def _start_run(self):
        cfg = self._collect_cfg()
        if not any(cfg[k] for k in ("use_sa", "use_bsb", "use_dsb", "use_oim", "use_cac", "use_sf", "use_sf_curl")):
            QMessageBox.warning(self, "No Solvers Selected", "Please select at least one solver.")
            return

        prob = self._selected_problem()
        self.btn_run.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.btn_sindy.setEnabled(False)
        self.lbl_status.setText(f"Preparing {prob.name}...")

        self.worker = BenchmarkWorker(prob, cfg)
        self.worker.status_update.connect(self.lbl_status.setText)
        self.worker.finished_run.connect(self._on_finished)
        self.worker.failed_run.connect(self._on_failed)
        self.worker.start()

    def _on_failed(self, err: str):
        self.btn_run.setEnabled(True)
        self.btn_rw_solve.setEnabled(True)
        self.lbl_status.setText(f"Error: {err}")
        QMessageBox.critical(self, "Benchmark Error", err)

    def _on_finished(self, prob: IsingProblem, runs: list[RunTrace]):
        self.last_problem = prob
        self.last_runs = runs
        self.btn_run.setEnabled(True)
        self.btn_rw_solve.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.btn_sindy.setEnabled(True)
        self.lbl_status.setText(f"Finished {len(runs)} solvers on {prob.name}.")

        # Populate Panel A solver switcher (default to first continuous solver)
        self.cmb_panel_a.blockSignals(True)
        self.cmb_panel_a.clear()
        default_idx = 0
        for idx, r in enumerate(runs):
            self.cmb_panel_a.addItem(r.solver_name)
            if default_idx == 0 and "Simulated Annealing" not in r.solver_name:
                default_idx = idx
        self.cmb_panel_a.setCurrentIndex(default_idx)
        self.cmb_panel_a.setEnabled(True)
        self.cmb_panel_a.blockSignals(False)

        self._redraw_four_panel()

        # Render partition matrix using overall best solver
        best_run = min(runs, key=lambda r: r.best_energy)
        self._clear_layout(self.tab_part_lay)
        self.last_part_fig = build_partition_matrix_figure(prob, best_run)
        canvas_p = FigureCanvasQTAgg(self.last_part_fig)
        toolbar_p = NavigationToolbar2QT(canvas_p, self.tab_part)
        self.tab_part_lay.addWidget(toolbar_p)
        self.tab_part_lay.addWidget(canvas_p)

        # Render summary text table
        self.txt_report.setPlainText(self._format_report(prob, runs))

        # If this run came from the Real-World Problem Builder, decode every solver's best spin vector!
        if self.active_real_world is not None and self.active_real_world.problem is prob:
            lines = [
                f"REAL-WORLD QUBO SOLUTION DECODER — {prob.name}",
                "=" * 78,
                "",
            ]
            for r in runs:
                decoded = decode_real_world_solution(self.active_real_world, r.best_spins)
                lines.append(f"[{r.solver_name}]  (Best H = {r.best_energy:.2f}, Wall = {r.wall_time_s*1000:.1f} ms)")
                lines.append(f"  {decoded}")
                lines.append("")
            self.txt_rw.setPlainText("\n".join(lines))

    def _redraw_four_panel(self):
        if self.last_problem is None or not self.last_runs:
            return
        focus_idx = max(0, self.cmb_panel_a.currentIndex())
        self._clear_layout(self.fig_host_lay)
        self.last_four_fig = build_four_panel_figure(self.last_problem, self.last_runs, focus_idx=focus_idx)
        canvas = FigureCanvasQTAgg(self.last_four_fig)
        toolbar = NavigationToolbar2QT(canvas, self.fig_host)
        self.fig_host_lay.addWidget(toolbar)
        self.fig_host_lay.addWidget(canvas)

    def _start_sweep(self):
        prob = self._selected_problem()
        s_map = [
            ("bsb", "bSB (Goto 2021)"),
            ("dsb", "dSB (Goto 2021)"),
            ("cac", "CIM-CAC (Leleu 2019)"),
            ("oim", "OIM (Wang 2019)"),
            ("sf_curl", "Saturn Soft-Flood + Curl"),
        ]
        p_map = ["steps", "curl", "cac_beta", "oim_noise"]
        s_key, s_label = s_map[self.cmb_sw_solver.currentIndex()]
        p_kind = p_map[self.cmb_sw_param.currentIndex()]

        self.btn_sweep.setEnabled(False)
        self.lbl_status.setText(f"Starting parameter sweep on {prob.name}...")
        self.sweep_worker = SweepWorker(
            prob,
            s_key,
            s_label,
            p_kind,
            n_shots=min(self.spn_shots.value(), 128),
            device=self.cmb_dev.currentText(),
            seed=self.spn_seed.value(),
        )
        self.sweep_worker.status_update.connect(self.lbl_status.setText)
        self.sweep_worker.finished_sweep.connect(self._on_sweep_finished)
        self.sweep_worker.failed_sweep.connect(self._on_sweep_failed)
        self.sweep_worker.start()

    def _on_sweep_failed(self, err: str):
        self.btn_sweep.setEnabled(True)
        self.lbl_status.setText(f"Sweep Error: {err}")
        QMessageBox.critical(self, "Sweep Error", err)

    def _on_sweep_finished(self, res: dict):
        self.btn_sweep.setEnabled(True)
        self.lbl_status.setText(f"Finished parameter sweep: {res['param_name']}.")
        self._clear_layout(self.sw_canvas_lay)
        self.last_sweep_fig = build_parameter_sweep_figure(
            res["prob"],
            res["solver_label"],
            res["param_name"],
            res["param_vals"],
            res["best_vals"],
            res["mean_vals"],
            res["p_hits"],
            res["tts_ms"],
        )
        canvas = FigureCanvasQTAgg(self.last_sweep_fig)
        toolbar = NavigationToolbar2QT(canvas, self.sw_canvas_host)
        self.sw_canvas_lay.addWidget(toolbar)
        self.sw_canvas_lay.addWidget(canvas)

        lines = [f"Parameter Sweep — {res['solver_label']} on {res['prob'].name}", ""]
        lines.append(f"{res['param_name']:<28} | {'Best':>9} | {'Mean':>9} | {'P_hit':>7} | {'TTS99(ms)':>10}")
        lines.append("-" * 74)
        for v, b, m, p, t in zip(res["param_vals"], res["best_vals"], res["mean_vals"], res["p_hits"], res["tts_ms"]):
            t_str = f"{t:10.2f}" if np.isfinite(t) else "       inf"
            lines.append(f"{str(v):<28} | {b:9.2f} | {m:9.2f} | {p*100:6.1f}% | {t_str}")
        self.txt_sweep.setPlainText("\n".join(lines))

    def _build_and_solve_real_world(self):
        idx = self.cmb_rw_kind.currentIndex()
        seed = self.spn_seed.value()
        if idx == 0:
            rwp = make_graph_coloring_problem(10, 3, preset="petersen", seed=seed)
        elif idx == 1:
            rwp = make_graph_coloring_problem(14, 3, preset="random", seed=seed)
        elif idx == 2:
            rwp = make_max2sat_problem(24, 60, seed=seed)
        else:
            rwp = make_tsp_qubo_problem(6, seed=seed)

        self.active_real_world = rwp
        self.custom_problem = rwp.problem
        self.lbl_custom.setStyleSheet("font-size: 11px; color: #6A1B9A; font-weight: bold;")
        self.lbl_custom.setText(f"Active QUBO Puzzle: {rwp.problem.name}")
        self.txt_rw.setPlainText(f"Encoded {rwp.problem.name} into Ising spins (N={rwp.problem.n}). Solving on GPU...")
        self.btn_rw_solve.setEnabled(False)
        self._start_run()

    def _format_report(self, prob: IsingProblem, runs: list[RunTrace]) -> str:
        lines = [
            "SATURN v0.2 — Ising Dynamics Benchmark Report",
            f"Problem : {prob.name}",
            f"Details : {prob.description}",
            "",
        ]
        best_overall_e = min(r.best_energy for r in runs)
        if prob.exact_energy is not None:
            e_target = prob.exact_energy + 1e-4
            target_desc = f"Exact Optimum (E* = {prob.exact_energy:.1f})"
        else:
            e_target = best_overall_e * 0.995
            target_desc = f"99.5% of Best Found (E_target = {e_target:.1f})"
        if prob.reference_cut is not None:
            lines.append(f"Published World-Best Cut: {prob.reference_cut:.0f}")
        lines.append(f"TTS_99 Target: {target_desc}")
        lines.append("")

        is_cut = prob.W is not None
        if is_cut:
            hdr = f"{'Solver':<30} | {'Dev':<4} | {'Shots':>5} | {'Best Cut':>8} | {'Mean Cut':>8} | {'%Best':>6} | {'P_hit':>6} | {'Wall(ms)':>8} | {'TTS99(ms)':>10}"
        else:
            hdr = f"{'Solver':<30} | {'Dev':<4} | {'Shots':>5} | {'Best E':>9} | {'Mean E':>9} | {'P_hit':>6} | {'Wall(ms)':>8} | {'TTS99(ms)':>10}"
        lines.append(hdr)
        lines.append("-" * len(hdr))
        ref_denom = prob.exact_cut or prob.reference_cut
        for r in runs:
            p_hit = float(np.mean(r.final_energies <= e_target))
            tts_ms = compute_tts99(r.wall_time_s / r.n_shots, p_hit) * 1000.0
            tts_str = f"{tts_ms:10.2f}" if np.isfinite(tts_ms) else "       inf"
            if is_cut:
                cuts = maxcut_value_batch(r.final_spins, prob.W)
                pct_str = f"{cuts.max()/ref_denom*100:5.2f}%" if ref_denom else "   n/a"
                lines.append(
                    f"{r.solver_name:<30} | {r.device:<4} | {r.n_shots:5d} | {cuts.max():8.1f} | {cuts.mean():8.1f} | "
                    f"{pct_str:>6} | {p_hit*100:5.1f}% | {r.wall_time_s*1000:8.1f} | {tts_str}"
                )
            else:
                lines.append(
                    f"{r.solver_name:<30} | {r.device:<4} | {r.n_shots:5d} | {r.best_energy:9.1f} | {r.final_energies.mean():9.1f} | "
                    f"{p_hit*100:5.1f}% | {r.wall_time_s*1000:8.1f} | {tts_str}"
                )
        return "\n".join(lines)

    def _run_sindy_inspector(self):
        if not self.last_runs:
            return
        try:
            import pysindy as ps
        except ImportError:
            self.txt_sindy.setPlainText("PySINDy is not installed in this Python environment.")
            return

        focus_idx = max(0, self.cmb_panel_a.currentIndex())
        cont_run = self.last_runs[focus_idx] if focus_idx < len(self.last_runs) else self.last_runs[0]
        if "Simulated Annealing" in cont_run.solver_name:
            for r in self.last_runs:
                if "Simulated Annealing" not in r.solver_name:
                    cont_run = r
                    break

        X = cont_run.trace_x
        steps = cont_run.trace_steps.astype(np.float64)
        p_ramp = steps / max(steps[-1], 1.0)
        U, S, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
        mode1 = U[:, 0] * S[0] / max(np.sqrt(X.shape[1]), 1.0)
        mode1 = mode1 / max(np.max(np.abs(mode1)), 1e-6)
        dt_rec = float(np.median(np.diff(p_ramp)))

        model = ps.SINDy(
            feature_library=ps.PolynomialLibrary(degree=3),
            optimizer=ps.STLSQ(threshold=0.05, normalize_columns=True),
        )
        A_state = mode1[:, None]
        P_ctrl = p_ramp[:, None]
        model.fit(A_state, t=dt_rec, u=P_ctrl, feature_names=["a", "p"])
        r2 = float(model.score(A_state, t=dt_rec, u=P_ctrl))
        eq = model.equations(precision=4)[0]

        var_explained = (S[0] ** 2) / max(float(np.sum(S ** 2)), 1e-12) * 100.0
        out = [
            "PySINDy Dominant-Mode Bifurcation Extraction",
            f"Solver inspected  : {cont_run.solver_name}",
            f"Problem           : {self.last_problem.name}",
            f"Top SVD mode share: {var_explained:.1f}% of collective spin trajectory variance",
            "Control parameter : p in [0, 1] (annealing pump / gain schedule)",
            "",
            f"Recovered 1D collective bifurcation ODE (R² = {r2:.4f}):",
            f"  da/dp = {eq}",
            "",
            "Interpretation:",
            "  In continuous Ising machines, the lowest-energy collective eigenmode a(p)",
            "  undergoes a pitchfork bifurcation da/dp ≈ (p - p_c) a - c a³ as the pump",
            "  parameter p crosses threshold and saturates against |x_i| <= 1.",
        ]
        self.txt_sindy.setPlainText("\n".join(out))

    def _export_outputs(self):
        if self.last_problem is None or not self.last_runs:
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose Export Folder", str(Path(_APP_DIR)))
        if not folder:
            return
        out = Path(folder)
        if self.last_four_fig is not None:
            self.last_four_fig.savefig(out / "saturn_benchmark_4panel.png", dpi=300, bbox_inches="tight")
            self.last_four_fig.savefig(out / "saturn_benchmark_4panel.pdf", bbox_inches="tight")
        if self.last_part_fig is not None:
            self.last_part_fig.savefig(out / "saturn_partition_matrix.png", dpi=300, bbox_inches="tight")
        if self.last_sweep_fig is not None:
            self.last_sweep_fig.savefig(out / "saturn_parameter_sweep.png", dpi=300, bbox_inches="tight")
        (out / "saturn_report.txt").write_text(self.txt_report.toPlainText(), encoding="utf-8")

        best_overall_e = min(r.best_energy for r in self.last_runs)
        e_target = (
            self.last_problem.exact_energy + 1e-4
            if self.last_problem.exact_energy is not None
            else best_overall_e * 0.995
        )
        is_cut = self.last_problem.W is not None
        solvers_json = []
        for r in self.last_runs:
            p_hit = float(np.mean(r.final_energies <= e_target))
            tts_ms = compute_tts99(r.wall_time_s / r.n_shots, p_hit) * 1000.0
            entry = {
                "name": r.solver_name,
                "device": r.device,
                "n_shots": r.n_shots,
                "n_steps": r.n_steps,
                "wall_time_s": round(r.wall_time_s, 5),
                "best_energy": float(r.best_energy),
                "mean_energy": float(r.final_energies.mean()),
                "p_hit": round(p_hit, 4),
                "tts99_ms": round(tts_ms, 3) if np.isfinite(tts_ms) else None,
                "best_spins": [int(s) for s in r.best_spins.tolist()],
            }
            if is_cut:
                cuts = maxcut_value_batch(r.final_spins, self.last_problem.W)
                entry["best_cut"] = float(cuts.max())
                entry["mean_cut"] = float(cuts.mean())
            solvers_json.append(entry)

        summary = {
            "problem": self.last_problem.name,
            "description": self.last_problem.description,
            "n_nodes": self.last_problem.n,
            "exact_energy": self.last_problem.exact_energy,
            "exact_cut": self.last_problem.exact_cut,
            "reference_cut": self.last_problem.reference_cut,
            "tts99_target_energy": float(e_target),
            "solvers": solvers_json,
        }
        (out / "saturn_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.lbl_status.setText(f"Exported 300-dpi PNG/PDF figures, report, and JSON to {out}")


def main():
    app = QApplication(sys.argv)
    win = SaturnWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
