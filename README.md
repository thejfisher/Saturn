# Saturn — Open-Source Browser WebGPU & Desktop Ising Annealer

**Live Zero-Install Web App (WebGPU + CPU):** https://thejfisher.github.io/Saturn/
**Companion Classical Wave-to-Ising Compiler (Daphnis):** https://thejfisher.github.io/Saturn/daphnis.html

**Saturn** is a free, transparent, glass-box lab for **classical and quantum-inspired continuous-dynamical Ising & QUBO optimization** — built for universities, students, and researchers who want to run real `Max-Cut`, spin-glass, and QUBO experiments on ordinary laptops and consumer GPUs without cryogenic quantum hardware or cloud fees.

---

## Try It Immediately in Your Browser (`index.html`, ~107 KB, Zero Dependencies)

Open **https://thejfisher.github.io/Saturn/** (or download [`index.html`](index.html) directly — no CDN scripts, no tracking, no server backend; your graphs never leave your computer):

* **Built-In 4-Test Glass-Box Auto-Check:** Automatically verifies exact $K_6$ ground truth, exact $N = 14$ signed spin-glass optimum, exact `QUBO ↔ (N+1) Pinned-Spin` invariance (`< 1e-12`), and `CPU ↔ WebGPU` numerical parity on startup.
* **Smart CPU vs. WebGPU Speed Router:** Automatically micro-benchmarks your browser's WebGPU compute shader against Float32 CSR CPU and picks the fastest backend for your graph size.
* **4-Step Guided Tour + Real Empirical Samples:**
  * **SAMPLE 1 — Zachary's Karate Club (1977):** `34` members, `78` weighted social ties, exact ILP weighted Max-Cut = **`179`**.
  * **SAMPLE 2 — IEEE 30-Bus Power Grid (1961/1993):** `30` substations, `41` transmission lines, exact ILP Max-Cut = **`35`**.
  * **Official Stanford `Gset` Benchmarks** included in [`examples/`](examples/) (`G1.txt`, `N = 800`, best known = **`11,624`**; `G11.txt`, `N = 800`, best known = **`564`**).
* **Five Side-by-Side Algorithms:**
  1. **`bSB`** — Ballistic Simulated Bifurcation (Goto et al., *Science Advances* 2021)
  2. **`dSB`** — Discrete Simulated Bifurcation (Goto et al., *Science Advances* 2021)
  3. **`CIM-CAC`** — Chaotic Amplitude Control (Leleu et al., *Phys. Rev. Lett.* 2019)
  4. **`Saturn Soft-Flood (+ Non-Reciprocal Curl)`** — Continuous positive-eigenvalue gain ramp + end-latch relaxation
  5. **`SA`** — Classical Metropolis Simulated Annealing control baseline
* **Lab Controls:** `Random` vs. `Fixed Seed (42)` reproducibility toggle, `1–20` sequential trial batching, copyable standalone pure-NumPy code, and opt-in anonymized benchmark export (`.csv` / `.json`).

---

## Companion Python Tools

### 1. Zero-Dependency Pure-NumPy CLI (`saturn_minimal.py`)
```bash
pip install numpy
python saturn_minimal.py examples/G1.txt
```
Verified on real Stanford `G1.txt` (`N = 800`, `19,176` edges, published best = `11,624`):
* `bSB`: **`11,623 / 11,624` (`99.99%`)** in `~180 ms` on CPU
* `Saturn Soft-Flood`: **`11,601 / 11,624` (`99.80%`)** in `~260 ms` on CPU

### 2. Full PyTorch CUDA / PyQt6 Desktop Lab (`saturn_app.py`)
```bash
pip install -r requirements.txt
python saturn_app.py
```
Adds **300-dpi publication-ready 4-panel PNG/PDF figure export**, **`TTS_99` (Time-to-Solution)** bar charts, **Parameter Sweep Lab**, **Real-World QUBO Problem Builders** (Graph 3-Coloring, `Max-2-SAT`, Delivery Routing TSP), and a **PySINDy Dominant-Mode Bifurcation Inspector**.

---

## Academic Attribution

* **Karate Club Dataset:** W. W. Zachary, *"An Information Flow Model for Conflict and Fission in Small Groups,"* *Journal of Anthropological Research* 33(4), 452–473 (1977).
* **IEEE 30-Bus Power Grid:** R. D. Christie, *Power Systems Test Case Archive*, University of Washington (1993); O. Alsac & B. Stott, *IEEE Trans. Power Appar. Syst.* PAS-93(3), 745–751 (1974).
* **Simulated Bifurcation (`bSB` / `dSB`):** H. Goto, K. Endo, M. Suzuki, Y. Sakai, T. Kanao, Y. Hamakawa, R. Hidaka, M. Yamasaki, and K. Tatsumura, *Science Advances* 7(6), eabe7953 (2021).
* **Chaotic Amplitude Control (`CIM-CAC`):** T. Leleu, Y. Yamamoto, P. L. McMahon, and K. Aihara, *Phys. Rev. Lett.* 122(4), 040607 (2019).
* **Oscillator-Based Ising Machines (`OIM`):** T. Wang and J. Roychowdhury, *Unconventional Computation and Natural Computation (UCNC)* (2019).
* **Benchmark Suites:** Stanford `Gset` (C. Helmberg, F. Rendl, Y. Ye) & `MQLib` (I. Dunning, S. Gupta, J. Silberholz, 2018).

## License
MIT License — free for university courses, research labs, and open-source modification.
