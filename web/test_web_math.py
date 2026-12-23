"""Headless Node.js syntax + math verifier for Saturn web/index.html."""
import re
import subprocess
import tempfile
from pathlib import Path

html_path = Path(r"z:\TryTri\Saturn\web\index.html")
html = html_path.read_text(encoding="utf-8")
js = re.search(r"<script>(.*)</script>", html, re.S).group(1)

# 1. Full-file JavaScript syntax check via node --check
full_js_tmp = Path(tempfile.gettempdir()) / "saturn_web_syntax.js"
full_js_tmp.write_text(js, encoding="utf-8")
chk = subprocess.run(["node", "--check", str(full_js_tmp)], capture_output=True, text=True)
print(f"HTML size: {len(html)/1024:.1f} KB | node --check rc={chk.returncode}")
if chk.returncode != 0:
    print("SYNTAX ERROR:", chk.stderr)
    raise SystemExit(chk.returncode)

# Verify zero external CDN scripts/stylesheets
urls = re.findall(r"https?://[^ \"'<>]+", html)
print("External URLs in HTML:", urls)

# 2. Math & parser verification across AutoCheck, Sample 1, Sample 2, and Stanford G1
core_js = js.split("/* =========================================================================\n   10. CANVAS VISUALIZERS")[0]
harness = """
const fs = require("fs");
(async () => {
  const checks = await runBuiltInAutoCheck();
  for (const c of checks) {
    console.log("AUTOCHECK:", c.name, "|", c.status, "|", c.measured);
    if (c.status === "FAIL") process.exit(1);
  }

  const tests = [
    ["SAMPLE 1 (Karate 1977)", "z:/TryTri/Saturn/examples/sample1_zachary1977_karate.txt", 179, 64, 400],
    ["SAMPLE 2 (IEEE 30-Bus)", "z:/TryTri/Saturn/examples/sample2_ieee30_powergrid.txt", 35, 64, 400],
    ["Stanford G1 (N=800)",    "z:/TryTri/Saturn/examples/G1.txt", 11624, 32, 400],
  ];

  for (const [label, path, opt, B, steps] of tests) {
    const g = parseExternalGraphText(fs.readFileSync(path, "utf8"), path.split("/").pop(), "auto");
    console.log(`\\n=== ${label} | N=${g.nNodes}, E=${g.nEdges}, knownBKS=${g.knownBKS}, cit=${g.citationText ? "OK" : "NONE"} ===`);
    if (g.knownBKS !== opt) throw new Error(`Expected knownBKS=${opt}, got ${g.knownBKS}`);
    const rng = mulberry32(42), x0 = new Float32Array(g.nNodes * B);
    for (let k = 0; k < x0.length; k++) x0[k] = 0.04 * (rng() - 0.5);
    for (const key of ["bsb", "dsb", "cac", "softflood"]) {
      const res = runSolverCPU(g, x0, key, { nReplicas: B, steps, curlPeak: 0.12, recordTrace: false });
      const aud = auditDiscreteSolution(g, res.xFinal, B);
      const pct = ((aud.bestCut / opt) * 100).toFixed(2);
      const hitsOpt = Array.from(aud.cuts).filter(v => Math.abs(v - opt) < 1e-6).length;
      console.log(`  JS ${key.padEnd(10)} best=${String(aud.bestCut).padStart(7)} (${pct}%) | optHits=${hitsOpt}/${B} | mean=${aud.meanCut.toFixed(1)} | ${res.elapsedMs.toFixed(1)} ms`);
    }
  }
})();
"""

tmp = Path(tempfile.gettempdir()) / "saturn_web_math_test.js"
tmp.write_text(core_js + harness, encoding="utf-8")
r = subprocess.run(["node", str(tmp)], capture_output=True, text=True)
print(r.stdout)
if r.stderr:
    print("STDERR:", r.stderr)
raise SystemExit(r.returncode)
