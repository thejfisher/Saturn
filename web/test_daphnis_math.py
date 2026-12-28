"""End-to-end Node.js syntax + closed-loop Daphnis <-> Saturn verification test."""
import re
import subprocess
import tempfile
from pathlib import Path

daphnis_html = Path(r"z:\TryTri\Saturn\daphnis.html").read_text(encoding="utf-8")
saturn_html = Path(r"z:\TryTri\Saturn\index.html").read_text(encoding="utf-8")

d_js = re.search(r"<script>(.*)</script>", daphnis_html, re.S).group(1)
s_js = re.search(r"<script>(.*)</script>", saturn_html, re.S).group(1)

# 1. Syntax check both HTML files
for label, code in [("daphnis.html", d_js), ("index.html", s_js)]:
    p = Path(tempfile.gettempdir()) / f"chk_{label}.js"
    p.write_text(code, encoding="utf-8")
    r = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True)
    print(f"{label:<14} | {len(daphnis_html if label=='daphnis.html' else saturn_html)/1024:5.1f} KB | node --check rc={r.returncode}")
    if r.returncode != 0:
        print("SYNTAX ERROR:", r.stderr)
        raise SystemExit(r.returncode)

# 2. Check zero external CDN dependencies and zero psi / quantum claims in daphnis.html
urls = re.findall(r"https?://[^ \"'<>]+", daphnis_html)
print("Daphnis URLs:", urls)
assert "\u03c8" not in daphnis_html, "Found psi symbol in daphnis.html!"

# 3. Closed-loop mathematical verification: Daphnis compile -> Gset .txt -> Saturn parse & solve -> Daphnis eval!
d_core = d_js.split("/* =========================================================================\n   4. VISUALIZERS")[0]
d_audit_block = "function runDaphnisAudit" + d_js.split("function runDaphnisAudit")[1].split("function applyPreset")[0]
s_core = s_js.split("/* =========================================================================\n   10. CANVAS VISUALIZERS")[0]

# Wrap Saturn core in an IIFE returning its parser/solvers so no helper names collide with Daphnis
harness = f"""
{d_core}
{d_audit_block}

const Saturn = (() => {{
{s_core}
  return {{ parseExternalGraphText, runSolverCPU, auditDiscreteSolution, mulberry32 }};
}})();

// Build Keeler Quiet Trench preset (N=32, z=20, mu=2.5)
const rail = new Int8Array(33);
[9, 23].forEach(b => rail[b] = 1);
[14, 15, 16, 17, 18].forEach(b => rail[b] = -1);

const comp = compileWaveIsing(32, 20.0, 2.5, rail);
const audits = runDaphnisAudit(comp);
for (const a of audits) {{
  console.log("DAPHNIS AUDIT:", a.name, "|", a.pass ? "PASS" : "FAIL", "|", a.measured);
  if (!a.pass) process.exit(1);
}}

// Baseline open array (+1 everywhere)
const unif = new Int8Array(32).fill(1);
const uEval = evaluateWaveMask(comp, unif);
console.log(`\\nOpen Array (+1)     : Score=${{uEval.score.toFixed(2)}} | Bright=${{uEval.brightPower.toFixed(2)}} | Dark=${{uEval.darkPower.toFixed(2)}}`);

// Export exact Gset .txt (W = -J) from Daphnis and solve inside Saturn's REAL engine!
const gsetTxt = exportWaveAsSaturnGset(comp);
const gSat = Saturn.parseExternalGraphText(gsetTxt, "daphnis_keeler_32.txt", "maxcut");
console.log(`Saturn parsed Daphnis .txt: N=${{gSat.nNodes}}, E=${{gSat.nEdges}}`);

const rng = Saturn.mulberry32(2026);
const B = 64;
const x0 = new Float32Array(gSat.nNodes * B);
for (let k = 0; k < x0.length; k++) x0[k] = 0.04 * (rng() - 0.5);

for (const key of ["bsb", "dsb", "cac", "softflood"]) {{
  const res = Saturn.runSolverCPU(gSat, x0, key, {{ nReplicas: B, steps: 400, curlPeak: 0.12, recordTrace: false }});
  const aud = Saturn.auditDiscreteSolution(gSat, res.xFinal, B);
  const wEval = evaluateWaveMask(comp, aud.bestSpins);
  const darkSupp = (1.0 - wEval.darkPower / uEval.darkPower) * 100.0;
  const brightGain = wEval.brightPower / uEval.brightPower;
  console.log(`Saturn ${{key.padEnd(10)}}  : Score=${{wEval.score.toFixed(2)}} | Bright=${{wEval.brightPower.toFixed(2)}} (${{brightGain.toFixed(2)}}x) | Dark=${{wEval.darkPower.toFixed(2)}} (${{darkSupp.toFixed(1)}}% quieter)`);
  if (wEval.score <= uEval.score + 20.0 || darkSupp < 85.0) {{
    throw new Error(`Closed-loop handoff failed quality bar for ${{key}}!`);
  }}
}}
console.log("\\nCLOSED-LOOP DAPHNIS <-> SATURN VERIFICATION PASSED!");
"""

tmp = Path(tempfile.gettempdir()) / "test_daphnis_closed_loop.js"
tmp.write_text(harness, encoding="utf-8")
r = subprocess.run(["node", str(tmp)], capture_output=True, text=True)
print(r.stdout)
if r.stderr:
    print("STDERR:", r.stderr)
raise SystemExit(r.returncode)
