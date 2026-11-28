"""Build the HTML review report and the README for one run of an analysis task.

Usage (from the project root):
    python scripts/make_report.py 02_cluster                         # latest run of the task
    python scripts/make_report.py 02_cluster 02_cluster_20261010-1438

Reads, for results/<task_id>/<run_id>/:
  notes.md      aim, logic flow / pseudocode, explanation, caveats (written by hand)
  figures/*     embedded as base64 so the single .html file can be copied off the server
  tables/*.csv  first rows shown
  scripts/<task_id>.py|.R|.sh   full code shown
Writes:
  reports/<run_id>.html
  results/<task_id>/<run_id>/README.md   which task, run and conversation produced each file
"""

import base64
import html
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import markdown
import pandas as pd

task_id = sys.argv[1]
task_dir = Path("results") / task_id
run_id = sys.argv[2] if len(sys.argv) > 2 else max(p.name for p in task_dir.iterdir() if p.is_dir())
run_dir = task_dir / run_id
out_html = Path("reports") / f"{run_id}.html"
out_html.parent.mkdir(exist_ok=True)

# Provenance: the conversation id is exported by .claude/hooks/conversation_log.py
conversation_id = os.environ.get("CLAUDE_SESSION_ID", "n/a")
git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "n/a"
log_path = Path("logs") / f"{run_id}.log"
provenance = {
    "Task": task_id,
    "Run": run_id,
    "Conversation": conversation_id,
    "Git commit": git_commit,
    "Log": str(log_path) if log_path.exists() else "n/a",
    "Report built": f"{datetime.now():%Y-%m-%d %H:%M}",
}
figures = sorted(f for f in (run_dir / "figures").glob("*") if f.suffix in {".png", ".jpg", ".jpeg", ".svg"})
tables = sorted((run_dir / "tables").glob("*.csv"))

# ---- README.md in the run folder ----
readme_lines = [f"# {task_id} / {run_id}", ""]
readme_lines += [f"- **{key}:** {value}" for key, value in provenance.items()]
readme_lines += [f"- **Report:** {out_html}", "", "## Files", ""]
readme_lines += [f"- `{path.relative_to(run_dir)}`" for path in figures + tables]
(run_dir / "README.md").write_text("\n".join(readme_lines) + "\n")

# ---- HTML report ----
provenance_rows = "".join(f"<tr><th>{key}</th><td>{html.escape(value)}</td></tr>" for key, value in provenance.items())
parts = [f"<table class='provenance'>{provenance_rows}</table>"]
parts.append(markdown.markdown((run_dir / "notes.md").read_text(), extensions=["fenced_code", "tables"]))

parts.append("<h2>Figures</h2>")
for fig in figures:
    caption = f"<figcaption>{fig.name} · {run_id}</figcaption>"
    if fig.suffix == ".svg":
        parts.append(f"<figure>{fig.read_text()}{caption}</figure>")
    else:
        b64 = base64.b64encode(fig.read_bytes()).decode()
        mime = "png" if fig.suffix == ".png" else "jpeg"
        parts.append(f'<figure><img src="data:image/{mime};base64,{b64}">{caption}</figure>')

parts.append("<h2>Tables</h2>")
for table in tables:
    df = pd.read_csv(table)
    parts.append(f"<h3>{table.name} ({len(df):,} rows; first 20)</h3>{df.head(20).to_html(index=False)}")

parts.append("<h2>Code</h2>")
for script in sorted(Path("scripts").glob(f"{task_id}*")):
    parts.append(f"<h3>{script}</h3><pre><code>{html.escape(script.read_text())}</code></pre>")

style = """body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;line-height:1.5}
pre{background:#f6f8fa;padding:1rem;overflow-x:auto;font-size:13px}img{max-width:100%}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:3px 8px;text-align:left}
table.provenance{background:#f6f8fa}figure{margin:1.5rem 0}figcaption{color:#666;font-size:13px}"""
# Render ```mermaid blocks in notes.md as diagrams (needs internet when viewing; the text stays readable offline)
mermaid = """<script type="module">import m from "https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.esm.min.mjs";
document.querySelectorAll("code.language-mermaid").forEach(c=>{c.parentElement.outerHTML=`<pre class="mermaid">${c.textContent}</pre>`});
m.initialize({startOnLoad:false});m.run();</script>"""
out_html.write_text(
    f"<!doctype html><html><head><meta charset='utf-8'><title>{run_id}</title><style>{style}</style></head>"
    f"<body>{''.join(parts)}{mermaid}</body></html>"
)
print(f"Wrote {out_html} and {run_dir / 'README.md'}")
