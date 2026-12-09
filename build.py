#!/usr/bin/env python3
"""Inline src/sim.js and src/app.js into src/index.template.html -> dist/index.html (single static file)."""
from pathlib import Path

root = Path(__file__).resolve().parent
src = root / "src"
html = (src / "index.template.html").read_text(encoding="utf-8")
html = html.replace("/*SIM*/", (src / "sim.js").read_text(encoding="utf-8"))
html = html.replace("/*APP*/", (src / "app.js").read_text(encoding="utf-8"))
html = html.replace("/*HEADS*/", (src / "heads.js").read_text(encoding="utf-8"), 1)
common = (src / "seg_common.js").read_text(encoding="utf-8")
html = html.replace("/*TRAIN*/", (src / "train.js").read_text(encoding="utf-8").replace("/*SEGCOMMON*/", common).replace("/*GPU_GATEWAY*/", (src / "gpu_gateway.js").read_text(encoding="utf-8")))
html = html.replace("/*WORKER*/", (src / "worker.js").read_text(encoding="utf-8").replace("/*SEGCOMMON*/", common))
html = html.replace("/*DOCS*/", (src / "docs.js").read_text(encoding="utf-8"))
out = root / "dist" / "index.html"
out.parent.mkdir(exist_ok=True)
out.write_text(html, encoding="utf-8")
print(f"wrote {out.relative_to(root)} ({len(html) / 1024:.0f} KiB)")
