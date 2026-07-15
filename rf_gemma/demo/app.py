"""Gradio demo + static HTML snapshot for CPU smoke without server."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rf_gemma.demo.timeline import DualTimeline
from rf_gemma.pipeline.runtime import RuntimeEngine
from rf_gemma.schemas import ensure_dir


def render_static_demo_page(
    csi_path: str,
    skeleton_path: str,
    situation: str,
    policy: str,
    thinking: str,
    timeline_ascii: str,
    out_html: str | Path,
) -> Path:
    out_html = Path(out_html)
    ensure_dir(out_html.parent)
    html = f"""<!DOCTYPE html>
<html><head><meta charset='utf-8'><title>RF-Gemma Demo</title>
<style>
body{{margin:0;background:#0b0f14;color:#e2e8f0;font-family:Georgia,serif}}
.wrap{{display:grid;grid-template-columns:1fr 1.2fr 1fr;gap:12px;padding:16px;min-height:70vh}}
.panel{{background:#111827;border:1px solid #1f2937;padding:12px}}
img{{max-width:100%;height:auto;background:#000}}
.chip{{display:inline-block;padding:6px 12px;font-weight:700;letter-spacing:.04em}}
.suppress{{background:#14532d;color:#bbf7d0}}
.log{{background:#78350f;color:#fde68a}}
.escalate{{background:#7f1d1d;color:#fecaca}}
pre{{background:#020617;padding:10px;overflow:auto}}
</style></head><body>
<h1 style="padding:16px 16px 0">RF-Gemma Body Reasoner</h1>
<p style="padding:0 16px;color:#94a3b8">Camera-free CSI hero path · 3D KP truth panel · alarm fatigue contrast</p>
<div class="wrap">
  <div class="panel"><h3>INPUT · WiFi CSI</h3><img src="{Path(csi_path).as_posix()}" alt="csi"/></div>
  <div class="panel"><h3>REASONING · Gemma contract</h3>
    <div class="chip {policy}">{policy.upper()}</div>
    <p>{situation}</p>
    <details open><summary>thinking</summary><pre>{thinking}</pre></details>
  </div>
  <div class="panel"><h3>TRUTH · 3D KP</h3><img src="{Path(skeleton_path).as_posix()}" alt="skeleton"/></div>
</div>
<div class="panel" style="margin:0 16px 16px"><h3>ALARMS</h3><pre>{timeline_ascii}</pre></div>
</body></html>"""
    out_html.write_text(html, encoding="utf-8")
    return out_html


def build_demo(engine: RuntimeEngine) -> Any:
    import gradio as gr

    def run_seq(scene: str, subject: str, action: str, question: str):
        result = engine.replay_sequence(scene, subject, action, user_question=question or None)
        page = render_static_demo_page(
            result["csi_path"],
            result["skeleton_path"],
            result["situation"],
            result["policy"],
            result["thinking"],
            result["timeline_ascii"],
            Path(engine.outputs_root) / "demo" / "last.html",
        )
        return (
            result["csi_path"],
            result["skeleton_path"],
            f"{result['policy'].upper()}: {result['situation']}",
            result["thinking"],
            result["timeline_ascii"],
            str(page),
        )

    with gr.Blocks(title="RF-Gemma") as demo:
        gr.Markdown("# RF-Gemma Body Reasoner\nCSI-only hero · 3D KP verify · suppress/log/escalate")
        with gr.Row():
            scene = gr.Textbox(value="E01", label="scene")
            subject = gr.Textbox(value="S01", label="subject")
            action = gr.Textbox(value="A13", label="action")
        question = gr.Textbox(value="Why no alert?", label="interrogative (optional)")
        btn = gr.Button("Replay")
        with gr.Row():
            csi = gr.Image(label="CSI")
            skel = gr.Image(label="3D KP truth")
        out = gr.Textbox(label="Judgment")
        think = gr.Textbox(label="Thinking")
        tl = gr.Textbox(label="Dual timeline")
        path = gr.Textbox(label="Static HTML")
        btn.click(run_seq, [scene, subject, action, question], [csi, skel, out, think, tl, path])
    return demo
