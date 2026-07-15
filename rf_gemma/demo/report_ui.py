"""Self-contained HTML report for the real E2E run.

Every image is embedded as a base64 data URI so the file is portable (no relative
asset paths). Consumes the report dict produced by scripts/12_real_e2e_unsloth.py.
"""

from __future__ import annotations

import base64
import html as _html
from pathlib import Path
from typing import Any

from rf_gemma.schemas import ensure_dir


def _img(path: str | None, alt: str = "") -> str:
    if not path or not Path(path).exists():
        return f'<div class="noimg">{_html.escape(alt)} · n/a</div>'
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img alt="{_html.escape(alt)}" src="data:image/png;base64,{b64}"/>'


def _chip(policy: str) -> str:
    p = (policy or "log").lower()
    return f'<span class="chip {p}">{p.upper()}</span>'


def _esc(x: Any) -> str:
    return _html.escape(str(x))


def _judgment_card(title: str, j: dict[str, Any]) -> str:
    alts = "".join(f"<li>{_esc(a)}</li>" for a in (j.get("alternatives") or [])[:5])
    ev = "".join(f"<li>{_esc(e)}</li>" for e in (j.get("evidence") or [])[:6])
    think = _esc(j.get("thinking") or "")
    conf = float(j.get("confidence") or 0.0)
    return f"""
    <div class="jcard">
      <div class="jhead"><span class="mode">{_esc(title)}</span> {_chip(j.get('policy'))}
        <span class="conf">conf {conf:.2f}</span></div>
      <div class="hypo">{_esc(j.get('action_hypothesis') or '—')}</div>
      <p class="sit">{_esc(j.get('situation') or '')}</p>
      <div class="cols">
        <div><h5>alternatives</h5><ul>{alts or '<li>—</li>'}</ul></div>
        <div><h5>RF evidence</h5><ul>{ev or '<li>—</li>'}</ul></div>
      </div>
      <details><summary>reasoning trace</summary><pre>{think}</pre></details>
    </div>"""


def _timeline_html(steps: list[dict], thr: float) -> str:
    cells_e, cells_r = [], []
    for s in steps:
        ea = s.get("energy_alarm")
        pol = s.get("policy")
        t = s.get("t")
        energy = float(s.get("energy") or 0.0)
        on = "on" if ea else "off"
        cells_e.append(
            '<span class="tick ' + on + '" title="t=' + str(t) + ' e=' + f"{energy:.3f}" + '"></span>'
        )
        cls = {"escalate": "esc", "log": "log", "suppress": "sup"}.get(pol, "none")
        cells_r.append(
            '<span class="tick r-' + cls + '" title="t=' + str(t) + ' ' + str(pol) + '"></span>'
        )
    return f"""
    <div class="tl">
      <div class="tlrow"><span class="tllab">energy detector</span><div class="ticks">{''.join(cells_e)}</div></div>
      <div class="tlrow"><span class="tllab">Gemma reasoned</span><div class="ticks">{''.join(cells_r)}</div></div>
      <div class="tlnote">energy-alarm threshold = {thr:.3f} (median window energy) · ● escalate ● log ● suppress</div>
    </div>"""


def _metric(label: str, value: str, sub: str = "") -> str:
    return f'<div class="metric"><div class="mv">{_esc(value)}</div><div class="ml">{_esc(label)}</div><div class="ms">{_esc(sub)}</div></div>'


def render_report_html(
    report: dict[str, Any],
    per_mode: dict[str, dict],
    eval_rows: list[dict],
    out_html: str | Path,
) -> Path:
    out_html = Path(out_html)
    ensure_dir(out_html.parent)

    d = report
    fc = d.get("phase3_forced_choice", {})
    opn = d.get("phase3_open_language", {})
    integ = d.get("phase6_integrity", {})
    hero = d.get("phase7_hero", {})
    af = d.get("phase8_alarm_fatigue", {})
    data1 = d.get("phase1_data", {})

    depends = integ.get("depends_on_image")
    metrics = "".join([
        _metric("alarm reduction", f"{af.get('reduction_ratio',0)*100:.0f}%",
                f"{af.get('energy_alarms',0)} energy alarms → {af.get('reasoned_escalations',0)} reasoned escalations"),
        _metric("integrity: uses the image", "YES" if depends else "NO",
                "situation/policy changes when CSI is replaced by noise"),
        _metric("action-ID top-1 (frozen)", f"{fc.get('top1_accuracy',0)*100:.0f}%",
                f"chance {fc.get('chance_level',0)*100:.0f}% · {fc.get('n_candidates','?')}-way · baseline, no LoRA"),
        _metric("open-language hit (frozen)", f"{opn.get('action_hit_rate',0)*100:.0f}%",
                f"n={opn.get('n','?')} · zero-shot baseline"),
    ])

    # hero panels
    modes_order = ["proactive", "reactive", "interrogative"]
    hero_spec = None
    hero_skel = None
    hero_card = {}
    jcards = []
    for m in modes_order:
        if m in per_mode:
            jm = per_mode[m]
            hero_spec = hero_spec or jm.get("csi_spec_path")
            hero_skel = hero_skel or jm.get("skeleton_path")
            hero_card = hero_card or jm.get("card", {})
            jcards.append(_judgment_card(m, jm))
    jcards_html = "".join(jcards) or "<p>no mode judgments captured</p>"

    def _pc(v, fmt="{:.3f}"):
        return "—" if v is None else fmt.format(v) if isinstance(v, float) else str(v)
    physics_html = (
        "<div class='pcard'>"
        f"<span><b>doppler</b> {_pc(hero_card.get('doppler_energy'))}</span>"
        f"<span><b>vel_sign</b> {_pc(hero_card.get('velocity_sign'),'{:+.3f}')}</span>"
        f"<span><b>envelope</b> {_pc(hero_card.get('envelope_shape'))}</span>"
        f"<span><b>onset</b> {_pc(hero_card.get('onset_frac'),'{:.2f}')}</span>"
        f"<span><b>periodicity</b> {_pc(hero_card.get('periodicity'),'{:.2f}')}</span>"
        f"<span><b>cadence</b> {_pc(hero_card.get('cadence_hz'))} Hz</span>"
        f"<span><b>transients</b> {_pc(hero_card.get('transient_count'))}</span>"
        "</div>"
    )

    # eval table
    rows = ""
    for r in eval_rows:
        rows += (
            f"<tr><td>{_esc(r['id'])}</td><td>{_esc(r['true_desc'])}</td>"
            f"<td>{'✓' if r['open_hit'] else '·'}</td>"
            f"<td>{_esc(r['fc_pred'])} {'✓' if r['fc_correct'] else '✗'}</td>"
            f"<td>{_chip(r['judgment']['policy'])}</td>"
            f"<td>{r['judgment']['confidence']:.2f}</td></tr>"
        )

    ihero = integ.get("hero", {})
    iwrong = integ.get("wrong_csi", {})
    icard = integ.get("card_only", {})
    integrity_html = f"""
    <div class="integ">
      <div class="ibar"><span>hero (real CSI image)</span><div class="bar"><i style="width:{float(ihero.get('confidence',0))*100:.0f}%"></i></div><b>{_chip(ihero.get('policy'))} {float(ihero.get('confidence',0)):.2f}</b></div>
      <div class="ibar"><span>wrong CSI (noise)</span><div class="bar"><i class="w" style="width:{float(iwrong.get('confidence',0))*100:.0f}%"></i></div><b>{_chip(iwrong.get('policy'))} {float(iwrong.get('confidence',0)):.2f}</b></div>
      <div class="ibar"><span>card-only (no image)</span><div class="bar"><i class="c" style="width:{float(icard.get('confidence',0))*100:.0f}%"></i></div><b>{_chip(icard.get('policy'))} {float(icard.get('confidence',0)):.2f}</b></div>
      <p class="wrongsit">real-CSI read: “{_esc(ihero.get('situation',''))}”<br/>noise read: “{_esc(iwrong.get('situation',''))}”</p>
      <p class="wrongsit">→ judgment depends on the image: <b>{_esc(integ.get('depends_on_image'))}</b> (reading changed: {_esc(integ.get('reading_changed_vs_noise'))}, policy changed: {_esc(integ.get('policy_changed_vs_noise'))})</p>
    </div>"""

    tl_html = _timeline_html(hero.get("steps", []), hero.get("energy_alarm_threshold", 0.0))

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>RF-Gemma · MM-Fi × Gemma 4 · real E2E</title>
<style>
:root{{--bg:#0a0e14;--panel:#111826;--edge:#1e293b;--ink:#e6edf3;--dim:#93a4b8;--acc:#7dd3fc;}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
header{{padding:26px 28px 12px}}
h1{{margin:0;font-size:26px;letter-spacing:-.02em}}
h1 small{{color:var(--acc);font-weight:600}}
.sub{{color:var(--dim);margin:6px 0 0}}
.prov{{margin:10px 0 0;font-size:12.5px;color:var(--dim)}}
.prov code{{background:#0f1826;padding:2px 6px;border-radius:5px;color:#cbd5e1}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;padding:16px 28px}}
.metric{{background:var(--panel);border:1px solid var(--edge);border-radius:12px;padding:14px 16px}}
.mv{{font-size:28px;font-weight:700;color:var(--acc)}}
.ml{{font-size:13px;margin-top:2px}}
.ms{{font-size:11.5px;color:var(--dim);margin-top:3px}}
section{{padding:8px 28px 20px}}
h2{{font-size:15px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);border-bottom:1px solid var(--edge);padding-bottom:8px}}
.hero{{display:grid;grid-template-columns:1.1fr 1.4fr 1fr;gap:14px}}
.panel{{background:var(--panel);border:1px solid var(--edge);border-radius:12px;padding:14px}}
.panel h4{{margin:0 0 10px;font-size:12.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--dim)}}
img{{max-width:100%;border-radius:8px;display:block;background:#000}}
.noimg{{color:var(--dim);font-size:12px;padding:20px;text-align:center;border:1px dashed var(--edge);border-radius:8px}}
.tag{{font-size:11px;color:#fca5a5;border:1px solid #7f1d1d;border-radius:6px;padding:1px 6px;margin-left:6px}}
.pcard{{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}}
.pcard span{{background:#0d1420;border:1px solid var(--edge);border-radius:6px;padding:3px 8px;font-size:11.5px;color:#cbd5e1}}
.pcard b{{color:var(--acc);font-weight:600}}
.jcard{{border:1px solid var(--edge);border-radius:10px;padding:12px;margin-bottom:12px;background:#0d1420}}
.jhead{{display:flex;align-items:center;gap:8px}}
.mode{{text-transform:uppercase;font-size:11px;letter-spacing:.08em;color:var(--dim)}}
.conf{{margin-left:auto;font-size:12px;color:var(--dim)}}
.hypo{{font-weight:600;margin:6px 0 2px;color:#fff}}
.sit{{margin:4px 0;font-size:13.5px}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:10px;font-size:12.5px}}
.cols h5{{margin:6px 0 2px;color:var(--dim);font-size:11px;text-transform:uppercase}}
.cols ul{{margin:0;padding-left:16px;color:#cbd5e1}}
details{{margin-top:8px}} summary{{cursor:pointer;color:var(--dim);font-size:12px}}
pre{{background:#060a10;border-radius:6px;padding:8px;overflow:auto;font-size:11.5px;color:#9fb0c3;white-space:pre-wrap}}
.chip{{display:inline-block;padding:3px 9px;border-radius:6px;font-weight:700;font-size:11px;letter-spacing:.03em}}
.suppress{{background:#14532d;color:#bbf7d0}} .log{{background:#78350f;color:#fde68a}} .escalate{{background:#7f1d1d;color:#fecaca}}
.tl{{background:var(--panel);border:1px solid var(--edge);border-radius:12px;padding:16px}}
.tlrow{{display:flex;align-items:center;gap:12px;margin:6px 0}}
.tllab{{width:130px;color:var(--dim);font-size:12.5px;text-align:right}}
.ticks{{display:flex;gap:3px;flex-wrap:wrap}}
.tick{{width:20px;height:20px;border-radius:4px;background:#1a2434}}
.tick.on{{background:#ef4444}} .tick.off{{background:#1a2434}}
.tick.r-esc{{background:#ef4444}} .tick.r-log{{background:#f59e0b}} .tick.r-sup{{background:#22c55e}} .tick.r-none{{background:#1a2434}}
.tlnote{{color:var(--dim);font-size:11.5px;margin-top:8px}}
.integ .ibar{{display:flex;align-items:center;gap:10px;margin:8px 0;font-size:13px}}
.integ .ibar span{{width:150px;color:var(--dim)}}
.bar{{flex:1;background:#0d1420;border-radius:6px;height:14px;overflow:hidden}}
.bar i{{display:block;height:100%;background:var(--acc)}}
.bar i.w{{background:#ef4444}} .bar i.c{{background:#f59e0b}}
.wrongsit{{color:var(--dim);font-size:12.5px;font-style:italic;margin-top:8px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid var(--edge)}}
th{{color:var(--dim);font-weight:600;font-size:11px;text-transform:uppercase}}
.foot{{color:var(--dim);font-size:12px;padding:6px 28px 40px}}
.foot b{{color:#cbd5e1}}
</style></head><body>
<header>
  <h1>RF-Gemma Body Reasoner <small>MM-Fi × Gemma&nbsp;4</small></h1>
  <p class="sub">Camera-free WiFi-CSI motion &amp; liveness triage with explainable, physics-calibrated alert arbitration. Frozen Gemma-4 zero-shot baseline (Phase 3) — fine-grained action-ID is a labelled baseline; LoRA (Phase 5) deferred.</p>
  <p class="prov">REAL run · dataset <code>{_esc(data1.get('mmfi_root',''))}</code> · split <code>{_esc(data1.get('split',''))}</code>
  ({_esc(data1.get('protocol',''))}) · train {_esc(data1.get('n_train'))} / val {_esc(data1.get('n_val'))} seq ·
  subject-disjoint <b>{_esc(data1.get('subject_disjoint'))}</b> · model <code>{_esc(d.get('config',{}).get('model',''))}</code> ·
  reasoner <code>{_esc(d.get('reasoner'))}</code> · {_esc(d.get('elapsed_sec'))}s</p>
  <p class="prov">split rule: {_esc(data1.get('split_note',''))}</p>
</header>
<div class="metrics">{metrics}</div>

<section>
  <h2>Hero sequence · {_esc(hero.get('sequence',''))} — {_esc(hero.get('action_desc',''))}</h2>
  <div class="hero">
    <div class="panel"><h4>Input · temporal CSI strip + physics card</h4>{_img(hero_spec, 'csi')}
      <p style="color:var(--dim);font-size:12px;margin:10px 0 6px">Temporal motion strip — N timestamped panels, time L→R (3 antenna bands · y=subcarrier). Hero input = this image + the physics card below (from CSI amplitude+phase). No labels, no keypoints.</p>
      {physics_html}</div>
    <div class="panel"><h4>Gemma 4 reasoning · proactive / reactive / interrogative</h4>{jcards_html}</div>
    <div class="panel"><h4>Truth · 3D 17-KP <span class="tag">AUDIT ONLY</span></h4>{_img(hero_skel, 'skeleton')}
      <p style="color:var(--dim);font-size:12px;margin:10px 0 0">Ground-truth 3D keypoints (<code>ground_truth.npy</code>) — forensic verification, never fed to the hero reasoner. Shown as points: MM-Fi's released toolbox does not document the 17-joint index order, so bones are not drawn (no guessed skeleton).</p></div>
  </div>
</section>

<section>
  <h2>Alarm fatigue · dense energy alarms vs sparse reasoned escalations</h2>
  {tl_html}
</section>

<section>
  <h2>Integrity · does the answer depend on the CSI image?</h2>
  {integrity_html}
</section>

<section>
  <h2>Per-sequence evaluation ({_esc(opn.get('n'))} val sequences)</h2>
  <table><thead><tr><th>sequence</th><th>true action</th><th>open hit</th><th>forced choice</th><th>policy</th><th>conf</th></tr></thead>
  <tbody>{rows}</tbody></table>
</section>

<p class="foot">
  <b>Honest scope:</b> WiFi CSI → pose is coarse (MM-Fi paper notes WiFi HPE trails LiDAR/RGB); the value is open-language reasoning + semantic arbitration, not mm-level accuracy.
  <b>escalate</b> is a hypothesis for human review, never an autonomous action. MM-Fi covers daily/rehab actions only — no fire, heart-rate, or live capture.
  Dataset MM-Fi (NeurIPS 2023), <b>CC BY-NC 4.0</b> — non-commercial research/demo. {_esc(d.get('truth',''))}
</p>
</body></html>"""
    out_html.write_text(html, encoding="utf-8")
    return out_html
