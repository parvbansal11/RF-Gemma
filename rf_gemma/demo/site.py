"""Self-contained interactive product demo site (light theme).

Renders a single portable HTML file with the session data embedded as JSON and
all CSS/JS inline. The data is produced from a real run (real CSI strips, real
physics, real Gemma judgments); the page just replays it so the product flow is
visible end to end. No external assets, no build step, works offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rf_gemma.schemas import ensure_dir

_CSS = """
:root{
  --bg:#f5f6f8; --surface:#ffffff; --surface-2:#fafbfc; --border:#e4e7ec;
  --ink:#111827; --ink-2:#4b5563; --muted:#9aa2af; --accent:#2563eb; --accent-soft:#eff4ff;
  --ok:#15803d; --ok-bg:#eef7f0; --warn:#b45309; --warn-bg:#fbf5e9; --esc:#b91c1c; --esc-bg:#fbecec;
  --shadow:0 1px 2px rgba(16,24,40,.05),0 1px 3px rgba(16,24,40,.06);
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  font-size:15px;line-height:1.55}
h1,h2,h3{font-weight:600;letter-spacing:-.01em;margin:0}
button{font-family:inherit;cursor:pointer}
.wrap{max-width:1180px;margin:0 auto;padding:28px 24px 60px}
.small{font-size:12.5px;color:var(--muted)}

/* landing */
.hero{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:40px;box-shadow:var(--shadow)}
.eyebrow{font-size:12px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}
.hero h1{font-size:30px;margin:10px 0 8px}
.hero p.lead{font-size:17px;color:var(--ink-2);max-width:660px;margin:0 0 22px}
.cta{display:inline-flex;align-items:center;gap:8px;background:var(--accent);color:#fff;border:none;
  padding:12px 22px;border-radius:10px;font-size:15px;font-weight:600}
.cta:hover{background:#1d4fd7}
.feats{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:30px}
.feat{background:var(--surface-2);border:1px solid var(--border);border-radius:12px;padding:16px}
.feat h3{font-size:15px;margin-bottom:6px}
.feat p{font-size:13.5px;color:var(--ink-2);margin:0}

/* console */
#console{display:none}
.topbar{display:flex;align-items:center;gap:12px;background:var(--surface);border:1px solid var(--border);
  border-radius:12px;padding:12px 16px;box-shadow:var(--shadow)}
.topbar .brand{font-weight:600}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:600;padding:5px 12px;border-radius:20px}
.pill.ok{background:var(--ok-bg);color:var(--ok)} .pill.warn{background:var(--warn-bg);color:var(--warn)}
.pill.esc{background:var(--esc-bg);color:var(--esc)}
.grid{display:grid;grid-template-columns:150px 1fr 220px;gap:16px;margin-top:16px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px;box-shadow:var(--shadow)}
.card h3{font-size:12px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);margin-bottom:10px}
.zones div{padding:9px 10px;border-radius:8px;font-size:13.5px;color:var(--ink-2);display:flex;justify-content:space-between;align-items:center}
.zones div.active{background:var(--accent-soft);color:var(--accent);font-weight:600}
.mini{font-size:11px;border-radius:10px;padding:1px 8px}
.chain{display:flex;flex-direction:column;gap:12px}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.strip{width:100%;border-radius:8px;border:1px solid var(--border);display:block}
.pchips{display:flex;flex-wrap:wrap;gap:6px}
.chip{font-size:12px;border-radius:7px;padding:3px 9px;background:var(--surface-2);border:1px solid var(--border);color:var(--ink-2)}
.chip b{color:var(--accent);font-weight:600}
.arrow{text-align:center;color:var(--muted);font-size:18px;margin:-4px 0}
.assess h2{font-size:17px;margin:2px 0 4px}
.assess .desc{font-size:14px;color:var(--ink-2)}
.kv{font-size:12.5px;color:var(--ink-2);margin-top:8px}
.kv li{margin:2px 0}
.policy{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:600;padding:4px 12px;border-radius:20px;margin-left:auto}
.kp{width:100%;height:150px;background:var(--surface-2);border:1px solid var(--border);border-radius:8px}
.askbox{width:100%;border:1px solid var(--border);border-radius:8px;padding:8px 10px;font-size:13px;color:var(--ink);background:var(--surface-2)}
.askbtn{margin-top:8px;width:100%;background:var(--accent-soft);color:var(--accent);border:1px solid #d5e2ff;border-radius:8px;padding:8px;font-size:13px;font-weight:600}
.answer{margin-top:10px;font-size:13px;color:var(--ink-2);background:var(--accent-soft);border-radius:8px;padding:10px;display:none}
.bottom{display:grid;grid-template-columns:1fr 220px;gap:16px;margin-top:16px}
.controls{display:flex;align-items:center;gap:10px;margin-bottom:12px}
.controls button{border:1px solid var(--border);background:var(--surface);border-radius:8px;padding:7px 12px;font-size:13px;color:var(--ink)}
.controls button.play{background:var(--accent);color:#fff;border:none;font-weight:600}
.tl-row{display:flex;align-items:center;gap:10px;margin:5px 0}
.tl-row .lab{width:70px;text-align:right;font-size:11.5px;color:var(--muted)}
.ticks{flex:1;display:flex;gap:4px}
.tick{flex:1;height:18px;border-radius:4px;background:var(--surface-2);border:1px solid var(--border);cursor:pointer}
.tick.on{background:#ef7a7a;border-color:#ef7a7a}
.tick.r-suppress{background:#7fc98f;border-color:#7fc98f}
.tick.r-log{background:#e6b565;border-color:#e6b565}
.tick.r-escalate{background:#e07070;border-color:#e07070}
.tick.cur{outline:2px solid var(--accent);outline-offset:1px}
.inbox .item{font-size:12.5px;border-radius:8px;padding:10px;margin-bottom:8px}
.inbox .item.esc{background:var(--esc-bg);color:#7a1414}
.inbox .item.calm{background:var(--ok-bg);color:var(--ok)}
.legend{font-size:11.5px;color:var(--muted);margin-top:10px}
.legend b{font-weight:600}
.footnote{margin-top:22px;font-size:12px;color:var(--muted);line-height:1.6}
@media(max-width:900px){.grid{grid-template-columns:1fr}.bottom{grid-template-columns:1fr}.feats{grid-template-columns:1fr}}
"""

_JS = """
const $=s=>document.querySelector(s);
let i=0, timer=null;

function chip(label,val,accent){return `<span class="chip"><b>${label}</b> ${val}</span>`.replace('<b>','<b'+(accent?'':' style="color:var(--ink-2)"')+'>');}

function policyClass(p){return p;}
function policyLabel(p){return {suppress:'Routine, no alert',log:'Logged for context',escalate:'Flagged for review'}[p]||p;}

function renderKP(pts){
  const w=200,h=150,pad=16;
  let c='';
  pts.forEach(p=>{
    const x=pad+p[0]*(w-2*pad), y=pad+p[1]*(h-2*pad);
    const t=p[1];
    const col=`rgb(${Math.round(120+80*t)},${Math.round(90+60*(1-t))},${Math.round(200-90*t)})`;
    c+=`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="${col}"/>`;
  });
  return `<svg class="kp" viewBox="0 0 ${w} ${h}" preserveAspectRatio="xMidYMid meet">${c}</svg>`;
}

function render(){
  const m=DATA.moments[i];
  $('#strip').src=m.strip;
  $('#physics').innerHTML=[
    chip('doppler',m.physics.doppler_energy.toFixed(2),1),
    chip('velocity',(m.physics.velocity_sign>=0?'+':'')+m.physics.velocity_sign.toFixed(2),1),
    chip('envelope',m.physics.envelope_shape,0),
    chip('onset',m.physics.onset_frac.toFixed(2),0),
    chip('periodicity',m.physics.periodicity.toFixed(2),0),
    chip('transients',m.physics.transient_count,0)
  ].join('');
  $('#mode').textContent=m.mode;
  const pol=m.policy;
  const pe=$('#policy'); pe.className='policy pill '+pol;
  pe.innerHTML=policyLabel(pol)+' · '+(m.confidence*100).toFixed(0)+'%';
  $('#situation').textContent=m.situation;
  $('#evidence').innerHTML=m.evidence.map(e=>`<li>${e}</li>`).join('');
  $('#kpwrap').innerHTML=renderKP(m.kp);
  $('#momentlabel').textContent='Event '+(i+1)+' of '+DATA.moments.length+' · t='+m.t+'s';
  $('#answer').style.display='none';
  // status pill
  const st=$('#status'); st.className='pill '+(pol==='escalate'?'esc':pol==='log'?'warn':'ok');
  st.innerHTML=(pol==='escalate'?'Review needed':pol==='log'?'Monitoring':'All clear');
  // timeline current
  document.querySelectorAll('.tick').forEach((t,k)=>t.classList.toggle('cur',k===i));
}

function step(d){i=(i+d+DATA.moments.length)%DATA.moments.length;render();}
function play(){
  if(timer){clearInterval(timer);timer=null;$('#playbtn').textContent='Play';return;}
  $('#playbtn').textContent='Pause';
  timer=setInterval(()=>step(1),1600);
}
function launch(){$('#landing').style.display='none';$('#console').style.display='block';buildTimeline();render();window.scrollTo(0,0);}
function ask(){$('#answer').style.display='block';}

function buildTimeline(){
  const e=$('#energyrow'), r=$('#reasonrow');
  e.innerHTML='';r.innerHTML='';
  DATA.moments.forEach((m,k)=>{
    const te=document.createElement('div');te.className='tick'+(m.energy_alarm?' on':'');te.title='t='+m.t;
    te.onclick=()=>{i=k;render();};
    e.appendChild(te);
    const tr=document.createElement('div');tr.className='tick r-'+m.policy;tr.title='t='+m.t+' '+m.policy;
    tr.onclick=()=>{i=k;render();};
    r.appendChild(tr);
  });
  $('#tlsummary').innerHTML=DATA.summary.energy_alarms+' signal alarms reduced to '+DATA.summary.escalations+' items for review';
  // inbox
  const ib=$('#inbox');
  if(DATA.inbox.length){ib.innerHTML=DATA.inbox.map(x=>`<div class="item esc"><b>${x.title}</b><br>${x.text}</div>`).join('');}
  else{ib.innerHTML=`<div class="item calm"><b>No items need review</b><br>${DATA.summary.suppressed} routine movements were handled automatically.</div>`;}
}
"""


def _head(meta: dict[str, Any]) -> str:
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        f"<title>{meta.get('title','RF-Gemma')}</title><style>" + _CSS + "</style></head>"
    )


def render_demo_site(data: dict[str, Any], out_html: str | Path) -> Path:
    out_html = Path(out_html)
    ensure_dir(out_html.parent)
    meta = data.get("meta", {})
    body = f"""
<body>
<div class="wrap">

  <!-- landing -->
  <section id="landing">
    <div class="hero">
      <div class="eyebrow">Wi-Fi sensing, on device</div>
      <h1>RF-Gemma Body Reasoner</h1>
      <p class="lead">Private, camera-free activity monitoring. The system reads ambient Wi-Fi channel
      measurements, extracts motion physics from the signal, and uses a local Gemma 4 model to describe
      what is happening and decide when a person should be notified.</p>
      <button class="cta" onclick="launch()">Launch demo</button>
      <div class="feats">
        <div class="feat"><h3>Private by design</h3><p>No cameras and no images of people. The system works only from Wi-Fi channel data.</p></div>
        <div class="feat"><h3>Fewer false alarms</h3><p>A reasoning layer handles routine movement automatically and surfaces only what needs review.</p></div>
        <div class="feat"><h3>Explainable</h3><p>Every decision cites the specific signal evidence it was based on, with keypoints available for audit.</p></div>
      </div>
    </div>
    <p class="footnote">Research demonstration on the MM-Fi dataset ({meta.get('split','subject-disjoint split')}).
    Model: {meta.get('model','Gemma 4 12B')} running locally. Ground-truth keypoints are used only for verification
    and are never provided to the model. Flagged items are hypotheses for human review, not automated actions.</p>
  </section>

  <!-- console -->
  <section id="console">
    <div class="topbar">
      <span class="brand">RF-Gemma</span>
      <span class="small">Zone: Room A</span>
      <span id="status" class="pill ok" style="margin-left:auto">All clear</span>
      <span class="small">Camera-free, Wi-Fi only</span>
    </div>

    <div class="grid">
      <div class="card zones">
        <h3>Zones</h3>
        <div class="active"><span>Room A</span><span class="mini" style="background:var(--ok-bg);color:var(--ok)">live</span></div>
        <div><span>Room B</span><span class="mini" style="background:var(--warn-bg);color:var(--warn)">log</span></div>
        <div><span>Rehab 1</span><span class="mini" style="background:var(--surface-2);color:var(--muted)">idle</span></div>
        <div><span>Hallway</span><span class="mini" style="background:var(--surface-2);color:var(--muted)">idle</span></div>
      </div>

      <div class="chain">
        <div class="small" id="momentlabel">Event 1</div>
        <div class="row2">
          <div class="card">
            <h3>1. Wi-Fi signal (input)</h3>
            <img id="strip" class="strip" alt="Wi-Fi channel motion strip"/>
            <p class="small" style="margin:8px 0 0">Motion over time, left to right. This is the only sensory input.</p>
          </div>
          <div class="card">
            <h3>2. Signal physics</h3>
            <div id="physics" class="pchips"></div>
            <p class="small" style="margin:10px 0 0">Measured from Wi-Fi amplitude and phase. No labels.</p>
          </div>
        </div>
        <div class="arrow">&#8595;</div>
        <div class="card assess">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">
            <h3 style="margin:0">3. Gemma 4 assessment</h3>
            <span id="mode" class="small" style="border:1px solid var(--border);border-radius:10px;padding:1px 8px"></span>
            <span id="policy" class="policy pill ok"></span>
          </div>
          <div id="situation" class="desc"></div>
          <div style="display:grid;grid-template-columns:1fr;gap:2px">
            <div class="small" style="margin-top:8px;color:var(--muted)">Signal evidence used</div>
            <ul id="evidence" class="kv"></ul>
          </div>
        </div>
      </div>

      <div class="chain">
        <div class="card">
          <h3>Body keypoints (audit)</h3>
          <div id="kpwrap"></div>
          <p class="small" style="margin:8px 0 0">Verification only. Never sent to the model. Shown as points; joint order is undocumented in the dataset.</p>
        </div>
        <div class="card">
          <h3>Ask</h3>
          <input class="askbox" value="Why this decision?" readonly/>
          <button class="askbtn" onclick="ask()">Explain</button>
          <div id="answer" class="answer">The decision follows the cited signal evidence above. Routine movement is handled without an alert; only atypical, unstable motion is flagged for a person to review.</div>
        </div>
      </div>
    </div>

    <div class="bottom">
      <div class="card">
        <h3>Alert timeline</h3>
        <div class="controls">
          <button id="playbtn" class="play" onclick="play()">Play</button>
          <button onclick="step(-1)">Previous</button>
          <button onclick="step(1)">Next</button>
          <span class="small" style="margin-left:auto">Select any point to inspect that moment</span>
        </div>
        <div class="tl-row"><span class="lab">Signal alarm</span><div id="energyrow" class="ticks"></div></div>
        <div class="tl-row"><span class="lab">Reasoned</span><div id="reasonrow" class="ticks"></div></div>
        <div class="legend"><span id="tlsummary"></span>. <b style="color:var(--ok)">Green</b> routine, <b style="color:var(--warn)">amber</b> logged, <b style="color:var(--esc)">red</b> flagged for review.</div>
      </div>
      <div class="card inbox">
        <h3>Review queue</h3>
        <div id="inbox"></div>
      </div>
    </div>

    <p class="footnote">This session is a real replay: signal strips, physics, and assessments were produced by the
    running system on held-out data, then embedded here so the flow is reproducible offline. Wi-Fi activity sensing
    is coarse and this demonstration covers daily and rehabilitation movements only. It is not a medical device.</p>
  </section>

</div>
<script>const DATA={json.dumps(data)};</script>
<script>{_JS}</script>
</body></html>"""
    out_html.write_text(_head(meta) + body, encoding="utf-8")
    return out_html
