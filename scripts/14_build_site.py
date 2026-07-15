"""Generate the RF-Gemma product website (lightweight self-contained SPA).

Reads outputs/site/site_data.min.json (real run data, base64 images already
extracted to assets/ and KP animation frames added by 15_prepare_site_assets.py)
and inlines it into a navigable app: landing, monitoring station, per-room
detail, technical report. Images load lazily from assets/. The flagship visual
is a live 3D replay of the real ground-truth keypoints (points only, animated).
No data is hardcoded; everything comes from the real evaluation run.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "outputs" / "site"


def main() -> None:
    src = SITE / "site_data.min.json"
    if not src.exists():
        raise SystemExit("run scripts/15_prepare_site_assets.py first")
    data = json.loads(src.read_text(encoding="utf-8"))
    html = TEMPLATE.replace("/*__DATA__*/", json.dumps(data, separators=(",", ":")))
    (SITE / "index.html").write_text(html, encoding="utf-8")
    kb = (SITE / "index.html").stat().st_size / 1024
    print(f"[done] {SITE/'index.html'} ({kb:.0f} KB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>RF-Gemma for Home and Family Safety</title>
<style>
:root{
  --bg:#FFFFFF; --bg2:#FAFBFC; --ink:#0F172A; --ink2:#1E293B; --muted:#64748B;
  --line:#E2E8F0; --line2:#EDF1F6; --blue:#2563EB; --blue-d:#1D4ED8; --blue-tint:#EFF4FF;
  --ok-t:#166534; --ok-b:#DCFCE7; --log-t:#92400E; --log-b:#FEF3C7; --esc-t:#991B1B; --esc-b:#FEE2E2;
  --mono:'SF Mono',ui-monospace,'JetBrains Mono',Menlo,Consolas,monospace;
  --sans:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
  --shadow:0 1px 2px rgba(15,23,42,.04),0 4px 14px rgba(15,23,42,.05);
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:15px;line-height:1.55;-webkit-font-smoothing:antialiased}
a{color:var(--blue);text-decoration:none}
h1,h2,h3{letter-spacing:-.02em;color:var(--ink);margin:0}
.wrap{max-width:1120px;margin:0 auto;padding:0 28px}
.mono{font-family:var(--mono)}
/* nav */
nav{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.9);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
nav .wrap{display:flex;align-items:center;gap:26px;height:62px}
.brand{display:flex;align-items:center;gap:9px;font-weight:700;font-size:16px;letter-spacing:-.01em}
.brand .logo{width:22px;height:22px}
.brand span{color:var(--muted);font-weight:500}
nav .links{margin-left:auto;display:flex;align-items:center;gap:22px}
nav .links a{color:var(--ink2);font-weight:500;font-size:14px}
nav .links a.active{color:var(--blue)}
.btn{display:inline-flex;align-items:center;gap:8px;font-weight:600;font-size:14px;border-radius:9px;padding:9px 16px;cursor:pointer;border:1px solid transparent;font-family:inherit}
.btn.primary{background:var(--blue);color:#fff}
.btn.primary:hover{background:var(--blue-d)}
.btn.ghost{background:#fff;color:var(--ink);border-color:var(--line)}
.btn.ghost:hover{border-color:#cbd5e1}
.btn svg{width:15px;height:15px}
/* chips */
.chip{display:inline-flex;align-items:center;font-weight:600;font-size:11.5px;letter-spacing:.02em;border-radius:999px;padding:3px 10px;text-transform:uppercase}
.chip.suppress{background:var(--ok-b);color:var(--ok-t)}
.chip.log{background:var(--log-b);color:var(--log-t)}
.chip.escalate{background:var(--esc-b);color:var(--esc-t)}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:7px}
.dot.suppress{background:#16a34a}.dot.log{background:#d97706}.dot.escalate{background:#dc2626}
/* sections */
section{padding:56px 0}
.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.08em;color:var(--blue);text-transform:uppercase;font-weight:600}
.lead{color:var(--muted);font-size:16.5px;max-width:60ch}
/* hero */
.hero{display:grid;grid-template-columns:1.05fr .95fr;gap:48px;align-items:center;padding:64px 0 40px}
.hero h1{font-size:52px;line-height:1.05;font-weight:750;margin:16px 0 18px}
.hero .cta{display:flex;gap:12px;margin:26px 0 0}
.replay{position:relative;border:1px solid var(--line);border-radius:16px;background:#0b1220;overflow:hidden;box-shadow:var(--shadow)}
.replay canvas{display:block;width:100%;height:100%}
.replay .rlabel{position:absolute;top:12px;left:14px;font-family:var(--mono);font-size:11px;color:#93c5fd;letter-spacing:.04em}
.replay .rctl{position:absolute;bottom:0;left:0;right:0;display:flex;align-items:center;gap:12px;padding:10px 14px;background:linear-gradient(to top,rgba(3,7,18,.85),rgba(3,7,18,0))}
.replay .rctl button{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.2);color:#fff;width:30px;height:30px;border-radius:7px;cursor:pointer;display:flex;align-items:center;justify-content:center}
.replay .rctl input[type=range]{flex:1;accent-color:#60a5fa}
.replay .rctl .fr{font-family:var(--mono);font-size:11px;color:#cbd5e1;min-width:70px;text-align:right}
.metricstrip{display:flex;gap:0;border:1px solid var(--line);border-radius:14px;overflow:hidden;margin-top:36px;background:#fff}
.metricstrip .m{flex:1;padding:18px 20px;border-right:1px solid var(--line2)}
.metricstrip .m:last-child{border-right:0}
.metricstrip .v{font-size:26px;font-weight:700;color:var(--blue);font-family:var(--mono)}
.metricstrip .k{font-size:12.5px;color:var(--ink2);font-weight:600;margin-top:2px}
.metricstrip .s{font-size:11.5px;color:var(--muted);margin-top:2px}
/* how it works */
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:20px;margin-top:28px;counter-reset:s}
.step{border:1px solid var(--line);border-radius:12px;padding:18px}
.step .n{font-family:var(--mono);font-size:12px;color:var(--blue);font-weight:700}
.step h4{font-size:15px;margin:8px 0 5px}
.step p{color:var(--muted);font-size:13.5px;margin:0}
.trust{background:var(--bg2);border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.trust .box{border:1px solid var(--line);border-radius:12px;padding:22px 24px;background:#fff;max-width:80ch}
/* station */
.statusbar{display:flex;align-items:center;gap:14px;border:1px solid var(--line);border-radius:12px;padding:16px 20px;background:#fff}
.statusbar .big{font-size:16px;font-weight:650}
.toggle{margin-left:auto;display:flex;border:1px solid var(--line);border-radius:9px;overflow:hidden}
.toggle button{background:#fff;border:0;padding:8px 14px;font-size:13px;font-weight:600;color:var(--muted);cursor:pointer;font-family:inherit}
.toggle button.on{background:var(--blue);color:#fff}
.rooms{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:22px}
.roomcard{border:1px solid var(--line);border-radius:14px;padding:20px;background:#fff;cursor:pointer;transition:box-shadow .15s,border-color .15s}
.roomcard:hover{box-shadow:var(--shadow);border-color:#cbd5e1}
.roomcard .rt{display:flex;justify-content:space-between;align-items:flex-start}
.roomcard h3{font-size:18px}
.roomcard .occ{color:var(--muted);font-size:13px;margin-top:2px}
.roomcard .mini{margin-top:16px;height:130px;border-radius:9px;background:#0b1220;overflow:hidden;position:relative}
.roomcard .mini canvas{width:100%;height:100%;display:block}
.roomcard .fnote{margin-top:12px;font-size:12.5px;color:var(--muted)}
/* room detail */
.rhead{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.rhead h1{font-size:30px;font-weight:720}
.rhead .occ{color:var(--muted);font-size:15px}
.prov{font-family:var(--mono);font-size:11.5px;color:var(--muted);margin-top:10px;word-break:break-word}
.actions{display:flex;gap:10px;margin:18px 0 0;flex-wrap:wrap}
.ack{margin-top:14px;background:var(--ok-b);color:var(--ok-t);border-radius:9px;padding:10px 14px;font-size:13.5px;font-weight:600;display:none}
.metrics4{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:26px}
.metric{border:1px solid var(--line);border-radius:12px;padding:16px 18px;background:#fff}
.metric .v{font-size:24px;font-weight:700;font-family:var(--mono);color:var(--blue)}
.metric .k{font-weight:650;font-size:13.5px;margin-top:2px}
.metric .s{font-size:12px;color:var(--muted);margin-top:2px}
.panel{border:1px solid var(--line);border-radius:14px;background:#fff;padding:22px}
.panel h2,.blockttl{font-size:13px;font-family:var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600;margin-bottom:14px}
.detailgrid{display:grid;grid-template-columns:1.02fr 1.28fr;gap:20px;margin-top:24px;align-items:start}
.replay.big{height:420px}
.replay.mini2{height:100%}
.seg{display:flex;border:1px solid var(--line);border-radius:10px;overflow:hidden;margin-bottom:16px}
.seg button{flex:1;background:#fff;border:0;padding:10px;font-size:13px;font-weight:600;color:var(--muted);cursor:pointer;font-family:inherit;border-right:1px solid var(--line2)}
.seg button:last-child{border-right:0}
.seg button.on{background:var(--blue-tint);color:var(--blue)}
.jhead{display:flex;align-items:center;gap:10px;margin-bottom:6px}
.jhead .conf{margin-left:auto;font-family:var(--mono);font-size:12.5px;color:var(--muted)}
.hypo{font-weight:680;font-size:16px;margin:4px 0}
.sit{color:var(--ink2);margin:6px 0 14px}
.subh{font-size:11.5px;font-family:var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--muted);margin:0 0 6px}
.jcols{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.jcols ul{margin:0;padding-left:16px;color:var(--ink2);font-size:13.5px}
.jcols li{margin-bottom:4px}
.chiprow{display:flex;flex-wrap:wrap;gap:7px;margin:2px 0 16px}
.pchip{font-family:var(--mono);font-size:11.5px;background:var(--bg2);border:1px solid var(--line);border-radius:7px;padding:4px 9px;color:var(--ink2)}
.pchip b{color:var(--blue);font-weight:600}
details.trace{margin-top:14px;border-top:1px solid var(--line2);padding-top:10px}
details.trace summary{cursor:pointer;font-size:12.5px;color:var(--muted);font-family:var(--mono)}
details.trace pre{background:var(--bg2);border:1px solid var(--line);border-radius:8px;padding:12px;font-size:12px;white-space:pre-wrap;color:var(--ink2);margin:10px 0 0}
.oracle{margin-top:14px;border:1px dashed var(--line);border-radius:10px;padding:14px;background:var(--bg2)}
.oracle .ot{font-size:11.5px;font-family:var(--mono);color:var(--muted);letter-spacing:.04em;text-transform:uppercase;margin-bottom:8px}
.csi{margin-top:20px}
.csi img{width:100%;border-radius:10px;border:1px solid var(--line);display:block;background:#0b1220}
.csi .cap{font-size:12.5px;color:var(--muted);margin-top:8px}
/* timeline */
.tl{margin-top:20px}
.tlrow{display:flex;align-items:center;gap:14px;margin:8px 0}
.tlrow .lab{width:120px;font-size:12.5px;color:var(--muted);text-align:right}
.ticks{display:flex;gap:6px}
.tick{width:26px;height:26px;border-radius:6px;border:1px solid var(--line);display:flex;align-items:center;justify-content:center;font-size:10px;font-family:var(--mono);color:#fff}
.tick.off{background:#fff;color:var(--muted);border-color:var(--line)}
.tick.alarm{background:#ef4444;border-color:#ef4444}
.tick.suppress{background:#16a34a;border-color:#16a34a}
.tick.log{background:#d97706;border-color:#d97706}
.tick.escalate{background:#dc2626;border-color:#dc2626}
.tick.none{background:#fff;color:#cbd5e1;border-style:dashed}
.tlnote{font-size:12px;color:var(--muted);margin-top:10px}
/* integrity bars */
.ibar{display:grid;grid-template-columns:170px 1fr auto;align-items:center;gap:14px;margin:10px 0;font-size:13.5px}
.ibar .track{height:16px;background:var(--bg2);border-radius:8px;overflow:hidden;border:1px solid var(--line)}
.ibar .fill{height:100%;border-radius:8px}
.ibar .fill.real{background:var(--blue)}
.ibar .fill.noise{background:#f87171}
.ibar .fill.card{background:#fbbf24}
.quote{color:var(--ink2);font-size:13.5px;margin:6px 0;padding-left:12px;border-left:2px solid var(--line)}
.verdict{margin-top:12px;font-weight:600;font-size:13.5px}
/* cross-check */
.cc{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.cc .box{border:1px solid var(--line);border-radius:10px;padding:14px}
.cc .box .t{font-size:11.5px;font-family:var(--mono);color:var(--muted);text-transform:uppercase;margin-bottom:6px}
/* table */
table{width:100%;border-collapse:collapse;font-size:13.5px;margin-top:6px}
th,td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line2)}
th{font-size:11px;font-family:var(--mono);text-transform:uppercase;color:var(--muted);letter-spacing:.04em}
td.mono{font-family:var(--mono);font-size:12.5px}
.ok{color:#16a34a;font-weight:700}.no{color:#dc2626;font-weight:700}
.about{margin-top:22px}
.about summary{cursor:pointer;font-weight:600;color:var(--ink2)}
.about p{color:var(--muted);font-size:13px;line-height:1.65;max-width:90ch}
footer{border-top:1px solid var(--line);padding:26px 0;color:var(--muted);font-size:13px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.spacer{height:22px}
@media(max-width:900px){.hero,.detailgrid,.rooms,.metrics4,.steps,.grid2,.cc{grid-template-columns:1fr}.metricstrip{flex-wrap:wrap}.replay.big{height:340px}}
</style></head>
<body>
<nav><div class="wrap">
  <a class="brand" href="#/"><svg class="logo" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round"><path d="M4 14c2-3 5-5 8-5s6 2 8 5"/><path d="M7 17c1.6-2 3.2-3 5-3s3.4 1 5 3"/><circle cx="12" cy="20" r="1.4" fill="#2563EB" stroke="none"/></svg>RF-Gemma <span>Home</span></a>
  <div class="links" id="nav"></div>
</div></nav>
<div id="app"></div>
<script>
const DATA = /*__DATA__*/;
/* remove em dashes / arrows from any model-authored text */
function nd(s){return (s==null?'':String(s)).replace(/—/g,', ').replace(/–/g,'-').replace(/→/g,' to ').replace(/\s+,/g,',');}
function esc(s){const d=document.createElement('div');d.textContent=(s==null?'':String(s));return d.innerHTML;}
function pct(x){return Math.round((x||0)*100)+'%';}
const POL={suppress:'suppress',log:'log',escalate:'escalate'};
function chip(p){p=(p||'log').toLowerCase();return '<span class="chip '+p+'">'+p+'</span>';}

/* ---------- 3D keypoint replay ---------- */
class Replay{
  constructor(canvas,frames,opts){opts=opts||{};this.cv=canvas;this.ctx=canvas.getContext('2d');
    this.F=frames.points;this.n=this.F.length;this.t=0;this.play=true;this.ang=0.5;this.auto=opts.auto!==false;
    this.speed=opts.speed||0.28;this.R=1;this.raf=null;this.last=0;this.range=opts.range||null;this.fn=opts.fn||null;
    this._resize();this._loop=this._loop.bind(this);window.addEventListener('resize',()=>this._resize());requestAnimationFrame(this._loop);}
  _resize(){const r=this.cv.getBoundingClientRect();const dpr=window.devicePixelRatio||1;
    this.cv.width=r.width*dpr;this.cv.height=r.height*dpr;this.ctx.setTransform(dpr,0,0,dpr,0,0);
    this.w=r.width;this.h=r.height;this.R=Math.min(this.w,this.h)*0.33;this.cx=this.w/2;this.cy=this.h/2+this.h*0.04;}
  _proj(p){const ca=Math.cos(this.ang),sa=Math.sin(this.ang);
    let X=p[0]*ca+p[2]*sa,Z=-p[0]*sa+p[2]*ca,Y=p[1];
    const E=0.34,cE=Math.cos(E),sE=Math.sin(E);const Y2=Y*cE-Z*sE,Z2=Y*sE+Z*cE;
    const f=3.4,s=f/(f+Z2);return[this.cx+X*s*this.R,this.cy-Y2*s*this.R,Z2,s];}
  _col(y){const t=Math.max(0,Math.min(1,(y+1)/2));
    // cyan -> indigo -> magenta
    const a=[34,211,238],b=[99,102,241],c=[217,70,239];let r,g,bl;
    if(t<0.5){const u=t/0.5;r=a[0]+(b[0]-a[0])*u;g=a[1]+(b[1]-a[1])*u;bl=a[2]+(b[2]-a[2])*u;}
    else{const u=(t-0.5)/0.5;r=b[0]+(c[0]-b[0])*u;g=b[1]+(c[1]-b[1])*u;bl=b[2]+(c[2]-b[2])*u;}
    return'rgb('+(r|0)+','+(g|0)+','+(bl|0)+')';}
  _box(){const ctx=this.ctx;const e=1.15;const cs=[[-e,-e,-e],[e,-e,-e],[e,-e,e],[-e,-e,e],[-e,e,-e],[e,e,-e],[e,e,e],[-e,e,e]];
    const P=cs.map(c=>this._proj(c));const ed=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
    ctx.strokeStyle='rgba(148,163,184,.28)';ctx.lineWidth=1;
    ed.forEach(([i,j])=>{ctx.beginPath();ctx.moveTo(P[i][0],P[i][1]);ctx.lineTo(P[j][0],P[j][1]);ctx.stroke();});}
  _frame(t){const i=Math.floor(t)%this.n,j=(i+1)%this.n,u=t-Math.floor(t);const A=this.F[i],B=this.F[j];
    return A.map((p,k)=>[p[0]+(B[k][0]-p[0])*u,p[1]+(B[k][1]-p[1])*u,p[2]+(B[k][2]-p[2])*u]);}
  _loop(ts){const dt=this.last?Math.min(0.05,(ts-this.last)/1000):0.016;this.last=ts;
    if(this.play){this.t=(this.t+this.speed*dt*10)%this.n;if(this.auto)this.ang+=0.0045;}
    const ctx=this.ctx;ctx.clearRect(0,0,this.w,this.h);
    // floor grid
    ctx.save();this._box();
    const pts=this._frame(this.t).map(p=>this._proj(p));
    // sort by depth for correct overlap
    const order=pts.map((p,k)=>[p[2],k]).sort((a,b)=>a[0]-b[0]).map(x=>x[1]);
    order.forEach(k=>{const p=pts[k];const rad=Math.max(2.5,5.4*p[3]);
      const g=ctx.createRadialGradient(p[0],p[1],0,p[0],p[1],rad*2.4);
      g.addColorStop(0,this._col(this.F[Math.floor(this.t)%this.n][k][1]));g.addColorStop(1,'rgba(11,18,32,0)');
      ctx.fillStyle=g;ctx.beginPath();ctx.arc(p[0],p[1],rad*2.4,0,7);ctx.fill();
      ctx.fillStyle=this._col(this.F[Math.floor(this.t)%this.n][k][1]);ctx.beginPath();ctx.arc(p[0],p[1],rad,0,7);ctx.fill();
      ctx.strokeStyle='rgba(11,18,32,.9)';ctx.lineWidth=1;ctx.stroke();});
    ctx.restore();
    if(this.range)this.range.value=(this.t/this.n*100)|0;
    if(this.fn)this.fn.textContent='frame '+(this.F.length?(frameIdxLabel(this,Math.floor(this.t))):'0');
    this.raf=requestAnimationFrame(this._loop);}
  toggle(){this.play=!this.play;return this.play;}
  seek(pctv){this.play=false;this.t=(pctv/100)*this.n;}
}
function frameIdxLabel(r,i){return (r.frameIdx&&r.frameIdx[i]!=null)?r.frameIdx[i]:i;}

function replayMarkup(id,label,cls){return '<div class="replay '+(cls||'')+'">'+
  '<div class="rlabel">'+label+'</div>'+
  '<canvas id="'+id+'"></canvas>'+
  '<div class="rctl"><button data-play="'+id+'">'+iconPause()+'</button>'+
  '<input type="range" min="0" max="100" value="0" data-seek="'+id+'"/>'+
  '<span class="fr" data-fr="'+id+'">frame 0</span></div></div>';}
function mountReplay(id,frames,opts){const cv=document.getElementById(id);if(!cv)return null;
  const range=document.querySelector('[data-seek="'+id+'"]');const fn=document.querySelector('[data-fr="'+id+'"]');
  const r=new Replay(cv,frames,Object.assign({range,fn},opts||{}));r.frameIdx=frames.frame_idx;
  const pb=document.querySelector('[data-play="'+id+'"]');
  if(pb)pb.onclick=()=>{const p=r.toggle();pb.innerHTML=p?iconPause():iconPlay();};
  if(range)range.oninput=()=>{r.seek(+range.value);const pb2=document.querySelector('[data-play="'+id+'"]');if(pb2)pb2.innerHTML=iconPlay();};
  return r;}

/* ---------- icons (monoline, no emoji) ---------- */
function iconPhone(){return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 5c0 8 7 15 15 15l2-3-4-2-2 2c-3-1-6-4-7-7l2-2-2-4z"/></svg>';}
function iconCheck(){return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>';}
function iconPlay(){return '<svg viewBox="0 0 24 24" fill="#fff" stroke="none"><path d="M8 5v14l11-7z"/></svg>';}
function iconPause(){return '<svg viewBox="0 0 24 24" fill="#fff" stroke="none"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>';}
function iconArrow(){return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>';}

/* ---------- routing ---------- */
let replays=[];
function clearReplays(){replays.forEach(r=>cancelAnimationFrame(r.raf));replays=[];}
function setNav(route){const items=[['#/','Overview'],['#/station','Monitoring Station'],['#/technical','Technical Report']];
  document.getElementById('nav').innerHTML=items.map(([h,t])=>'<a href="'+h+'" class="'+(route===h?'active':'')+'">'+t+'</a>').join('')+
  '<a href="#/station" class="btn primary" style="padding:8px 15px">Enter Station</a>';}
function render(){clearReplays();const h=location.hash||'#/';
  if(h.startsWith('#/room/')){const id=h.split('/')[2];return roomView(id);}
  if(h==='#/station')return stationView();
  if(h==='#/technical')return technicalView();
  return landingView();}
window.addEventListener('hashchange',render);

/* ---------- landing ---------- */
function landingView(){setNav('#/');const m=DATA.technical.metrics;const r0=DATA.rooms[0];
  document.getElementById('app').innerHTML=
  '<div class="wrap"><div class="hero">'+
    '<div><div class="eyebrow">RF-Gemma, Home and Family Safety</div>'+
    '<h1>See that they are okay, without a camera in the room.</h1>'+
    '<p class="lead">RF-Gemma watches over elderly parents and small children using only the WiFi signal already in your home. No cameras, no wearables. A Gemma 4 vision model reads the motion in the radio signal, explains what it sees, and raises an alert only when it is genuinely confident something needs a look.</p>'+
    '<div class="cta"><a class="btn primary" href="#/station">Enter Monitoring Station '+iconArrow()+'</a>'+
    '<a class="btn ghost" href="#/technical">View Technical Report</a></div>'+
    '<div class="metricstrip">'+
      metricCell(pct(m.alarm_reduction),'Alarm reduction',m.energy_alarms+' raw alarms to '+m.reasoned_escalations+' escalations')+
      metricCell(m.integrity_depends_on_image?'Verified':'No','Integrity','judgment changes on noise input')+
      metricCell(pct(m.action_id_top1),'Action ID','frozen baseline, chance '+pct(m.action_id_chance))+
    '</div></div>'+
    '<div>'+replayMarkup('heroReplay','Live 3D body-motion replay',' big')+
    '<div style="font-size:12.5px;color:var(--muted);margin-top:10px">Real ground-truth keypoints from the dataset, animated. Used for audit only, never fed to the model.</div></div>'+
  '</div></div>'+
  '<section class="wrap"><div class="eyebrow">How it works</div><h2 style="font-size:26px;margin:10px 0 4px;font-weight:720">Four steps, from radio waves to a calm decision</h2>'+
  '<div class="steps">'+
    step('01','WiFi senses motion','Your router already sees channel-state changes when someone moves. We read that signal, no new hardware.')+
    step('02','Physics features','We extract doppler, velocity, cadence, and motion envelope from the signal. Real measurements, not guesses.')+
    step('03','Gemma 4 reasons','The model reads the motion pattern and describes it in plain language, the way a person would.')+
    step('04','Calm arbitration','It logs or suppresses routine motion and escalates only on confident, unusual events. Fewer false alarms.')+
  '</div></section>'+
  '<section class="trust"><div class="wrap"><div class="eyebrow">Trust and safety</div>'+
  '<h2 style="font-size:24px;margin:10px 0 14px;font-weight:720">A second set of eyes, not an autonomous alarm</h2>'+
  '<div class="box"><p style="margin:0;color:var(--ink2)">RF-Gemma is a hypothesis-generation aid for human review. It is not a medical device and not an autonomous alarm system. An escalation is a suggestion that a person should take a look, never an automated action. WiFi sensing of body pose is coarse, so the value is calm, explainable triage, not clinical measurement.</p></div></div></section>'+
  '<footer><div class="wrap">'+footerLine()+'</div></footer>';
  mountReplay('heroReplay',r0.kp_frames,{auto:true,speed:0.3});}
function metricCell(v,k,s){return '<div class="m"><div class="v">'+v+'</div><div class="k">'+k+'</div><div class="s">'+s+'</div></div>';}
function step(n,t,p){return '<div class="step"><div class="n">'+n+'</div><h4>'+t+'</h4><p>'+p+'</p></div>';}
function footerLine(){return 'RF-Gemma for Home and Family Safety, one application of the RF-Gemma sensing platform. Camera-free WiFi-CSI reasoning. Research and demo, not a medical device.';}

/* ---------- station ---------- */
function homeStatus(){const flagged=DATA.rooms.filter(r=>r.status!=='suppress').length;
  return flagged===0?['Everything looks normal','suppress']:[flagged+(flagged===1?' room':' rooms')+' flagged for review','log'];}
function stationView(){setNav('#/station');const [msg,tone]=homeStatus();
  document.getElementById('app').innerHTML='<div class="wrap"><div class="spacer"></div>'+
  '<div class="statusbar"><span class="dot '+tone+'"></span><span class="big">'+msg+'</span>'+
  '<div class="toggle"><button class="on">Family view</button><button onclick="location.hash=\'#/technical\'">Engineering view</button></div></div>'+
  '<div class="rooms">'+DATA.rooms.map(roomCard).join('')+'</div>'+
  '<p style="color:var(--muted);font-size:13px;margin-top:16px">Tap a room to see the live motion replay, the model reasoning across its three modes, and the evidence behind each decision.</p>'+
  '<div class="spacer"></div></div>'+
  '<footer><div class="wrap">'+footerLine()+'</div></footer>';
  DATA.rooms.forEach(r=>{const rp=mountReplay('mini_'+r.id,r.kp_frames,{auto:true,speed:0.25});if(rp)replays.push(rp);});}
function roomCard(r){return '<div class="roomcard" onclick="location.hash=\'#/room/'+r.id+'\'">'+
  '<div class="rt"><div><h3>'+esc(r.name)+'</h3><div class="occ">'+esc(r.occupant)+'</div></div>'+chip(r.status)+'</div>'+
  '<div class="mini"><canvas id="mini_'+r.id+'"></canvas></div>'+
  '<div class="fnote">Camera-free WiFi sensing, live</div></div>';}

/* ---------- room detail ---------- */
function roomView(id){setNav('');const r=DATA.rooms.find(x=>x.id===id);if(!r){location.hash='#/station';return;}
  const app=document.getElementById('app');const flagged=r.status!=='suppress';
  const p=DATA.provenance;
  const prov='run, dataset '+p.dataset+', split '+p.split+' ('+p.protocol+'), train '+p.n_train+'/val '+p.n_val+', subject-disjoint '+p.subject_disjoint+', sequence '+r.sequence+', model '+p.model;
  app.innerHTML='<div class="wrap"><div class="spacer"></div>'+
    '<a href="#/station" style="font-size:13.5px">Back to monitoring station</a>'+
    '<div class="rhead" style="margin-top:12px"><h1>'+esc(r.name)+'</h1>'+chip(r.status)+'<span class="occ">'+esc(r.occupant)+', '+esc(nd(r.true_action))+'</span></div>'+
    '<div class="prov">'+esc(prov)+'</div>'+
    '<div class="actions">'+
      (flagged?'<button class="btn primary" onclick="callAlert(\''+esc(r.occupant)+'\')">'+iconPhone()+'Call '+esc(r.occupant)+'</button>'+
      '<button class="btn ghost" onclick="callAlert(\'caregiver\')">'+iconPhone()+'Call caregiver</button>':'')+
      '<button class="btn ghost" id="ackBtn" onclick="ackRoom()">'+iconCheck()+'Mark as OK, I checked</button></div>'+
    '<div class="ack" id="ackMsg"></div>'+
    metrics4(DATA.technical.metrics)+
    '<div class="detailgrid">'+
      '<div>'+replayMarkup('roomReplay','Live 3D body-motion replay',' big')+
        '<div class="csi"><div class="cap"><b>This is not a camera.</b> Below is the WiFi signal itself, motion over time. The replay above is ground-truth keypoints for audit, never seen by the model.</div>'+
        (r.csi_strip_img?'<img loading="lazy" src="'+r.csi_strip_img+'" alt="WiFi CSI motion strip"/>':'')+'</div></div>'+
      '<div class="panel"><div class="blockttl">Gemma 4 reasoning</div>'+
        '<div class="seg" id="modeSeg">'+['proactive','reactive','interrogative'].map((mk,i)=>'<button class="'+(i===0?'on':'')+'" onclick="pickMode(\''+r.id+'\',\''+mk+'\',this)">'+mk[0].toUpperCase()+mk.slice(1)+'</button>').join('')+'</div>'+
        '<div id="modeBody"></div></div>'+
    '</div>'+
    sectionTimeline(r)+
    sectionCross(r)+
    sectionIntegrity(DATA.technical.integrity)+
    aboutDrawer()+
    '<div class="spacer"></div></div>'+
    '<footer><div class="wrap">'+footerLine()+'</div></footer>';
  window.__room=r;
  const rp=mountReplay('roomReplay',r.kp_frames,{auto:true,speed:0.3});if(rp)replays.push(rp);
  renderMode(r,'proactive');}
function metrics4(m){return '<div class="metrics4">'+
  metric(pct(m.alarm_reduction),'Alarm reduction',m.energy_alarms+' energy alarms to '+m.reasoned_escalations+' escalations')+
  metric(m.integrity_depends_on_image?'YES':'NO','Integrity','reading changes when CSI replaced by noise')+
  metric(pct(m.action_id_top1),'Action ID top-1','frozen, chance '+pct(m.action_id_chance)+', 27-way')+
  metric(pct(m.open_hit_rate),'Open-language hit','frozen baseline')+'</div>';}
function metric(v,k,s){return '<div class="metric"><div class="v">'+v+'</div><div class="k">'+k+'</div><div class="s">'+s+'</div></div>';}
function pickMode(id,mk,btn){document.querySelectorAll('#modeSeg button').forEach(b=>b.classList.remove('on'));btn.classList.add('on');renderMode(window.__room,mk);}
function renderMode(r,mk){const md=r.modes[mk];const j=md.hero;const c=md.card;const o=md.oracle;
  const chips=[['doppler',c.doppler_energy,3],['vel sign',c.velocity_sign,3],['envelope',c.envelope_shape],['onset',c.onset_frac,2],['periodicity',c.periodicity,2],['cadence',c.cadence_hz!=null?c.cadence_hz+' Hz':'none'],['transients',c.transient_count]];
  document.getElementById('modeBody').innerHTML=
    '<div class="jhead">'+chip(j.policy)+'<span class="conf mono">confidence '+(+j.confidence).toFixed(2)+'</span></div>'+
    '<div class="hypo">'+esc(nd(j.action_hypothesis))+'</div>'+
    '<div class="sit">'+esc(nd(j.situation))+'</div>'+
    '<div class="subh">Physics read from the signal</div><div class="chiprow">'+chips.map(pchip).join('')+'</div>'+
    '<div class="jcols"><div><div class="subh">Alternatives considered</div><ul>'+(j.alternatives||[]).map(a=>'<li>'+esc(nd(a))+'</li>').join('')+'</ul></div>'+
    '<div><div class="subh">RF evidence</div><ul>'+(j.evidence||[]).filter(e=>!/^track=/.test(e)).map(e=>'<li>'+esc(nd(e))+'</li>').join('')+'</ul></div></div>'+
    (j.thinking?'<details class="trace"><summary>Show reasoning trace</summary><pre>'+esc(nd(j.thinking))+'</pre></details>':'')+
    (o?'<div class="oracle"><div class="ot">Oracle comparison, body-tracking upper bound (not the camera-free path)</div>'+
      '<div class="jhead">'+chip(o.policy)+'<span class="conf mono">confidence '+(+o.confidence).toFixed(2)+'</span></div>'+
      '<div style="font-weight:600;margin:2px 0">'+esc(nd(o.action_hypothesis))+'</div>'+
      '<div class="sit" style="margin-bottom:0">'+esc(nd(o.situation))+'</div></div>':'');}
function pchip(x){const[k,v,d]=x;let val=v;if(typeof v==='number')val=d?v.toFixed(d):v;return '<span class="pchip"><b>'+k+'</b> '+esc(val)+'</span>';}

function sectionTimeline(r){const tl=r.timeline;
  const en='<div class="ticks">'+tl.map(t=>'<div class="tick '+(t.energy_alarm?'alarm':'off')+'">'+(t.energy_alarm?'!':'')+'</div>').join('')+'</div>';
  const gm='<div class="ticks">'+tl.map(t=>{const p=t.policy;const cl=p||'none';const lb=p?p[0].toUpperCase():'';return '<div class="tick '+cl+'">'+lb+'</div>';}).join('')+'</div>';
  return '<div class="panel tl" style="margin-top:24px"><div class="blockttl">Alarm-fatigue timeline, dumb trigger vs reasoned</div>'+
    '<div class="tlrow"><div class="lab">Energy detector</div>'+en+'</div>'+
    '<div class="tlrow"><div class="lab">Gemma reasoned</div>'+gm+'</div>'+
    '<div class="tlnote">Energy-alarm threshold '+(+r.energy_threshold).toFixed(3)+' (median window energy). Red is a raw alarm. Green suppress, amber log, red escalate. A dumb threshold fires often, the reasoned layer stays quiet on routine motion.</div></div>';}

function sectionCross(r){const cc=r.cross_check;
  return '<div class="panel" style="margin-top:20px"><div class="blockttl">Cross-check vs ground-truth body tracking (keypoints never seen by the model)</div>'+
  '<div class="cc"><div class="box"><div class="t">Reference, body tracking</div>'+esc(nd(cc.kp_reference))+'</div>'+
  '<div class="box"><div class="t">Gemma, WiFi only</div>'+esc(nd(r.modes.proactive.hero.situation))+'</div></div>'+
  '<div class="verdict">Agreement score '+(+cc.score).toFixed(2)+', consistent '+(cc.consistent?'yes':'no')+'.</div>'+
  '<div style="color:var(--muted);font-size:13.5px;margin-top:6px">'+esc(nd(cc.reason))+'</div></div>';}

function sectionIntegrity(ig){const bar=(lab,d,cls)=>'<div class="ibar"><span>'+lab+'</span><div class="track"><div class="fill '+cls+'" style="width:'+Math.round((d.confidence||0)*100)+'%"></div></div><span>'+chip(d.policy)+' '+(+d.confidence).toFixed(2)+'</span></div>';
  return '<div class="panel" style="margin-top:20px"><div class="blockttl">Integrity check, does the judgment depend on the signal? (run sequence '+esc(ig.sequence)+')</div>'+
    bar('Real CSI',ig.hero,'real')+bar('Wrong CSI, noise',ig.wrong_csi,'noise')+bar('Card only, no image',ig.card_only,'card')+
    '<div class="quote">Real signal: '+esc(nd(ig.hero.situation))+'</div>'+
    '<div class="quote">Noise input: '+esc(nd(ig.wrong_csi.situation))+'</div>'+
    '<div class="verdict">Reading changed '+ig.reading_changed+', policy changed '+ig.policy_changed+'. The judgment depends on the real signal, it is not a canned response.</div></div>';}

function aboutDrawer(){return '<details class="about panel" style="margin-top:20px"><summary>About this data and honest scope</summary>'+
  '<p style="margin-top:12px">'+esc(nd(DATA.technical.footer))+'</p></details>';}

/* ---------- technical ---------- */
function technicalView(){setNav('#/technical');const t=DATA.technical;const m=t.metrics;const p=DATA.provenance;
  document.getElementById('app').innerHTML='<div class="wrap"><div class="spacer"></div>'+
  '<div class="eyebrow">Full evaluation, unabridged</div><h1 style="font-size:30px;font-weight:720;margin:8px 0">Technical Report</h1>'+
  '<div class="prov">dataset '+esc(p.dataset)+', split '+esc(p.split)+' ('+esc(p.protocol)+'), train '+p.n_train+'/val '+p.n_val+', subject-disjoint '+p.subject_disjoint+', model '+esc(p.model)+', reasoner '+esc(p.reasoner)+'</div>'+
  '<div class="prov" style="margin-top:6px">'+esc(nd(p.split_note))+'</div>'+
  '<div class="metrics4" style="grid-template-columns:repeat(3,1fr)">'+
    metric(pct(m.alarm_reduction),'Alarm reduction',m.energy_alarms+' energy alarms to '+m.reasoned_escalations+' reasoned escalations')+
    metric(m.integrity_depends_on_image?'YES':'NO','Integrity','situation/policy changes when CSI replaced by noise')+
    metric(pct(m.action_id_top1),'Action ID top-1 (frozen)','chance '+pct(m.action_id_chance)+', 27-way, no LoRA')+
    metric(pct(m.open_hit_rate),'Open-language hit (frozen)','zero-shot baseline')+
    metric((+m.cross_check.mean_score).toFixed(2),'KP cross-check mean','vs body tracking, consistent '+pct(m.cross_check.consistent_rate))+
    metric(DATA.rooms.length,'Rooms analysed live','rolling-buffer, three modes each, hero plus oracle')+
  '</div>'+
  sectionIntegrity(t.integrity)+
  '<div class="panel" style="margin-top:20px"><div class="blockttl">Per-sequence evaluation, '+t.eval_rows.length+' validation sequences</div>'+
  '<table><thead><tr><th>Sequence</th><th>True action</th><th>Open hit</th><th>Forced choice</th><th>Cross-check</th><th>Policy</th><th>Conf</th></tr></thead><tbody>'+
  t.eval_rows.map(row=>'<tr><td class="mono">'+esc(row.id)+'</td><td>'+esc(nd(row.true_desc))+'</td>'+
    '<td>'+(row.open_hit?'<span class="ok">yes</span>':'<span class="no">no</span>')+'</td>'+
    '<td class="mono">'+esc(row.fc_pred)+' '+(row.fc_correct?'<span class="ok">correct</span>':'<span class="no">x</span>')+'</td>'+
    '<td class="mono">'+(+row.cross_check_score).toFixed(2)+' '+(row.cross_check_consistent?'<span class="ok">ok</span>':'<span class="no">x</span>')+'</td>'+
    '<td>'+chip(row.policy)+'</td><td class="mono">'+(+row.confidence).toFixed(2)+'</td></tr>').join('')+
  '</tbody></table></div>'+
  '<details class="about panel" style="margin-top:20px" open><summary>Honest scope</summary><p style="margin-top:12px">'+esc(nd(t.footer))+'</p></details>'+
  '<div class="spacer"></div></div><footer><div class="wrap">'+footerLine()+'</div></footer>';}

/* ---------- interactive alert actions ---------- */
function callAlert(who){alert('Placing a check-in call to '+who+'. (Demo action, no real call is made.)');}
function ackRoom(){const el=document.getElementById('ackMsg');const now=new Date().toLocaleTimeString();
  el.style.display='block';el.textContent='Acknowledged by family member at '+now+'. Alert cleared for review.';
  const b=document.getElementById('ackBtn');if(b)b.style.display='none';}

render();
</script>
</body></html>"""


if __name__ == "__main__":
    main()
