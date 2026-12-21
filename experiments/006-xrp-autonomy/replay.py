"""Build a local, read-only replay of the public experiment 006 timeline.

Run python -B replay.py beside trace.json. The generated HTML works offline.
No imported hardware code, external scripts, assets or data requests.
"""
import json
import math
from pathlib import Path


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _pair(row):
    counts = row.get("counts")
    return counts if (type(counts) is list and len(counts) == 2
                      and all(type(n) is int for n in counts)) else None


def _timeline(record):
    """Embed only displayed fields. Leave missing measurements unknown."""
    origin = _number(record.get("origin"))

    def reading(row):
        if not isinstance(row, dict):
            return None
        yaw = _number(row.get("yaw"))
        relative = yaw - origin if yaw is not None and origin is not None else None
        return dict(cm=_number(row.get("cm")), yaw=relative)

    def time(row):
        stamp = _number(row.get("elapsed_ms"))
        if stamp is None or stamp < 0:
            raise ValueError("Expected nonnegative elapsed_ms")
        return stamp

    polls = [dict(t=time(row), **reading(row), left=_number(row.get("left")),
                  right=_number(row.get("right")), counts=_pair(row))
             for row in record.get("polls", [])]
    decisions = []
    for row in record.get("decisions", []):
        forecast = row.get("forecast")
        if type(forecast) is not list or len(forecast) != 4:
            forecast = [None] * 4
        decisions.append(dict(
            t=time(row), choice=row.get("choice"), reason=row.get("reason"),
            counts=_pair(row), before=reading(row.get("before")), after=reading(row.get("after")),
            reward=_number(row.get("reward")), changed=_number(row.get("changed")),
            forecast=[_number(n) for n in forecast],
            probabilities=[_number(n) for n in row.get("probabilities",[])],
        ))
    for rows in (polls, decisions):
        if any(a["t"] > b["t"] for a, b in zip(rows, rows[1:])):
            raise ValueError("Timeline must be in acquisition order")
    return dict(polls=polls, decisions=decisions, duration=_number(record.get("duration_ms")), complete=record.get("complete") is True,
                shutdown_ack=record.get("shutdown_ack") is True)


def render(record, activity=None):
    """Return self-contained HTML without any file or network access."""
    payload = json.dumps(dict(_timeline(record),activity=activity or []), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return _PAGE.replace("__TRACE__", payload.replace("<", r"\u003c"))


def build(folder=None):
    root = Path(folder) if folder is not None else Path(__file__).resolve().parent
    source = json.loads((root / "trace.json").read_text(encoding="utf-8"))
    target = root / "replay.html"
    signals = root / "activity.json"
    activity = json.loads(signals.read_text()) if signals.exists() else None
    target.write_text(render(source, activity), encoding="utf-8", newline="\n")
    return target


_PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Cadence · XRP session replay</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#101d25;color:#edf7f7;font:15px/1.45 system-ui,sans-serif;
font-variant-numeric:tabular-nums;--muted:#a3bac4;--mint:#83e7ce;--amber:#ffb87d;--line:#344d58}
main{max-width:1170px;margin:auto;padding:clamp(14px,3vw,38px)}
header,.row,.bar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font-size:clamp(24px,4vw,36px);font-weight:600;letter-spacing:-.9px}
h2{font-size:16px;font-weight:600}p,dt,small{color:var(--muted)}
.tag{font-size:12px;font-weight:650;letter-spacing:1.5px;text-transform:uppercase;color:var(--mint)}
#status{font-size:14px;text-align:right}.warn{color:var(--amber)}
#summary{margin:12px 0 20px}.grid{display:grid;grid-template-columns:minmax(0,1fr) 315px;gap:16px}
article,aside{background:#182c36;border-radius:14px;border:1px solid var(--line);padding:18px;min-width:0}
#brain{display:block;width:100%;margin:7px auto}
#brain text{font-family:system-ui;fill:#b7ccd4;font-size:11px}
canvas{display:block;width:100%;height:136px;touch-action:none;cursor:crosshair;margin:5px 0 11px}
strong{font-size:20px;font-weight:580}#range{color:var(--mint)}#yaw{color:var(--amber)}
.bar{border-top:1px solid var(--line);padding:14px 0 8px}
button{background:#23414d;color:#e5f0f3;border:1px solid #466471;padding:7px 12px;cursor:pointer;
border-radius:7px;font:inherit;font-size:14px}button:hover{border-color:var(--mint)}
button:disabled{opacity:.45;cursor:default}#play{background:var(--mint);color:#12232b;min-width:80px}
input{flex:1;min-width:90px;accent-color:var(--mint)}#clock{min-width:117px;text-align:right}
dl{display:grid;grid-template-columns:auto 1fr;gap:7px 4px;margin:10px 0;font-size:14px}
dd{margin:0;text-align:right}hr{border:none;border-top:1px solid var(--line);margin:15px 0}
#action{font-size:23px;font-weight:600;color:var(--mint);margin-top:9px;text-transform:capitalize}
#notes,footer{margin-top:12px;font-size:13px;color:var(--muted)}footer{max-width:94ch;line-height:1.6}
#feedback{font-size:13px;margin-top:6px}.nav{display:flex;gap:5px}.nav button{padding:4px 10px}
@media(max-width:850px){.grid{grid-template-columns:1fr}#status{text-align:left}canvas{height:135px}}
@media(max-width:480px){article,aside{padding:12px}#clock{width:100%;text-align:left}}
</style>
<main>
<header><div><div class="tag">Cadence　/　006　·　Offline recording</div>
<h1>XRP session replay</h1></div><div id="status"></div></header>
<p id="summary"></p>
<div class="grid"><article>
<div class="row"><h2>Front range</h2><strong id="range"></strong></div>
<canvas id="rangePlot" aria-label="Measured front range in centimeters over elapsed time"></canvas>
<div class="row"><h2>Yaw relative to start</h2><strong id="yaw"></strong></div>
<canvas id="yawPlot" aria-label="IMU yaw minus its initial value in degrees"></canvas>
<div class="bar"><button id="play">Replay</button>
<input id="time" aria-label="Elapsed time in milliseconds" type="range" min="0" step="1">
<output id="clock"></output></div>
<small>Drag either plot or the slider to inspect a time. Vertical ticks mark decisions.</small>
<hr><div class="row"><h2>Reconstructed activity</h2><small>268 neurons at the selected decision</small></div>
<svg id="brain" viewBox="0 0 630 102" role="img" aria-label="Reconstructed activation magnitude by neuron index"></svg>
<small>Brightness shows activation magnitude. The layout groups neurons by index. Hover for each signed value.</small>
<hr><div class="row"><h2>Last sensor poll</h2><small id="sample"></small></div>
<dl><dt>Reflectance L / R</dt><dd id="reflectance"></dd>
<dt>Encoder counts L / R</dt><dd id="encoders"></dd></dl>
</article>
<aside><div class="row"><h2>Last decision</h2><div class="nav">
<button id="prev" aria-label="Previous decision">←</button>
<button id="next" aria-label="Next decision">→</button></div></div>
<div id="action"></div><p id="event"></p><hr>
<h2>Motor probabilities</h2>
<dl><dt>Forward</dt><dd id="p0"></dd><dt>Left</dt><dd id="p1"></dd>
<dt>Right</dt><dd id="p2"></dd><dt>Stop</dt><dd id="p3"></dd></dl>
<hr><h2>Recorded feedback</h2><dl>
<dt>Before range</dt><dd id="before"></dd><dt>After range</dt><dd id="after"></dd>
<dt>Yaw change</dt><dd id="delta"></dd><dt>Counts L / R</dt><dd id="counts"></dd>
<dt>Reward</dt><dd id="reward"></dd><dt>Changed weights</dt><dd id="changed"></dd>
</dl><p id="feedback"></p><hr><h2>Predicted next near echo</h2>
<dl><dt>Forward</dt><dd id="f0"></dd><dt>Left</dt><dd id="f1"></dd>
<dt>Right</dt><dd id="f2"></dd><dt>Stop</dt><dd id="f3"></dd></dl>
<p id="notes">These are alternative forecasts for a single decision. A missing outcome stays unknown.</p>
</aside></div>
<footer>This replay reads only embedded data. It cannot connect to the robot. Plots show recorded
polls. Feedback belongs to the selected decision and can arrive later. Encoder counts and yaw
do not independently measure travel. A weight change alone cannot demonstrate improved performance.</footer>
</main>
<script type="application/json" id="trace">__TRACE__</script>
<script>
const $=id=>document.getElementById(id), put=(id,text)=>{$(id).textContent=text}
const data=JSON.parse($('trace').textContent), polls=data.polls, decisions=data.decisions
const end=Math.max(data.duration??0,polls.at(-1)?.t??0,decisions.at(-1)?.t??0)
const fmt=(n,places=2,units='')=>Number.isFinite(n)?n.toFixed(places)+units:'—'
const cm=n=>fmt(n,2,' cm'), sec=t=>fmt(t/1000,2,' s'), pair=a=>a?a.join(' / '):'—'
const slider=$('time'), bound=t=>Math.max(0,Math.min(end,t))
let cursor=end,playing=false,previous=0,selected=-1
slider.max=end
slider.disabled=$('play').disabled=!end
put('status',(data.complete?'Session marked complete':'Partial or interrupted session')+' · '+
    (data.shutdown_ack?'Shutdown acknowledged':'No shutdown acknowledgment recorded'))
$('status').className=data.complete&&data.shutdown_ack?'':'warn'
const count=(n,label)=>n+' '+label+(n===1?'':'s')
put('summary',[count(polls.length,'sensor poll'),count(decisions.length,'decision'),
  count(decisions.filter(d=>d.reason==='pulse').length,'pulse record'),
  count(decisions.filter(d=>d.reason==='hold').length,'hold'),sec(end)].join('   ·   '))

function latest(rows,t){
  let lo=0,hi=rows.length
  while(lo<hi){
    const mid=(lo+hi)>>1
    if(rows[mid].t<=t)lo=mid+1
    else hi=mid
  }
  return lo-1
}
function plot(id,key,color){
  const canvas=$(id)
  let low=Infinity,high=-Infinity
  for(const row of polls)if(Number.isFinite(row[key])){
    low=Math.min(low,row[key]);high=Math.max(high,row[key])
  }
  const gap=Math.max(.1,(high-low)*.12)
  low-=gap;high+=gap
  function scrub(e){
    const rect=canvas.getBoundingClientRect()
    seek((e.clientX-rect.left-53)/(rect.width-72)*end)
  }
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);scrub(e)}
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))scrub(e)}
  return (t,index)=>{
    const w=canvas.clientWidth,h=canvas.clientHeight,s=Math.min(2,devicePixelRatio||1)
    if(canvas.width!==Math.round(w*s)||canvas.height!==Math.round(h*s)){
      canvas.width=Math.round(w*s);canvas.height=Math.round(h*s)
    }
    const ctx=canvas.getContext('2d')
    ctx.setTransform(s,0,0,s,0,0);ctx.clearRect(0,0,w,h)
    ctx.font='12px system-ui';ctx.fillStyle='#a3bac4'
    if(!Number.isFinite(low)){ctx.fillText('No recorded measurements',8,h/2);return}
    const x=ms=>53+(w-72)*ms/Math.max(1,end),y=v=>10+(h-38)*(high-v)/(high-low)
    const line=(a,b,c,d,color,width=1)=>{
      ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()
    }
    const dot=(a,b,r,color)=>{
      ctx.fillStyle=color;ctx.beginPath();ctx.arc(a,b,r,0,2*Math.PI);ctx.fill()
    }
    ctx.textAlign='right'
    for(let i=0;i<=3;i++){
      const v=low+i*(high-low)/3
      line(53,y(v),w-19,y(v),'#344d58')
      ctx.fillText(fmt(v,high-low<1?2:1),45,y(v)+4)
    }
    ctx.textAlign='center'
    if(end)for(let i=0;i<=3;i++)ctx.fillText(fmt(end*i/3000,1,'s'),x(end*i/3),h-5)
    for(const d of decisions)line(x(d.t),8,x(d.t),h-26,'#e6dbb24a',1.5)
    let prev
    for(const row of polls){
      const v=row[key]
      if(!Number.isFinite(v)){prev=null;continue}
      if(prev&&row.t-prev.t<=650)line(x(prev.t),y(prev[key]),x(row.t),y(v),color,1.5)
      dot(x(row.t),y(v),1.8,color);prev=row
    }
    line(x(t),5,x(t),h-24,'#f3fcff',1.5)
    const row=polls[index]
    if(Number.isFinite(row?.[key]))dot(x(row.t),y(row[key]),4,'#fff')
  }
}
const rangePlot=plot('rangePlot','cm','#83e7ce'),yawPlot=plot('yawPlot','yaw','#ffb87d')
const ns='http://www.w3.org/2000/svg',nodes=[]
let lastBrain=-2
function svg(tag,attrs,parent=$('brain')){
  const n=document.createElementNS(ns,tag)
  Object.entries(attrs).forEach(([key,val])=>n.setAttribute(key,val))
  parent.append(n);return n
}
for(const [col,[lo,hi]] of [[0,44],[44,76],[76,100],[100,124],[128,136],[136,180],[180,224],[224,268],[124,128]].entries()){
  const x=col*70+35
  const label=lo===0?'Inputs':lo===124?'Motor':lo+'–'+(hi-1)
  svg('text',{x,y:96,'text-anchor':'middle'}).textContent=label
  for(let i=lo;i<hi;i++){
    const j=i-lo,small=hi-lo<=8
    const cx=x+(small?(j%2-.5)*17:(j%6-2.5)*9)
    const cy=small?41+(Math.floor(j/2)-(hi-lo-2)/4)*17:41+(Math.floor(j/6)-Math.floor((hi-lo-1)/6)/2)*10
    const n=svg('circle',{cx,cy,r:small?6:3.55,fill:lo===124?'#ffb87d':lo===0?'#83e7ce':'#9bc4ff'})
    nodes[i]=[n,svg('title',{},n)]
  }
}
function show(t,index=latest(decisions,t)){
  cursor=t;selected=index;slider.value=t
  const i=latest(polls,t),r=polls[i],d=decisions[index]
  put('clock',sec(t)+' / '+sec(end));put('play',playing?'Pause':t>=end?'Replay':'Play')
  put('range',cm(r?.cm));put('yaw',fmt(r?.yaw,3,'°'))
  put('sample',r?sec(r.t):'No poll yet')
  put('reflectance',r?fmt(r.left,4)+' / '+fmt(r.right,4):'—');put('encoders',pair(r?.counts))
  rangePlot(t,i);yawPlot(t,i)
  $('prev').disabled=index<1;$('next').disabled=index+1>=decisions.length
  put('action',d?d.choice+' · '+d.reason:decisions.length?'No decision yet':'No decisions recorded')
  put('event',d?(index+1)+' / '+decisions.length+'  ·  '+sec(d.t):'')
  put('before',cm(d?.before?.cm));put('after',cm(d?.after?.cm))
  const yawChange=Number.isFinite(d?.after?.yaw)&&Number.isFinite(d?.before?.yaw)?
    d.after.yaw-d.before.yaw:null
  put('delta',fmt(yawChange,3,'°'));put('counts',pair(d?.counts))
  put('reward',fmt(d?.reward,4));put('changed',fmt(d?.changed,0))
  put('feedback',d&&!d.after?'No after-reading recorded.':'')
  for(let i=0;i<4;i++){
    put('f'+i,cm(d?.forecast[i]))
    put('p'+i,fmt(d?.probabilities[i]*100,1,'%'))
  }
  if(index!==lastBrain){
    lastBrain=index
    nodes.forEach(([dot,title],i)=>{
      const v=data.activity[index]?.[i]
      dot.setAttribute('opacity',Number.isFinite(v) ? .13+.87*Math.min(1,Math.sqrt(Math.abs(v)/.8)):.09)
      title.textContent='Neuron '+i+' · '+fmt(v,6)
    })
  }
}
let frame
function seek(t,index){playing=false;cancelAnimationFrame(frame);show(bound(t),index)}
function step(now){
  const t=bound(cursor+Math.max(0,now-previous))
  previous=now;playing=t<end;show(t)
  if(playing)frame=requestAnimationFrame(step)
}
$('play').onclick=()=>{
  if(playing){seek(cursor);return}
  if(cursor===end)cursor=0
  playing=true;previous=performance.now();frame=requestAnimationFrame(step)
}
slider.oninput=()=>seek(Number(slider.value))
for(const [key,offset] of [['prev',-1],['next',1]])$(key).onclick=()=>{
  const index=selected+offset
  if(decisions[index])seek(decisions[index].t,index)
}
window.onresize=()=>show(cursor,selected)
show(cursor)
</script>
</html>
"""


if __name__ == "__main__":
    print(build())
