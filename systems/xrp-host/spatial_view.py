"""Self-contained, read-only viewer for synthetic experiment 007 traces.

render(trace) returns an HTML string. All playback and drawing happen locally.
"""
import json
import math


def _point(values, size):
    if len(values) != size or not all(math.isfinite(v) for v in values):
        raise ValueError("Invalid spatial coordinates")
    return [float(v) for v in values]


def render(trace):
    """Embed only the public simulation fields. Preserve each exact memory snapshot."""
    frames = []
    for frame in trace["frames"]:
        x, y, heading, clearance = _point(
            [frame[k] for k in ("x", "y", "heading", "clearance")], 4)
        cm, action = frame["cm"], frame["action"]
        if action not in ("forward", "left", "right", "stop"):
            raise ValueError("Unknown simulated action")
        frames.append(dict(
            x=x, y=y, heading=heading, pose=_point(frame["pose"], 3),
            cm=None if cm is None else float(cm), action=action, clearance=clearance,
            hits=[_point(hit, 2) for hit in frame["hits"]],
        ))
    if not frames:
        raise ValueError("Expected at least one simulated decision")
    data = dict(seed=int(trace["seed"]), rectangles=[_point(r, 4) for r in trace["rectangles"]],
                frames=frames)
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    return _PAGE.replace("__PUBLIC_TRACE__", payload.replace("<", r"\u003c"))


_PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Cadence · Spatial memory replay</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--deep:#0d1922;--panel:#162833;--line:#344952;--dim:#a1b8c4;--mint:#80e8c8;--warm:#ffba79}
body{margin:0;background:var(--deep);color:#f0f6f6;font:15px/1.4 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1500px;margin:auto;padding:clamp(12px,2vw,32px)}
header,.row,.legend,.commands,.badge{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row{justify-content:space-between}h1,h2,p{margin:0}h1{font-size:clamp(24px,2.6vw,37px);font-weight:570;letter-spacing:-.8px}
.tag{color:var(--mint);text-transform:uppercase;letter-spacing:2px;font-size:12px;font-weight:650}
.badge{font-size:13px;color:var(--warm);padding:7px 12px;background:#312a24;border:1px solid #68513e;border-radius:8px}
small,p,footer{color:var(--dim);font-size:13px}
.metrics{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));padding:14px 0;margin:16px 0;border-block:1px solid var(--line)}
.metrics div{padding:0 clamp(12px,2vw,32px);border-left:1px solid var(--line)}
.metrics div:first-child{padding-left:0;border:0}
strong{font-size:clamp(20px,1.8vw,30px);font-weight:580;display:block;white-space:nowrap}
#move{text-transform:capitalize}
.maps{display:grid;grid-template-columns:1fr 1fr;gap:16px}
article,.replay{min-width:0;border:1px solid var(--line);background:var(--panel);border-radius:14px;overflow:hidden}
article .row{padding:13px 18px;gap:6px}h2{font-size:16px;font-weight:620}
canvas{display:block;width:100%}article canvas{height:clamp(295px,47vh,600px)}
.legend{font-size:12px;color:#d0dfe4;padding:10px 16px;gap:16px}
.legend span{display:flex;gap:6px;align-items:center}
.legend i{height:3px;width:17px;background:var(--color)}
.legend .dot{height:8px;width:8px;border-radius:100%}
.legend .box{height:10px;width:13px;border-radius:2px}
.replay{margin:16px 0 10px;padding:13px 18px}
.commands{gap:7px;flex-wrap:nowrap}
button,select{background:#203946;color:#eaf1f4;font:inherit;font-size:14px;padding:7px 12px;border:1px solid #435d68;border-radius:8px;cursor:pointer}
button:hover,select:hover{border-color:var(--mint)}
button:disabled,select:disabled{opacity:.4;cursor:default}
#play{min-width:83px;background:var(--mint);color:#10382f;font-weight:650;border:0}
.progress{min-width:150px;flex:1}
#strip{height:12px;border-radius:4px;cursor:pointer;touch-action:none}
#time{display:block;width:100%;height:14px;accent-color:var(--mint);cursor:pointer;margin:4px 0 0}
#seq{min-width:115px;text-align:right}
.replay .legend{padding:10px 0 0}.replay .legend span:last-child{margin-left:auto;color:var(--dim)}
footer{padding:2px 1px 9px;line-height:1.6}
@media(max-width:900px){.metrics div{padding:0 8px}.metrics small{font-size:11px}.commands{gap:6px}.maps{gap:10px}
article .row,.legend{padding:10px}.legend{gap:10px}article canvas{height:340px}}
@media(max-width:720px){.maps{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(3,1fr);gap:9px 0}
.metrics div:nth-child(4){padding-left:0;border:0}.metrics strong{font-size:18px}
.replay{position:sticky;bottom:0;z-index:1;padding:10px}.commands{flex-wrap:wrap}
.progress{order:5;flex-basis:100%}button,select{padding:6px 8px}#seq{min-width:0;margin-left:auto;font-size:12px}
#play{min-width:66px}.replay .legend{gap:10px}.replay .legend span:last-child{display:none}}
</style>
<main>
<header><div><div class="tag">Cadence　/　Experiment 007</div><h1>Spatial memory replay</h1></div>
<div class="badge">Simulation only　·　<span id="seed"></span></div></header>
<section class="metrics" aria-label="Current observation">
<div><small>Action</small><strong id="move"></strong></div>
<div><small>Front range</small><strong id="cm"></strong></div>
<div><small>Position error</small><strong id="error"></strong></div>
<div><small>Min. clearance</small><strong id="clear"></strong></div>
<div><small>Path so far</small><strong id="distance"></strong></div>
</section>
<section class="maps">
<article><div class="row"><h2>Simulated world</h2><small id="heading"></small></div>
<canvas id="truth" aria-label="Simulated room geometry, robot pose and trajectory"></canvas>
<div class="legend"><span><i class="box" style="--color:#bc926e"></i>Geometry</span>
<span><i style="--color:#24af9f"></i>True path</span><span><i style="--color:#d67a3c"></i>Front range</span></div>
</article>
<article><div class="row"><h2>Cadence Map memory</h2><small id="hits"></small></div>
<canvas id="memory" aria-label="Remembered hit coordinates, estimated pose and estimated path"></canvas>
<div class="legend"><span><i class="dot" style="--color:#80e8c8"></i>Remembered hits</span>
<span><i style="--color:#ffba79"></i>Estimated path</span><span>Blank means unknown</span></div>
</article>
</section>
<section class="replay" aria-label="Playback controls only">
<div class="commands">
<button id="play">Play</button><button id="reset" aria-label="Restart replay" title="Restart replay">↺</button>
<button id="prev" aria-label="Previous decision" title="Previous decision">‹</button>
<button id="next" aria-label="Next decision" title="Next decision">›</button>
<div class="progress"><canvas id="strip" aria-label="Action timeline"></canvas>
<input id="time" type="range" aria-label="Decision number" min="0" step="1"></div>
<select id="speed" aria-label="Replay speed"><option value=".5">0.5×</option><option value="1" selected>1×</option>
<option value="2">2×</option><option value="4">4×</option></select>
<output id="seq"></output></div>
<div id="key" class="legend"></div>
</section>
<footer>Each frame shows the observation before a decision. One action can span multiple simulated pulses.
Playback speed is illustrative. The range line projects the reading straight ahead. Memory shows only the hits
retained at the selected decision. These points do not establish walls or clear space.
Position error compares the two poses. Minimum clearance and path length use simulated samples through this frame.</footer>
</main>
<script id="data" type="application/json">__PUBLIC_TRACE__</script>
<script>
(()=>{
'use strict'
const $=id=>document.getElementById(id), text=(id,value)=>$(id).textContent=value
const {seed,rectangles,frames}=JSON.parse($('data').textContent)
const last=frames.length-1, rad=Math.PI/180
const colors={forward:'#80e8c8',left:'#9eb5ff',right:'#ffba79',stop:'#fd8490'}
const clamp=i=>Math.max(0,Math.min(last,Math.round(i)))
const cm=v=>Number.isFinite(v)?v.toFixed(1)+' cm':'No echo'
const deg=v=>(((v%360)+360)%360).toFixed(1)+'°'
const hypot=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)
const metres=v=>(v/100).toFixed(2)+' m'
const lengthSoFar=[0], minimum=[frames[0].clearance]
let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity
function include(x,y){
  x0=Math.min(x0,x);y0=Math.min(y0,y);x1=Math.max(x1,x);y1=Math.max(y1,y)
}
for(const [a,b,c,d] of rectangles){include(a,b);include(c,d)}
for(const [i,f] of frames.entries()){
  include(f.x,f.y);include(f.pose[0],f.pose[1])
  for(const [x,y] of f.hits)include(x,y)
  if(i){
    lengthSoFar.push(lengthSoFar[i-1]+hypot(f,frames[i-1]))
    minimum.push(Math.min(minimum[i-1],f.clearance))
  }
}
const center=[(x0+x1)/2,(y0+y1)/2]
const width=Math.max(90,x1-x0+26),height=Math.max(90,y1-y0+26)
text('seed','Seed '+seed)
for(const [action,c] of Object.entries(colors)){
  const el=document.createElement('span'),mark=document.createElement('i')
  mark.className='dot';mark.style.background=c
  el.append(mark,action[0].toUpperCase()+action.slice(1)+' '+frames.filter(f=>f.action===action).length)
  $('key').append(el)
}
const note=document.createElement('span');note.textContent='Full run · Decisions';$('key').append(note)
function surface(id){
  const canvas=$(id), w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(2,devicePixelRatio||1)
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)
  }
  const g=canvas.getContext('2d')
  g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h)
  g.lineCap=g.lineJoin='round'
  return {g,w,h}
}
function line(g,x,y,a,b,c,s){
  g.strokeStyle=c;g.lineWidth=s;g.beginPath();g.moveTo(x,y);g.lineTo(a,b);g.stroke()
}
function circle(g,x,y,r,c){
  g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill()
}
function drawScene(memory,index){
  const {g,w,h}=surface(memory?'memory':'truth')
  if(w<1||h<=36)return
  const scale=Math.min(w/width,(h-36)/height)
  const X=x=>w/2+(x-center[0])*scale,Y=y=>(h-30)/2-(y-center[1])*scale
  const back=memory?'#0e1c25':'#f5f3e9',grid=memory?'#1d3340':'#e2e2d7'
  const label=memory?'#b8cad6':'#425966',path=memory?'#ffba79':'#006f66'
  g.fillStyle=back;g.fillRect(0,0,w,h)
  const step=scale<.75?50:25
  for(let x=Math.ceil((center[0]-w/scale/2)/step)*step;X(x)<w;x+=step)
    line(g,X(x),0,X(x),h-29,grid,1)
  for(let y=Math.ceil((center[1]-h/scale/2)/step)*step;Y(y)>0;y+=step)
    line(g,0,Y(y),w,Y(y),grid,1)
  const f=frames[index]
  if(memory){
    for(const [a,b] of f.hits){
      circle(g,X(a),Y(b),4.8,'#80e8c819')
      circle(g,X(a),Y(b),2.25,'#80e8c8d6')
    }
  }else{
    for(const [a,b,c,d] of rectangles){
      const left=X(Math.min(a,c)),top=Y(Math.max(b,d))
      const dx=Math.max(1,Math.abs(c-a)*scale),dy=Math.max(1,Math.abs(d-b)*scale)
      g.fillStyle='#4d3b2923';g.fillRect(left+2,top+4,dx,dy)
      g.fillStyle='#be9978';g.fillRect(left,top,dx,dy)
      g.strokeStyle='#89684c';g.lineWidth=1;g.strokeRect(left,top,dx,dy)
      if(Math.min(dx,dy)>10){
        g.strokeStyle='#ecdac4';g.strokeRect(left+3,top+3,dx-6,dy-6)
      }
    }
  }
  g.beginPath()
  for(let i=0;i<=index;i++){
    const r=frames[i],px=X(memory?r.pose[0]:r.x),py=Y(memory?r.pose[1]:r.y)
    if(!i)g.moveTo(px,py);else g.lineTo(px,py)
  }
  g.strokeStyle=path;g.lineWidth=2.25;g.stroke()
  const first=frames[0],sx=X(memory?first.pose[0]:first.x),sy=Y(memory?first.pose[1]:first.y)
  circle(g,sx,sy,4.5,path);circle(g,sx,sy,2.2,back)
  const [px,py,theta]=memory?f.pose:[f.x,f.y,f.heading]
  g.save();g.translate(X(px),Y(py));g.rotate(theta*rad)
  if(!memory&&Number.isFinite(f.cm)){
    const end=-f.cm*scale
    g.setLineDash([5,4]);line(g,0,0,0,end,'#b85216',1.8);g.setLineDash([])
    circle(g,0,end,3.4,'#c25417')
  }
  circle(g,0,0,12,memory?'#ffba7933':'#006f6633')
  circle(g,0,0,8.4,memory?'#ffba79':'#006f66')
  g.fillStyle=memory?'#442304':'#fff'
  g.beginPath();g.moveTo(0,-7);g.lineTo(5.2,4.5);g.lineTo(0,2.4);g.lineTo(-5.2,4.5);g.fill()
  g.restore()
  g.fillStyle=back;g.fillRect(0,h-28,w,28)
  g.font='12px system-ui';g.fillStyle=label;g.textAlign='left'
  const end=14+step*scale
  line(g,14,h-15,end,h-15,label,1.6)
  for(const x of [14,end])line(g,x,h-18,x,h-12,label,1.6)
  g.fillText(step+' cm',end+7,h-11)
  g.textAlign='right';g.fillText('↑ +y    → +x',w-15,h-11)
}
let index=0,playing=false,started=0,timer
function strip(){
  const {g,w,h}=surface('strip')
  frames.forEach((f,i)=>{
    g.fillStyle=colors[f.action];g.fillRect(i*w/frames.length,0,w/frames.length+.3,h)
  })
  const x=(index+.5)*w/frames.length
  line(g,x,0,x,h,'#142630',5);line(g,x,0,x,h,'#fff',2)
}
function show(next){
  index=clamp(next)
  const f=frames[index]
  text('move',f.action);$('move').style.color=colors[f.action]
  text('cm',cm(f.cm));text('error',cm(Math.hypot(f.x-f.pose[0],f.y-f.pose[1])))
  text('clear',cm(minimum[index]));text('distance',metres(lengthSoFar[index]))
  text('heading','Heading '+deg(f.heading));text('hits',f.hits.length+(f.hits.length===1?' hit':' hits')+'  ·  '+deg(f.pose[2]))
  text('seq',(index+1)+' / '+frames.length)
  $('time').value=index;$('prev').disabled=index===0;$('next').disabled=index===last
  text('play',playing?'Pause':index===last?'Replay':'Play')
  drawScene(false,index);drawScene(true,index);strip()
}
function seek(i){playing=false;cancelAnimationFrame(timer);show(i)}
function tick(now){
  const ms=220/Number($('speed').value)
  if(now-started>=ms){
    started+=ms;const next=index+1
    playing=next<last;show(next)
  }
  if(playing)timer=requestAnimationFrame(tick)
}
function play(){
  if(!last)return
  if(playing){seek(index);return}
  playing=true;show(index===last?0:index)
  started=performance.now();timer=requestAnimationFrame(tick)
}
$('time').max=last
for(const key of ['play','reset','speed','time'])$(key).disabled=!last
$('time').oninput=()=>seek(Number($('time').value))
$('play').onclick=play
$('reset').onclick=()=>seek(0)
$('prev').onclick=()=>seek(index-1)
$('next').onclick=()=>seek(index+1)
$('strip').onclick=e=>{
  const rect=$('strip').getBoundingClientRect()
  seek(Math.floor(frames.length*(e.clientX-rect.left)/rect.width))
}
window.onresize=()=>show(index)
document.addEventListener('keydown',e=>{
  if(['BUTTON','INPUT','SELECT'].includes(e.target.tagName)||e.metaKey||e.ctrlKey||e.altKey)return
  if(e.key===' '){e.preventDefault();play()}
  if(e.key==='ArrowLeft')seek(index-1)
  if(e.key==='ArrowRight')seek(index+1)
})
show(0)
})()
</script>
</html>
"""
