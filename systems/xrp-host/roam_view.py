"""Read-only, loopback-only activity display for the host-side Cadence policy.

The drive path publishes a small snapshot. A separate server handles encoding,
rendering requests and disconnected clients. No robot or file access.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
from threading import Thread


_NUMBERS = ("elapsed_ms", "cm", "yaw", "distance", "polls", "decisions", "changed", "reward")
_TEXT = ("choice", "reason", "phase")
_VECTORS = {"probabilities": 4, "activity": 268}


def _number(value):
    try:
        if type(value) is int:
            return value
        value = float(value)
        return value if isfinite(value) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _encode(snapshot):
    data = {k: _number(snapshot[k]) for k in _NUMBERS if k in snapshot}
    data.update({k: snapshot[k] for k in _TEXT if isinstance(snapshot.get(k), str)})
    for key, size in _VECTORS.items():
        values = snapshot.get(key)
        if values and len(values) == size:
            data[key] = [_number(x) for x in values]
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


class _Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(2)
        super().setup()

    def log_message(self, *args):
        pass

    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.send_error(403)
        if self.path == "/":
            body, kind = _PAGE, "text/html; charset=utf-8"
        elif self.path == "/state":
            body, kind = _encode(self.server.snapshot), "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; "
                         "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            pass


class View:
    """Start a local read-only viewer. Call publish from one writer and close on exit."""
    def __init__(self, port=8796):
        self.server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self.port = self.server.server_port
        self.server.snapshot = {"phase": "Waiting for USER"}
        self._thread = Thread(target=self.server.serve_forever, args=(.05,),
                              daemon=True, name="Cadence activity viewer")
        self._thread.start()

    def publish(self, packet):
        # Keep the last decision during sensor-only polls. A single assignment
        # publishes a consistent snapshot without waiting for the HTTP thread.
        state = self.server.snapshot.copy()
        for key in _NUMBERS + _TEXT:
            if key in packet:
                state[key] = packet[key]
        for key, size in _VECTORS.items():
            if key in packet:
                values = packet[key]
                try:
                    state[key] = tuple(values) if len(values) == size else None
                except TypeError:
                    state[key] = None
        self.server.snapshot = state

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join()


_PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cadence · XRP activity</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0c161e;color:#eaf4f6;font:15px/1.4 system-ui,sans-serif;
--muted:#9cb5c2;--mint:#7de5ca;--amber:#ffc083;--line:#2b404e;font-variant-numeric:tabular-nums}
main{max-width:1520px;margin:auto;padding:clamp(14px,2vw,32px)}
header,.row,.legend{display:flex;justify-content:space-between;align-items:center;gap:10px}
h1,h2,p{margin:0}h1{font-weight:550;font-size:clamp(23px,3vw,34px);letter-spacing:-.8px}
h2{font-weight:600;font-size:16px}.kicker{font-size:11px;text-transform:uppercase;letter-spacing:2px;color:var(--mint)}
small,p,footer{font-size:13px;color:var(--muted)}header>div:last-child{text-align:right}
#phase{color:var(--amber);font-size:17px;font-weight:600}#phase.live{color:var(--mint)}
.metrics,.grid{display:grid;gap:12px;margin-top:18px}.metrics{grid-template-columns:repeat(5,minmax(0,1fr))}
.metrics>div,article,aside{border:1px solid var(--line);border-radius:14px;background:#14242e;padding:16px}
strong{font-size:clamp(19px,2vw,28px);font-weight:520;display:block}
.grid{grid-template-columns:minmax(0,1fr) minmax(280px,27%);margin-top:12px}
article{background:radial-gradient(ellipse at 50% 52%,#183545,#11212b 76%);display:flex;flex-direction:column}
canvas{display:block;width:100%;height:clamp(300px,46vh,620px);margin:auto;min-width:0}
.legend{flex-wrap:wrap;justify-content:flex-start;gap:15px;font-size:13px;color:#c2d3db}
.legend span::before{content:'●';margin-right:6px;color:var(--dot)}
aside{display:grid;align-content:start;gap:11px}#choice{text-transform:capitalize;color:var(--mint)}
.bar{height:8px;background:#263e4c;overflow:hidden;border-radius:6px;margin-top:5px}
.bar i{display:block;height:100%;width:0;background:#ffb46e;border-radius:6px}
hr{width:100%;margin:5px 0;border:0;border-top:1px solid var(--line)}
footer{margin-top:14px}#caption{font-size:12px;color:var(--muted);margin-top:7px}
@media(max-width:800px){.grid{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(3,1fr)}
canvas{height:300px}.metrics>div{padding:10px}.metrics{gap:7px}aside{gap:7px}header{flex-wrap:wrap}}
</style>
<main>
<header><div><div class="kicker">Cadence　/　006　·　XRP</div><h1>Neural activity</h1></div>
<div><div id="phase">Connecting…</div><small id="link">Local viewer · Read only</small></div></header>
<section class="metrics">
<div><small>Front range</small><strong id="cm">—</strong></div>
<div><small>Relative yaw</small><strong id="yaw">—</strong></div>
<div><small>Est. travel</small><strong id="distance">—</strong></div>
<div><small>Sensor polls</small><strong id="polls">—</strong></div>
<div><small>Decisions</small><strong id="decisions">—</strong></div>
</section>
<section class="grid">
<article>
<div class="row"><h2>Cadence network</h2><small id="n">Awaiting activations</small></div>
<canvas id="scene" aria-label="Projected neuron activations by population and recorded index"></canvas>
<div class="legend"><span style="--dot:#7de5ca">Input</span><span style="--dot:#81b5ff">Internal</span>
<span style="--dot:#ffb46e">Motor</span></div>
<div id="caption">Dot size and brightness show absolute activation. Positions are a schematic projection.</div>
</article>
<aside><div class="row"><h2>Latest choice</h2><small id="time">—</small></div>
<strong id="choice">—</strong><p id="reason">Awaiting decision</p>
<hr><h2>Motor probabilities</h2><div id="bars"></div><hr>
<div class="row"><small>Reward</small><span id="reward">—</span></div>
<div class="row"><small>Changed weights</small><span id="changed">—</span></div>
</aside>
</section>
<footer>Displays the latest host observations and decision. Probabilities describe sampled choices. A hold can prevent a wheel pulse. Changes in weights alone do not establish progress.</footer>
</main>
<script>
const $=id=>document.getElementById(id)
const text=(id,value)=>$(id).textContent=value
const fmt=(x,d=0,unit='')=>Number.isFinite(x)?x.toFixed(d)+unit:'—'
const names=['Forward','Left','Right','Stop']
for(let i=0;i<4;i++){
  const d=document.createElement('div')
  d.style.margin='7px 0 14px'
  d.innerHTML='<div class="row"><span>'+names[i]+'</span><span id="p'+i+'">—</span></div>'+
              '<div class="bar"><i id="b'+i+'"></i></div>'
  $('bars').append(d)
}
// Indices come from the policy's Cadence connectome. Each dot corresponds
// to one recorded activation. No derived or animated firing values.
const groups=[[0,44,'Inputs'],[44,76],[76,100],[100,124],[128,136],
              [136,180],[180,224],[224,268],[124,128,'Motor']]
const canvas=$('scene'),ctx=canvas.getContext('2d')
let latest={},connected=false
function paint(){
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(2,devicePixelRatio||1)
  if(!w||!h)return
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)
  }
  ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h)
  const activity=latest.activity||[]
  const compact=w<590
  const scale=Math.min(w/740,h/320)
  const gap=(w-92*scale)/8
  const mid=h*.48, spread=Math.min(h*.66,222*scale)
  ctx.textAlign='center'
  groups.forEach(([start,end,label],g)=>{
    const motor=start===124, color=motor?'#ffb46e':start===0?'#7de5ca':'#81b5ff'
    const cx=46*scale+g*gap,cy=mid+(g-4)*5*scale
    const height=spread*(motor?.78:1),depth=30*scale
    const base=cy+height/2
    ctx.strokeStyle='#426074';ctx.globalAlpha=.6;ctx.lineWidth=1
    ctx.beginPath();ctx.moveTo(cx-depth,base-7*scale);ctx.lineTo(cx+depth,base+7*scale)
    ctx.lineTo(cx+depth,base-height+7*scale);ctx.lineTo(cx-depth,base-height-7*scale)
    ctx.closePath();ctx.stroke()
    const cols=motor?1:Math.ceil((end-start)/11)
    const rows=Math.ceil((end-start)/cols)
    for(let j=start;j<end;j++){
      const col=(j-start)%cols,row=Math.floor((j-start)/cols)
      const z=cols===1?0:2*col/(cols-1)-1
      const size=1+.12*z
      const x=cx+z*depth*.72
      const y=cy+((row+.5)/rows-.5)*height*size*.87+z*5*scale
      const value=activity[j]
      const magnitude=Number.isFinite(value)?Math.min(1,Math.abs(value)):0
      const intensity=Math.sqrt(magnitude)
      const r=(motor?6+6*intensity:2.5+3.2*intensity)*size*scale
      ctx.fillStyle=color;ctx.globalAlpha=.16+.84*intensity
      ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill()
      if(intensity>.2){
        ctx.globalAlpha=.13*intensity
        ctx.beginPath();ctx.arc(x,y,r*1.8,0,2*Math.PI);ctx.fill()
      }
    }
    ctx.globalAlpha=1;ctx.fillStyle=color
    ctx.font=(compact?'10':'12')+'px system-ui'
    const code=start+'–'+(end-1)
    const stagger=compact&&g%2?16:0
    ctx.fillText(label||code,cx,base+26+stagger)
    if(label&&!compact)ctx.fillText(code,cx,base+42)
  })
  if(!activity.length){
    ctx.fillStyle='#0f202def';ctx.fillRect(0,h/2-22,w,44)
    ctx.fillStyle='#cbe3ec';ctx.font='14px system-ui'
    ctx.fillText('Waiting for the first activation snapshot',w/2,h/2+5)
  }
}
function update(s){
  latest=s
  const phase=s.phase||'Waiting for USER'
  text('phase',phase);$('phase').className=phase==='Live'?'live':''
  text('link','Local viewer · Read only')
  text('cm',fmt(s.cm,1,' cm'));text('yaw',fmt(s.yaw,2,'°'))
  text('distance',fmt(s.distance,2,' cm'));text('polls',fmt(s.polls))
  text('decisions',fmt(s.decisions));text('time',fmt(s.elapsed_ms/1000,1,' s'))
  text('choice',s.choice||'—');text('reason',s.reason||'Awaiting decision')
  text('reward',fmt(s.reward,3));text('changed',fmt(s.changed))
  text('n',s.activity?.length===268?'268 neurons':'Awaiting activations')
  for(let i=0;i<4;i++){
    const p=s.probabilities?.[i]
    text('p'+i,Number.isFinite(p)?fmt(p*100,1,'%'):'—')
    $('b'+i).style.width=Number.isFinite(p)?Math.min(100,Math.max(0,p*100))+'%':'0'
  }
  paint()
}
async function poll(){
  try{
    const r=await fetch('/state',{cache:'no-store',signal:AbortSignal.timeout(1500)})
    if(!r.ok)throw Error('Unavailable')
    update(await r.json());connected=true
    if(latest.phase==='Stopped'||latest.phase==='Interrupted'){
      text('link','Final frame · Read only')
      return
    }
  }catch{
    text('phase',connected?'Last received frame':'Viewer disconnected')
    $('phase').className=''
    text('link','Local stream unavailable')
  }
  setTimeout(poll,connected?175:750)
}
window.onresize=paint
paint();poll()
</script>
</html>""".encode("utf-8")
