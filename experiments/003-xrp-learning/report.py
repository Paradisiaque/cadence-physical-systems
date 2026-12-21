"""Build the self-contained study replay from de-identified observations."""
import json


def _scores(label, records, target, online, rule=False):
    cells = []
    for key in (online, "frozen", "repeat", "rule"):
        voters = [r for r in records if r.get(key) is not None]
        hits = sum(r[key] == r[target] for r in voters)
        text = f"{hits}/{len(voters)} <small>{hits / len(voters):.1%}</small>" if voters else "—"
        if key == "rule" and not rule:
            text = "n/a"
        cells.append(f"<td>{text}</td>")
    return f"<tr><th>{label}</th>{''.join(cells)}</tr>"


def render(rows, feedback, holds, summary):
    """Return portable HTML. Keep only relative timing and public measurement fields."""
    if not rows:
        raise ValueError("A replay requires at least one observation.")
    forecasts = [r["forecast"] for r in rows]
    paired = [f for f in forecasts if f["predicted"] is not None]
    changes = [f for f in paired if f["repeat"] != f["band"]]
    turns = [m["learning"] for m in feedback]
    scores = (_scores("Next range", paired, "band", "predicted")
              + _scores("Band changes only", changes, "band", "predicted")
              + _scores("Yaw direction", turns, "actual", "prediction", True))
    samples = []
    for r, f in zip(rows, forecasts):
        s = r["reading"]
        samples.append([r["elapsed_ms"], s["cm"], s["yaw"], f["forecast"], f["updates"],
                        f["segment"], f["changed"]])
    events = []
    for m in feedback:
        learn = m["learning"]
        events.append(dict(t=m["elapsed_ms"], action=m["decision"]["choice"],
                           before=m["before"]["cm"], after=m["after"]["cm"],
                           yaw=m["yaw_delta"], counts=m["counts"], drive=m["drive_ms"],
                           forecast=learn["prediction"], actual=learn["actual"],
                           changed=learn["changed_weights"]))
    reasons = {"Travel budget", "Unstable range", "Unqualified turn",
               "Unqualified prediction", "Delayed decision"}
    diagnosis = summary.get("holds", {})
    cases = {r["seq"]:r for r in diagnosis.get("details",[])}
    for m in holds:
        reason = m.get("reason")
        detail = cases.get(m.get("seq"))
        text = reason if reason in reasons else "Turn withheld"
        if detail:
            text = (f'{m["decision"]["choice"].capitalize()} withheld · Reference '
                    f'{detail["reference_cm"]:.2f} cm · Latest echo {m["reading"]["cm"]:.2f} cm · '
                    f'Spread across six readings {detail["recent_span_cm"]:.2f} cm')
        events.append(dict(t=m["elapsed_ms"], action="hold",reason=text))
    events.sort(key=lambda e: e["t"])
    payload = json.dumps([samples, events], separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    context = ""
    if diagnosis.get("last_after_cm") and diagnosis.get("next_seven_median_cm"):
        context = (f'<section><h2>Why did the wheels stop?</h2><p>The last turn set the reference to '
                   f'<strong>{diagnosis["last_after_cm"]:.2f} cm</strong>. The median of the next seven echoes '
                   f'was <strong>{diagnosis["next_seven_median_cm"]:.2f} cm</strong>. Of the '
                   f'{diagnosis["range_holds"]} range holds, '
                   f'{diagnosis["consistent_windows_disagreeing_with_anchor"]} had six steady readings '
                   f'that disagreed with the reference. The wheels ran for {summary["drive_ms"]} ms '
                   f'in total. The estimated axle travel was {summary["estimated_axle_arc_cm"]:.2f} cm.</p></section>')
    return (_PAGE.replace("@SCORES@", scores)
            .replace("@CONTEXT@", context)
            .replace("@END@",str(summary.get("duration_ms",samples[-1][0])))
            .replace("@SAMPLES@", f"{len(rows):,}").replace("@TURNS@", str(len(turns)))
            .replace("@HOLDS@", str(len(holds))).replace("@UPDATES@", str(forecasts[-1]["updates"]))
            .replace("@YAW@", str(sum(r["changed_weights"] > 0 for r in turns)))
            .replace("@LESSONS@", str(sum(r["accepted"] for r in turns)))
            .replace("@DATA@", payload))


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Cadence · XRP learning study</title>
<style>
:root{color-scheme:dark;--bg:#08131c;--panel:#10202d;--text:#f2f8ff;--dim:#aec1d1;--line:#284050;--teal:#65e5ce;--gold:#ffc47e}
*{box-sizing:border-box}body{margin:auto;padding:32px 5%;max-width:1320px;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,.row,.stats,.legend,.bar{display:flex;align-items:center;gap:15px;flex-wrap:wrap}
header,.row,.stats{justify-content:space-between}header{color:var(--teal);text-transform:uppercase;letter-spacing:.15em;font-weight:700;font-size:12px}
h1,h2,p{margin:0}h1{font-size:clamp(30px,4vw,50px);line-height:1.2;letter-spacing:-.045em;margin:18px 0 8px}
h2{font-size:20px;letter-spacing:-.02em}p,small,.legend,.stats,th{color:var(--dim)}
section{padding:clamp(14px,2vw,26px);margin:20px 0;background:var(--panel);border:1px solid var(--line);border-radius:15px}
.stats{font-size:13px;margin:19px 0 10px}.stats b{display:block;font-size:24px;font-weight:540;color:var(--text);line-height:1.3}
.legend,small{font-size:13px}.teal,time{color:var(--teal)}.gold{color:var(--gold)}
canvas{display:block;width:100%;height:245px;cursor:crosshair;margin:12px 0}
button,select{font:inherit;font-size:14px;color:var(--text);background:transparent;border:1px solid #506779;border-radius:7px;padding:6px 13px;cursor:pointer}
button:hover,select:hover,button[aria-current=true],#play{color:var(--bg);background:var(--teal);border-color:var(--teal)}
#play{min-width:78px;font-weight:600}input{accent-color:var(--teal);flex:1;min-width:100px}time{font-weight:600}
#events{display:flex;gap:7px;flex-wrap:wrap;margin:14px 0}#detail{display:block;border-left:3px solid var(--gold);padding:5px 13px;margin-top:14px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;margin:12px 0;white-space:nowrap}
th,td{border-bottom:1px solid var(--line);padding:12px 10px;font-weight:500}th:first-child{text-align:left;padding-left:0}
td:nth-child(2){color:var(--teal)}td small{display:inline-block;min-width:57px}
h2+p,p+p{margin-top:9px}footer{padding-bottom:22px}
@media(max-width:670px){body{padding:20px 4%}.stats{display:grid;grid-template-columns:1fr 1fr}.stats b{font-size:19px}.bar{gap:9px}.bar input{order:4;flex-basis:100%}.legend{gap:9px}}
</style></head><body>
<header><span>Cadence / Physical systems</span><span>03 · Bluetooth study · Offline replay</span></header>
<h1>What did the XRP learn?</h1>
<p>A supervised steering study with @SAMPLES@ sonar observations, @TURNS@ completed turns and @HOLDS@ holds. The steering weights stayed fixed while two separate predictors learned from sensor feedback.</p>
<section>
<div class="row"><h2>Sonar over time</h2><div class="legend"><span class="teal">● Range</span><span class="gold">L / R Turn</span><span>H Hold</span><span>– – Band edges</span></div></div>
<div class="stats"><div>Front range<b id="range"></b></div><div>Relative yaw<b id="yaw"></b></div><div>Next band forecast<b id="next"></b></div><div>Range updates so far<b id="updates"></b></div><div>Weights changed this poll<b id="changed"></b></div></div>
<canvas id="chart" role="img" aria-label="Sonar distance in centimetres against elapsed time, with turn and hold markers"></canvas>
<div class="bar"><button id="play">Play</button><select aria-label="Replay speed" id="speed"><option value="1">1×</option><option value="4" selected>4×</option><option value="12">12×</option></select>
<input type="range" id="slider" aria-label="Elapsed milliseconds" min="0" value="0" step="1">
<time id="clock"></time></div>
<small>Scrub the timeline or choose a marker below. Readings stay at the last measured sample between polls.</small>
</section>
<section><h2>Turn feedback</h2><div id="events"></div><output id="detail"></output></section>
@CONTEXT@
<section><div class="row"><h2>Prediction scores</h2><small>Full recording · correct / scored</small></div>
<div class="scroll"><table><thead><tr><th>Target</th><th>Online</th><th>Frozen</th><th>Repeat</th><th>Cue rule</th></tr></thead><tbody>@SCORES@</tbody></table></div>
<p>The range predictor changed weights on <b>@UPDATES@</b> observations. The yaw predictor accepted <b>@LESSONS@</b> lessons and changed weights on <b>@YAW@</b> of them. An update counts once even when many weights change.</p>
</section>
<footer><h2>How to read the evidence</h2>
<p id="bands"></p>
<p>Predictions precede the measured outcome. Frozen models keep their initial weights. Repeat uses the last observed class and skips cases with no prior class. The cue rule predicts left at or below −5°, right at or above +5°, and still otherwise. Measured yaw uses the opposite sign convention. A change of +0.25° or more is left, −0.25° or less is right, and smaller changes are still.</p>
<p>Turn markers use the decision sample. The detail view pairs it with the later outcome. Holds have no pulse or yaw lesson. The timeline uses regular polls, with immediate pre- and post-turn readings shown separately.</p>
<p>One short run with repeated readings cannot establish better driving or transfer to another room. Unchanged bands can favor repeat. Sonar varies with reflections and angle, and wheel slip can affect movement. The number of altered weights alone says little about accuracy.</p></footer>
<script>
const [samples,events]=@DATA@
const $=id=>document.getElementById(id), chart=$('chart'), ctx=chart.getContext('2d')
const end=@END@, origin=samples[0][1], low=origin-2, high=origin-1
const bands=['< '+low.toFixed(2)+' cm',low.toFixed(2)+' to < '+high.toFixed(2)+' cm','≥ '+high.toFixed(2)+' cm']
const time=t=>Math.floor(t/60000)+':'+(Math.floor(t/1000)%60).toString().padStart(2,'0')+'.'+Math.floor(t%1000/100)
const signed=n=>(n>0?'+':'')+n.toFixed(2)+'°'
$('bands').textContent='The first echo measured '+origin.toFixed(2)+' cm. The next echo falls into one of three bands ('+bands.join(', ')+'). Only consecutive observations within a segment are scored. The change row isolates cases where the observed band changed.'
const min=Math.floor(Math.min(low,...samples.map(r=>r[1])))-.5, max=Math.ceil(Math.max(high,...samples.map(r=>r[1])))+.5
let cursor=0, playing=false, previous=0, active=-2
$('slider').max=Math.ceil(end)
function draw(i){
 const w=chart.clientWidth,h=chart.clientHeight,dpr=Math.min(2,window.devicePixelRatio||1)
 if(w<90)return
 if(chart.width!==Math.round(w*dpr)||chart.height!==Math.round(h*dpr)){chart.width=Math.round(w*dpr);chart.height=Math.round(h*dpr)}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h)
 const x=t=>48+t/Math.max(end,1)*(w-75),y=v=>h-30-(v-min)/(max-min)*(h-64)
 function line(a,b,c,d,color){ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(c,d);ctx.stroke()}
 ctx.font='12px system-ui';ctx.textAlign='right';ctx.fillStyle='#aec1d1';ctx.fillText('cm',36,17)
 for(let a=0;a<=4;a++){const v=min+a*(max-min)/4;line(48,y(v),w-27,y(v),'#284050');ctx.fillText(v.toFixed(2),42,y(v)+4)}
 ctx.textAlign='center'
 const n=Math.max(1,Math.floor((w-75)/90))
 for(let a=0;a<=n;a++){const v=a*end/n;ctx.fillText(time(v).slice(0,-2),x(v),h-6)}
 ctx.setLineDash([4,4]);for(const v of [low,high])line(48,y(v),w-27,y(v),'#839eb0')
 ctx.setLineDash([])
 for(const e of events){const a=x(e.t);const held=e.action==='hold';line(a,24,a,h-30,held?'#839eb055':'#ffc47e60');ctx.fillStyle=held?'#aec1d1':'#ffc47e';ctx.fillText(e.action[0].toUpperCase(),a,16)}
 ctx.strokeStyle='#65e5ce';ctx.lineWidth=1.6;ctx.beginPath()
 samples.forEach(([t,v,,,,segment],j)=>{if(j&&segment===samples[j-1][5])ctx.lineTo(x(t),y(v));else ctx.moveTo(x(t),y(v))})
 ctx.stroke();ctx.lineWidth=1
 line(x(cursor),24,x(cursor),h-30,'#fff')
 ctx.beginPath();ctx.arc(x(samples[i][0]),y(samples[i][1]),4.5,0,2*Math.PI);ctx.fillStyle='#fff';ctx.fill()
}
function seek(t){
 cursor=Math.max(0,Math.min(end,t));$('slider').value=cursor
 const i=Math.max(0,samples.findLastIndex(s=>s[0]<=cursor)), s=samples[i]
 $('clock').textContent=time(cursor)+' / '+time(end)
 $('range').textContent=s[1].toFixed(2)+' cm';$('yaw').textContent=signed(s[2]-samples[0][2])
 $('next').textContent=bands[s[3]];$('updates').textContent=s[4];$('changed').textContent=s[6]
 const k=events.findLastIndex(e=>e.t<=cursor)
 if(k!==active){
   active=k
   buttons.forEach((b,j)=>b.setAttribute('aria-current',j===k?'true':'false'))
   const e=events[k]
   $('detail').textContent=!e?(events.length?'Choose a turn or hold to inspect its outcome.':'No completed turns or holds recorded.'):
    time(e.t)+' · '+(e.action==='hold'?'Held · '+e.reason:
    e.action+' for '+e.drive+' ms · Sonar '+e.before.toFixed(2)+' → '+e.after.toFixed(2)+' cm · Encoders L / R '+e.counts.join(' / ')+
    ' · Yaw '+signed(e.yaw)+' · Predicted '+e.forecast+' · Measured '+e.actual+' · '+e.changed+' yaw weights changed')
 }
 draw(i)
}
let request
function pause(){playing=false;cancelAnimationFrame(request);$('play').textContent='Play'}
function tick(t){
 if(!playing)return
 seek(cursor+Math.max(0,t-previous)*Number($('speed').value));previous=t
 if(cursor>=end)pause();else request=requestAnimationFrame(tick)
}
$('play').onclick=()=>{if(playing)return pause();if(cursor>=end)seek(0);playing=true;$('play').textContent='Pause';previous=performance.now();request=requestAnimationFrame(tick)}
$('slider').oninput=e=>{pause();seek(Number(e.target.value))}
chart.onclick=e=>{pause();seek((e.offsetX-48)/(chart.clientWidth-75)*end)}
const buttons=events.map(e=>{
 const b=document.createElement('button');b.textContent=time(e.t)+' '+e.action
 b.onclick=()=>{pause();seek(e.t)};$('events').append(b);return b
})
window.addEventListener('resize',()=>seek(cursor))
seek(0)
</script></body></html>
"""
