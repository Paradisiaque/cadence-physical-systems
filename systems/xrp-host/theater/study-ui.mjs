import {createSensorScene} from './sensor-scene.mjs'

const $=id=>document.getElementById(id)
const write=(id,value)=>$(id).textContent=value??'—'
const number=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'—'
const count=n=>Number.isFinite(n)?n.toLocaleString('en-US'):'—'
const title=s=>s?s[0].toUpperCase()+s.slice(1):'—'
const map=$('map'), context=map.getContext('2d')
let scene, graph, delta, current, painted=0

try {scene=createSensorScene($('scene'))}
catch {write('scene','3D display unavailable')}
const tabs=document.querySelectorAll('[data-layer]')
for(const tab of tabs) tab.onclick=()=>{
  scene?.setLayer(tab.dataset.layer)
  for(const button of tabs) button.setAttribute('aria-pressed',button===tab)
}

// Equal scale in x and y. Keep every echo in its original local coordinates.
function drawMap(){
  if(!current) return
  const {x,y,bearing,path,points}=current.map
  const w=map.clientWidth, h=map.clientHeight, ratio=Math.min(devicePixelRatio||1,2)
  if(w<100||h<100) return
  map.width=Math.round(w*ratio); map.height=Math.round(h*ratio)
  const c=context
  c.setTransform(ratio,0,0,ratio,0,0)
  const far=Math.max(70,...points.map(p=>p[1]))
  const top=10*Math.ceil(far/10)
  const scale=Math.min((h-55)/top,(w-50)/60), bottom=h-28
  const X=a=>w/2+a*scale, Y=b=>bottom-b*scale
  function line(a,b,u,v,color,width=1){
    c.beginPath(); c.moveTo(a,b); c.lineTo(u,v)
    c.strokeStyle=color; c.lineWidth=width; c.stroke()
  }
  function dot(a,b,size,color){
    c.beginPath(); c.arc(X(a),Y(b),size,0,2*Math.PI); c.fillStyle=color; c.fill()
  }
  const step=scale>=3?10:20
  c.font='11px Inter, sans-serif'; c.textAlign='center'
  for(let i=0;i<=top;i+=step){
    line(44,Y(i),w-12,Y(i),'#1c2b41')
    c.fillStyle='#8ea4be'; c.fillText(i+' cm',23,Y(i)+4)
  }
  const side=Math.floor((w/2-50)/(scale*step))
  for(let i=-side;i<=side;i++){
    const u=X(i*step)
    line(u,Y(top),u,bottom,i===0?'#37485e':'#1c2b41')
    c.fillText(i*step+'',u,h-8)
  }
  for(const [a,b] of points) dot(a,b,2.7,'#53e7cd77')
  const last=points.at(-1)
  if(last && Number.isFinite(current.row.cm)){
    c.setLineDash([4,4])
    line(X(x),Y(y),X(last[0]),Y(last[1]),'#5cebd7aa',1.4)
    c.setLineDash([])
    dot(...last,9,'#53e7cd24'); dot(...last,4,'#79fff0')
  }
  c.beginPath()
  for(const [a,b] of path) c.lineTo(X(a),Y(b))
  c.strokeStyle='#ffad73'; c.lineWidth=3; c.stroke()
  c.save(); c.translate(X(x),Y(y)); c.rotate(bearing*Math.PI/180)
  c.beginPath(); c.moveTo(0,-11); c.lineTo(7,6); c.lineTo(0,3); c.lineTo(-7,6)
  c.closePath(); c.fillStyle='#ffad73'; c.fill(); c.restore()
}
new ResizeObserver(drawMap).observe(map)

function turns(moves,hold){
  const m=moves.at(-1)
  const event=hold && hold.elapsed_ms>(m?.elapsed_ms??-1)?hold:m
  const detail=event?.reason?'Held · '+event.reason:title(event?.choice)+' turn'
  write('feedback',Number.isFinite(event?.elapsed_ms)?detail+' at '+number(event.elapsed_ms/1000)+' s. ':'')
  write('count',moves.length+' / 12 turns')
  write('direction',title(m?.choice))
  write('counts',m?.counts.length===2?m.counts.join(' / '):'—')
  write('yaw',Number.isFinite(m?.yaw_delta)?(m.yaw_delta>0?'+':'')+number(m.yaw_delta,2)+'°':'—')
  write('prediction',title(m?.prediction))
  write('actual',title(m?.actual))
  write('accepted',m?.accepted==null?'—':m.accepted?'Accepted':'Skipped')
  write('yawWeights',count(m?.changed_weights))
  $('history').replaceChildren(...Array.from({length:12},(_,i)=>{
    const cell=document.createElement('span'), turn=moves[i]
    cell.textContent=turn?({left:'↶',right:'↷'}[turn.choice]??'·'):i+1
    if(turn){
      cell.className=turn.accepted?'recorded':'pending'
      cell.title='Turn '+(i+1)+' · '+number(turn.elapsed_ms/1000)+' s · '+title(turn.choice)+' · '+number(turn.yaw_delta,2)+'° · Predicted '+title(turn.prediction)+' · Measured '+title(turn.actual)
      cell.setAttribute('aria-label',cell.title)
    }
    return cell
  }))
}

function render(d){
  current=d
  const {row,map,elapsed,frame,summary:s,origin}=d
  const seconds=Math.floor(elapsed)
  write('elapsed',Math.floor(seconds/60)+':'+String(seconds%60).padStart(2,'0'))
  $('progress').max=d.duration||300
  write('studyLength',d.duration===60?'/ 1:00':'/ 5:00')
  $('progress').value=elapsed
  write('cm',number(row.cm)+' cm')
  write('bearing',number((map.bearing+180)%360-180,2)+'°')
  write('position',number(map.x,2)+' / '+number(map.y,2))
  write('line',number(row.left,2)+' / '+number(row.right,2))
  drawMap(); turns(d.turns,d.hold)
  if(d.graph){ graph=d.graph; delta=d.delta }
  const low=number(origin-2,2), high=number(origin-1,2)
  const labels=['< '+low+' cm',low+' to < '+high+' cm','≥ '+high+' cm']
  write('forecast',labels[s?.forecast])
  write('correct',s?.correct==null?'—':s.correct?'Match':'Miss')
  write('updates',count(s?.updates))
  write('changed',count(s?.changed))
  if(Number.isFinite(origin))
    write('thresholds','First echo '+number(origin,2)+' cm · Band boundaries '+low+' and '+high+' cm · Forecasts are observational.')
  write('trace',frame?'Frame '+count(s.seq)+' · '+number(s.cm)+' cm · '+frame.steps+' steps · '+number(s.settle_ms)+' ms':'Waiting for a Cadence trace')
  try {scene?.update(graph,frame?{...frame,delta}:null)}
  catch {graph=null;write('trace','Network trace unavailable')}
}

function status(text){
  write('status',text)
  $('status').classList.toggle('live',text==='Live')
}
async function refresh(){
  try{
    const response=await fetch('/state'+(graph?'?v='+encodeURIComponent(graph.version):''),{
      cache:'no-store',signal:AbortSignal.timeout(2000)
    })
    if(!response.ok) throw Error()
    const data=await response.json()
    if(!data.row){status('Waiting');return}
    if(current?.elapsed!==data.elapsed || !graph || current?.turns.length!==data.turns.length || painted!==data.frame?.frame){
      render(data); painted=data.frame?.frame
    }
    status(data.elapsed>=(data.duration||300)?'Complete':data.age>1.5?'Stale':data.frame?'Live':'Waiting')
  }catch {status('Offline')}
  finally {setTimeout(refresh,document.hidden?1500:350)}
}
turns([])
refresh()
