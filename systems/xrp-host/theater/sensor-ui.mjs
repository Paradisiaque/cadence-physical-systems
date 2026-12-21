import {createSensorScene} from './sensor-scene.mjs'
import {createSonarMap} from './sonar-map.mjs'
const $=id=>document.getElementById(id)
const show=(id,v)=>{$(id).textContent=v}
const fmt=n=>n.toLocaleString('en-US')
let tracking=false,bands=['Near','Middle','Far']
const press=(button,v)=>button.setAttribute('aria-pressed',v)
const scene=createSensorScene($('scene'))
const updateMap=createSonarMap($('mapCanvas'),$('echoTip'))
let graph,delta,view,data,key,filter='all',layer='activity',mode='learn',lastMode='learn',pending=false
let hovering=null,scanSnapshot=null
const number=(n,k=2)=>n==null?'—':n.toFixed(k)
const teal='#57e8d4',purple='#ad94fa',blue='#74bffe',orange='#ffa26d'
const rows=()=>data?.samples||[]
function layout(name){
 document.body.dataset.layout=name
 $('stage').hidden=name==='map'
 $('sonar').hidden=!tracking||name==='brain'
 for(const b of document.querySelectorAll('#layouts button'))press(b,b.dataset.layout===name)
}
function configureTracking(enabled){
 if(enabled===tracking)return
 tracking=enabled
 document.body.classList.toggle('tracking',tracking)
 const title=tracking?'Brain & sonar':'Sensor stream'
 document.title='Cadence · '+title
 show('streamTitle',title)
 show('sensorTitle',tracking?'Target 10–12 cm':'Live sensors')
 show('guideTitle',tracking?'Map nearby objects':'Test continuous learning')
 $('preview').hidden=$('trackingGuide').hidden=$('mapGuide').hidden=$('layouts').hidden=!tracking
 $('legacyGuide').hidden=$('legacyInputs').hidden=tracking
 layout(tracking?'split':'brain')
 const labels=tracking?['0','10','12','22+ cm']:['0','25','35','60+ cm']
 document.querySelectorAll('#labels span').forEach((el,i)=>el.textContent=labels[i])
 bands=tracking?['Below','In range','Above']:['Near','Middle','Far']
 const ranges=tracking?['< 10 cm','10–12 cm','> 12 cm']:['< 25 cm','25 to < 35','≥ 35 cm']
 document.querySelectorAll('.bands>div').forEach((el,i)=>{
   el.firstChild.textContent=bands[i]
   el.querySelector('small').textContent=ranges[i]
 })
 $('tip').hidden=true
}
function graphContext(el){
 const ratio=Math.min(2,devicePixelRatio||1),w=el.clientWidth,h=el.clientHeight
 if(w<1||h<1)return
 el.width=Math.round(w*ratio);el.height=Math.round(h*ratio)
 const c=el.getContext('2d')
 c.scale(ratio,ratio)
 return [c,w,h]
}
function drawPlot(){
 const samples=rows()
 for(const k of ['left','right']){
  const [c,w,h]=graphContext($(k+'line'))
  const mid=samples.reduce((a,b)=>a+b[k],0)/samples.length
  const d=Math.max(.007,...samples.map(s=>Math.abs(mid-s[k])))*1.18
  c.beginPath()
  samples.forEach((p,i)=>c.lineTo(w*(1+(i+1-samples.length)/99),h/2-(p[k]-mid)*h/(2*d)))
  c.strokeStyle=k==='left'?blue:purple;c.lineWidth=1.4;c.stroke()
 }
 const [c,w,h]=graphContext($('distance'))
 const peak=Math.max(0,...samples.map(p=>p.cm))
 const ceil=tracking?(peak<=22?22:Math.ceil(peak/10)*10):Math.max(60,Math.ceil(peak/20)*20)
 const end=w-8,base=h-7,top=8
 const x=i=>end+(i+1-samples.length)*(end-35)/99,y=v=>base-v*(base-top)/ceil
 c.font='10.5px Inter,sans-serif';c.textAlign='right';c.textBaseline='middle'
 let ticks=ceil===60?[0,25,35,60]:[0,Math.round(ceil/2),ceil]
 if(tracking){
   const span=y(10)-y(12)
   c.fillStyle='#53e7cd25'
   c.fillRect(34,y(12),w-34,Math.max(1,span))
   c.strokeStyle='#53e7cd88';c.setLineDash([4,5])
   for(const t of [10,12]){
     c.beginPath();c.moveTo(34,y(t));c.lineTo(w,y(t));c.stroke()
   }
   // Collapse the two tick labels when the full sonar range would overlap them.
   ticks=span>=13?[0,10,12,ceil]:base-y(11)>=14?[0,11,ceil]:[0,ceil/2,ceil]
 }
 ticks.forEach(t=>{
   c.fillStyle='#899db6';c.fillText(t,23,y(t))
   if(tracking&&t>=10&&t<=12)return
   c.strokeStyle='#24354b';c.setLineDash(t===25||t===35?[4,5]:[])
   c.beginPath();c.moveTo(34,y(t));c.lineTo(w,y(t));c.stroke()
 })
 c.setLineDash([])
 if(!samples.length)return
 const fill=c.createLinearGradient(0,0,0,h)
 fill.addColorStop(0,'#30ead238');fill.addColorStop(1,'#30ead203')
 c.beginPath();samples.forEach((r,i)=>c.lineTo(x(i),y(r.cm)))
 c.strokeStyle=teal;c.lineWidth=2;c.lineJoin='round';c.stroke()
 c.lineTo(end,base);c.lineTo(x(0),base);c.closePath();c.fillStyle=fill;c.fill()
 samples.forEach((r,i)=>{
   if(r.changed){
     c.fillStyle=purple;c.save();c.translate(x(i),base-3);c.rotate(Math.PI*.25);c.fillRect(-3,-3,6,6);c.restore()
   }
   if(r.predicted!=null&&r.predicted!==r.band){
     c.fillStyle=orange;c.beginPath();c.arc(x(i),y(r.cm),3.5,0,Math.PI*2);c.fill()
   }
 })
 const p=y(samples.at(-1).cm)
 c.fillStyle=teal;c.beginPath();c.arc(end,p,3,0,Math.PI*2);c.fill()
 c.fillStyle='#58ffdc33';c.beginPath();c.arc(end,p,7,0,Math.PI*2);c.fill()
 if(hovering!=null){
   const i=Math.round((hovering-end)*99/(end-35))+samples.length-1
   const tip=$('tip'),r=samples[i]
   tip.hidden=!r
   if(r){
    c.strokeStyle='#9ab0cf77';c.lineWidth=1;c.beginPath();c.moveTo(x(i),top);c.lineTo(x(i),base);c.stroke()
    tip.textContent=number(r.cm,tracking?2:1)+' cm · '+(r.predicted==null?'First sample':'Predicted '+bands[r.predicted])+' · '+fmt(r.changed)+' changes'
    tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,x(i)+6))+'px'
   }
 }
}
$('distance').onpointermove=e=>{hovering=e.offsetX;drawPlot()}
$('distance').onpointerleave=()=>{hovering=null;$('tip').hidden=true;drawPlot()}
new ResizeObserver(()=>drawPlot()).observe($('distance'))
function scores(){
 const r=data?.stats?.[filter]
 for(const k of ['predicted','frozen','repeat']){
  const pct=r?.n?100*r[k]/r.n:0
  $(k).querySelector('i').style.width=pct+'%'
  $(k).querySelector('b').textContent=r?.n?Math.round(pct)+'%':'—'
  $(k).title=r?.n?r[k]+' correct out of '+r.n:'No comparisons yet'
 }
 const n=r?.n||0
 show('samplecount',filter==='all'?n+' forecasts · '+(data?.stats?.changes?.n||0)+' band changes':n?n+' crossings in the latest '+rows().length+' readings':'Waiting for a change of band')
}
function caption(){
 const d=data||{}
 const s=layer==='activity'?'281 neurons · 8,368 synapses':layer==='chassis'?'Drag to rotate · Scroll to zoom':
   d.delta_seq?'Last weight update · Sample '+fmt(d.delta_seq):'No weights changed yet'
 show('sceneinfo',s)
}
function live(d){
 configureTracking(d.tracking===true)
 data=d
 if(d.graph){graph=d.graph;delta=d.delta}
 const r=d.row, ok=!!(r&&d.frame&&!d.message), paused=d.mode==='pause'
 mode=d.mode
 if(!paused)lastMode=mode
 press($('learn'),mode==='learn');press($('test'),mode==='test')
 $('pause').querySelector('span').textContent=paused?'Resume':'Pause'
 $('pause').setAttribute('aria-label',paused?'Resume sampling':'Pause sampling')
 $('toggle').setAttribute('d',paused?'M6 4l9 6-9 6z':'M7 4v12M13 4v12')
 $('error').hidden=ok
 show('error',d.message||'Connecting to the XRP…')
 const link=d.transport==='ble'?' · Bluetooth':d.transport==='usb'?' · USB':''
 show('status',ok?'Live'+link:d.offline?'Offline':paused?'Paused':'Waiting')
 show('transportNote',ok||d.map?.live?d.transport_note||'':'')
 $('connection').classList.toggle('idle',!ok)
 const power=typeof d.powered==='boolean'?(d.powered?'on':'off'):'unknown'
 $('power').classList.toggle('powered',tracking&&d.powered===true)
 show('power',tracking?'Motor power '+power+' · Physical outputs disabled':
   ok?'Motor power off · Sensors only':'Sensors only · No motor commands')
 if(tracking){
   scanSnapshot=updateMap(d.map,d.offline,paused,link)
   $('saveScan').disabled=!scanSnapshot.points.length
   $('resetScan').disabled=pending||!key
   const action=ok&&['Hold','Stop','Approach','Wait'].includes(d.proposal)?d.proposal:'Wait'
   show('proposal',action)
   $('proposal').dataset.action=action
 }
 const readings=fmt(d.seq)+(d.seq===1?' reading':' readings')
 const updates=fmt(d.updates||0)+(d.updates===1?' update':' updates')
 show('save',readings+' · '+(d.updates?updates+' saved locally':'Local recording'))
 show('cm',number(r?.cm,tracking?2:1));show('left',number(r?.left,3));show('right',number(r?.right,3))
 show('band',ok?bands[r.band]:'—')
 $('band').dataset.band=ok?r.band:''
 $('pointer').style.display=ok?'block':'none'
 if(ok)$('pointer').style.left=Math.min(100,100*r.cm/(tracking?22:60))+'%'
 const a=rows(),dt=a.length>1?(Date.parse(a.at(-1).time)-Date.parse(a[0].time))/1000:0
 show('hz',dt&&ok?number((a.length-1)/dt,1)+' Hz':'— Hz')
 show('span',dt?'Last '+number(dt,1)+' s':'')
 show('result',r?.correct==null?'Awaiting sample':r.correct?'Last forecast correct':'Last forecast missed')
 $('result').className=r?.correct==null?'':r.correct?'hit':'miss'
 document.querySelectorAll('.bands>div').forEach((el,i)=>el.classList.toggle('active',r?.forecast===i))
 show('settle',ok?number(r.settle_ms,1)+' ms · '+r.steps+' steps':'—')
 show('updates',fmt(d.updates||0))
 show('edges',delta?.length?fmt(delta.filter(x=>x!==0).length)+' / 8,368':'—')
 const learning=tracking?'Cadence learns to forecast the next reading. Shading marks 10–12 cm.':'Power off · Hold a flat target at 19, 30 and 44 cm for five seconds each.'
 show('hint',mode==='test'?'Weights held fixed. Repeat the same target sequence.':paused?'Sampling is paused. Resume to start a new sequence.':learning)
 scores();caption();drawPlot()
 if(!ok){scene.clear();view=null;return}
 if(view!==d.seq&&graph){
   scene.update(graph,{...d.frame,delta});view=d.seq
 }
}
async function poll(){
 const start=performance.now()
 try{
  if(!key)key=(await (await fetch('/session')).json()).key
  const response=await fetch('/stream?v='+(graph?.version??''),{signal:AbortSignal.timeout(2500)})
  if(!response.ok)throw Error('Stream unavailable')
  live(await response.json())
 }catch(error){
  key=null;graph=null;view=null;scene.clear()
  console.error(error)
  live({mode,tracking,seq:data?.seq||0,updates:data?.updates||0,offline:true,message:'Stream unavailable. Check the local sensor lab.'})
 }
 setTimeout(poll,Math.max(40,(key?182:1400)-(performance.now()-start)))
}
async function setMode(value){
 if(pending||!key)return
 pending=true
 $('resetScan').disabled=true
 try{
  const r=await fetch('/mode',{method:'POST',headers:{'Content-Type':'application/json','X-Stream-Key':key},body:JSON.stringify({mode:value})})
  if(!r.ok)throw Error('Mode request failed')
 }catch{
   key=null
   if(value==='reset-map')show('mapStatus','Scan reset unconfirmed. Reconnecting…')
   else{$('error').hidden=false;show('error','Could not change mode. Reconnecting…')}
 }
 finally{pending=false}
}
$('resetScan').onclick=()=>setMode('reset-map')
$('saveScan').onclick=()=>{
 if(!tracking||!scanSnapshot?.points.length)return
 const exported_at=new Date().toISOString()
 const snapshot={exported_at,units:{yaw:'degrees',cm:'centimeters'},
   convention:'Fixed origin. Zero points up along the initial heading. Bearings increase clockwise. Unmeasured directions are unknown.',
   point_columns:['bearing_degrees','distance_cm'],...scanSnapshot}
 const url=URL.createObjectURL(new Blob([JSON.stringify(snapshot,null,2)+'\n'],{type:'application/json'}))
 const download=document.createElement('a')
 download.href=url
 download.download='xrp-sonar-'+exported_at.replace(/[:.]/g,'-')+'.json'
 download.click()
 setTimeout(()=>URL.revokeObjectURL(url),30000)
}
for(const b of document.querySelectorAll('#layouts button'))b.onclick=()=>layout(b.dataset.layout)
$('learn').onclick=()=>setMode('learn');$('test').onclick=()=>setMode('test')
$('pause').onclick=()=>setMode(mode==='pause'?lastMode:'pause')
$('mapHelp').onclick=$('help').onclick=()=>$('guide').showModal()
$('reset').onclick=()=>scene.reset()
$('orbit').onclick=()=>scene.setOrbit($('orbit').getAttribute('aria-pressed')!=='true')
$('scene').addEventListener('sensororbit',e=>press($('orbit'),e.detail.enabled))
for(const el of document.querySelectorAll('[data-layer]'))el.onclick=()=>{
 layer=el.dataset.layer;scene.setLayer(layer)
 for(const b of document.querySelectorAll('[data-layer]'))press(b,b===el)
 const labels=layer==='changes'?['Increase','Decrease']:['Sensor input','Memory','Output']
 $('legend').hidden=layer==='chassis'
 $('legend').classList.toggle('changes',layer==='changes')
 $('legend').replaceChildren(...labels.map(t=>Object.assign(document.createElement('span'),{textContent:t})))
 caption()
}
for(const id of ['all','transitions'])$(id).onclick=()=>{
 filter=id==='all'?'all':'changes'
 press($('all'),id==='all');press($('transitions'),id==='transitions')
 scores()
}
poll()
