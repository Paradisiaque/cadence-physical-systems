import {Scene} from './scene.mjs'
const $=id=>document.getElementById(id),canvas=$('screen')
let source='live',pack={source,frames:[]},scene,key,seq=0,paused=false,loading=true,focus=false,focusTime=0
let pos=0,rate=1,interval=0,previous=0,clock=0,lastAt=0,lastKey='',liveText='',nextPoll=0,pending=false
let orbit=!matchMedia('(prefers-reduced-motion: reduce)').matches,solo=false,yaw=-.29,pitch=-.205,zoom=1,orbitTime=0,drag=null
let recorder=null,startRec=0,video=null,noticeTimer,exitTimer,saving=false,hasMotion=false
let wheelTime=0,wheelSeen=false
let robotScene,robotInit,layer=0
const graphCache=new Map()
const robot=()=>source==='xrp'
const robotMode=()=>$('xrpMode').value
const learning=()=>robot()&&robotMode()==='learning'
async function robotData(mode){
 const result=await get('/xrp/'+mode)
 if(!result.frames?.length)return result
 if(mode==='learning'){
  // The updated graph and its signed differences form one snapshot. The
  // regular stand graph belongs to another checkpoint and must stay separate.
  const frame=result.frames[0],net=result.graph,update=result.learning
  if(result.mode!==mode||!net?.version||frame.version!==net.version||
     net.edges?.length!==8176||!Array.isArray(update?.delta)||update.delta.length!==8176||
     !update.delta.every(Number.isFinite)||update.delta.filter(d=>d!==0).length!==update.changed)
   throw Error('Waiting for a matching weight update and prediction.')
  return result
 }
 if(!graphCache.has(result.profile)||graphCache.get(result.profile).version!==result.frames[0].version)
  graphCache.set(result.profile,await get('/xrp/graph/'+result.profile))
 result.graph=graphCache.get(result.profile)
 if(!result.frames.every(f=>f.version===result.graph.version))throw Error('XRP weights changed. Refreshing…')
 return result
}
const wheelSeconds=5
const sources=[...document.querySelectorAll('[data-source]')]
const makeCanvas=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h})
const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(v,b))
const two=n=>String(n).padStart(2,'0')
const fmt=secs=>two(Math.floor(secs/60))+':'+two(Math.floor(secs)%60)
const live=()=>source==='live'||(robot()&&robotMode()==='live')
const wheels=()=>source==='balance'||learning()
const polling=()=>live()||wheels()
const idx=()=>polling()?0:Math.min(pack.frames.length-1,Math.floor(pos))
function flash(text,ms=3800){
 clearTimeout(noticeTimer)
 $('notice').textContent=text
 $('notice').hidden=false
 if(ms)noticeTimer=setTimeout(()=>$('notice').hidden=true,ms)
}
const get=async url=>{
 const r=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(9000)})
 const result=await r.json()
 if(!r.ok)throw Error(result.message || 'Could not load data')
 return result
}
function empty(msg){
 pack={source,mode:robot()?robotMode():null,frames:[]};liveText=msg; lastKey='';hasMotion=false
}
function settings(){
 $('xrpMode').hidden=$('layers').hidden=!robot()
 $('layers').textContent=['Layers','Neurons','Chassis'][layer]
 $('solo').textContent=robot()?'Hide labels':'Brain only'
 $('solo').title=robot()?'Hide labels and readouts (H)':'Show only the network (H)'
 $('repeat').textContent=wheels()?'Replay change':focus?'Resume feed':'One settle'
 $('repeat').title=learning()?'Replay the signed weight change and next prediction (S)':wheels()?'Replay the saved wheel lesson for five seconds (S)':'Replay this settlement slowly (S)'
 $('repeat').setAttribute('aria-pressed',focus)
 $('playGlyph').setAttribute('d',paused?'M6 3v18l14-9z':'M6 4h4v16H6zm8 0h4v16h-4z')
 $('play').setAttribute('aria-label',paused?'Play':'Pause')
 $('tempo').hidden=polling()||focus
 $('scrub').hidden=live()&&!focus
 $('scrub').setAttribute('aria-label',learning()?'Weight change and prediction replay':wheels()?'Wheel lesson replay position':'Recording position')
 $('scrub').disabled=wheels()&&!pack.frames.length
 $('duration').hidden=live()&&!focus
 $('orbit').setAttribute('aria-pressed',orbit)
 $('solo').setAttribute('aria-pressed',solo)
 $('rate').value=String(rate)
 $('duration').textContent=focus||wheels()?'00:05':fmt(pack.frames.length*interval/rate)
 for(const b of sources)b.setAttribute('aria-pressed',source===b.dataset.source)
}
function replayWheel(){
 wheelTime=0;pack.newLesson=false;paused=false;nextPoll=0;settings()
}
function wheelResult(result){
 if(!result.frames?.length){
  empty(result.message||'Waiting for the first wheel lesson.')
  $('lessonStatus').textContent=liveText
  wheelSeen=true;settings();return
 }
 const update=learning()?result.learning:result.balance,frame=result.frames[0]
 if(!update?.id||!frame.qualified||!Array.isArray(update.delta)||update.delta.length!==result.graph?.edges.length)
  throw Error('Could not verify the wheel update.')
 const key=[update.study||'original',update.id,frame.version].join('|')
 if(key===lastKey){pack.disconnected=false;return}
 // A lesson already on disk on first load is always a saved replay.
 // Only a changed ID should restart playback, even during a recording.
 result.newLesson=wheelSeen&&(!learning()||update.origin==='live')
 wheelSeen=true;lastKey=key;wheelTime=0;pack=result
 const m=update.memory_summary
 $('lessonStatus').textContent=(result.newLesson?'New lesson. ':'Saved lesson. ')+
    update.changed+' weights changed. Left '+update.counts[0]+', right '+update.counts[1]+
    ' counts. Gap '+update.gap+'. '+
    (m?'Five movements. '+m.comparable+' at matching effort. Mean encoder input '+
       m.cue_counts.join(' and ')+'. Left leads '+m.left_ahead+', right leads '+m.right_ahead+'. ':'')+
    'Read only.'
 settings()
}
async function poll(){
 if(!polling()||paused||focus||pending)return
 const own=seq
 pending=true
 let now=performance.now()
 try{
  const result=robot()?await robotData(robotMode()):await get('/'+source)
  if(own!==seq||focus||paused)return
  if(wheels()){wheelResult(result);return}
  if(!result.frames){empty(result.message||'Check the XRP link and lab connection.');return}
  if(robot())$('lessonStatus').textContent='XRPBrain. '+result.frames[0].label+'. Proposal '+(result.frames[0].choice||'refused')+'.'
  const f=result.frames[0],id=String(f.frame)+'-'+result.lessons
  const old=pack.frames[0]?.event
  const same=f.event&&old&&old.session===f.event.session&&
   (['waiting','preview'].includes(f.event.phase)&&['waiting','preview'].includes(old.phase)||
    ['dispatch','finished'].includes(f.event.phase)&&['dispatch','finished'].includes(old.phase))
  if(id!==lastKey&&!same)lastAt=performance.now()
  lastKey=id;hasMotion=!!f.event
  if(!robot()&&pack.graph&&pack.lessons===result.lessons){result.graph=pack.graph;result.previous=pack.frames[0]}
  pack=result
 }catch(e){
  if(own===seq&&!focus&&!paused){
   if(wheels()&&pack.frames.length)pack.disconnected=true
   else empty(e.message)
  }
 }finally{
  if(own===seq){
   nextPoll=now+(wheels()?300:robot()?950:hasMotion?105:480)
   pending=false;loading=false;$('loading').hidden=true
  }
 }
}
async function choose(mode){
 if(recorder||saving)return
 let own=++seq
 source=mode;paused=false;focus=false;pending=false;pos=0;lastAt=0;nextPoll=0;rate=source==='course'?.5:1
 wheelTime=0;wheelSeen=false;$('lessonStatus').textContent=''
 empty('Connecting…');loading=true;$('loading').hidden=false
 $('loading').textContent=live()?'Connecting to the XRP…':learning()?'Reading XRPBrain weight changes…':wheels()?'Reading wheel lessons…':'Verifying Cadence traces…'
 settings()
 if(robot()){
  try{
   robotInit??=import('./xrp-scene.mjs').then(m=>m.createRobot(canvas))
   robotScene=await robotInit
   if(own!==seq)return
   robotScene.select(null)
  }catch(e){
   robotInit=null
   if(own===seq)$('loading').textContent='Could not load the XRP. '+e.message
   return
  }
 }
 if(polling())return poll()
 try{
  const result=robot()?await robotData(robotMode()):await get('/'+mode)
  if(own!==seq)return
  if(!result.frames?.length)throw Error(result.message||'No frames')
  pack=result;interval=robot()?4:mode==='course'?pack.frames[0].dt:1/6
  settings()
 }catch(e){if(own===seq)empty(e.message)}
 finally{if(own===seq){loading=false;$('loading').hidden=true}}
}
let lastDraw=0
function tick(now){
 const dt=previous?Math.min(.1,(now-previous)/1000):0
 previous=now
 if(!loading&&polling()&&now>=nextPoll)poll()
 if(loading){requestAnimationFrame(tick);return}
 if(!paused){
  clock+=dt
  if(orbit)orbitTime+=dt
  if(focus){
   focusTime+=dt
   if(focusTime>=5){focusTime=5;paused=true;settings()}
  }else if(wheels()){
   if(pack.frames.length)wheelTime=Math.min(wheelSeconds,wheelTime+dt)
  }else if(live()){
   if(!hasMotion&&pack.frames.length&&now-lastAt>1550)empty('Waiting for a fresh XRP measurement.')
   if(hasMotion&&now-lastAt>130000)empty('Supervised event expired.')
  }else if(pack.frames.length)pos=(pos+dt*rate/interval)%pack.frames.length
 }
 let progress=wheels()?wheelTime/wheelSeconds:focus?clamp(focusTime/5):live()?clamp((now-lastAt)/(robot()?880:hasMotion?570:440)):pos-Math.floor(pos)
 if(paused&&!focus&&live())progress=1
 if(now-lastDraw>1000/46){
  lastDraw=now
  const active=pack.frames.length>0
  const t=orbitTime
  const look=yaw+Math.sin(t*.19)*.53+.155*Math.sin(t*.11)
  const tilt=pitch+.116*Math.sin(t*.249)
  const view={pack,index:idx(),progress,clock,yaw:look,pitch:tilt,zoom,solo,focus,hold:paused,message:liveText}
  if(robot())robotScene.draw({...view,yaw:yaw+.23*Math.sin(t*.15),pitch:pitch+.07*Math.sin(t*.21),layer})
  else scene.draw(view)
  $('counter').textContent=wheels()?(!active?'Waiting for lesson':paused?'Paused':pack.disconnected?'Reconnecting…':
    progress===1?'Watching for updates':pack.newLesson?(learning()?'New update':'New wheel lesson'):'Saved replay'):
    !active?'No frame':focus?('Sweep '+Math.floor(pack.frames[idx()].steps*clamp(progress/.78))):
    live()?(paused?'Held frame':hasMotion?'Supervised trial':'Live sensor feed'):fmt(pos*interval/rate)
  if(!live()||focus)$('scrub').value=focus||wheels()?progress*1000:1000*pos/pack.frames.length
  $('repeat').disabled=!active
  $('record').disabled=!recorder&&(!active||saving)
 }
 if(recorder){
  const seconds=(performance.now()-startRec)/1000
  $('record').querySelector('span').textContent='Stop '+fmt(seconds)
  if(seconds>120&&!saving)endRecording()
 }
 requestAnimationFrame(tick)
}
for(const button of sources)button.onclick=()=>{
 if(saving||recorder)return
 const mode=button.dataset.source
 history.replaceState(null,'','#'+(mode==='xrp'&&robotMode()==='learning'?'learning':mode))
 choose(mode)
}
function locationSource(){
 const mode=location.hash.slice(1)||new URLSearchParams(location.search).get('source')
 $('xrpMode').value=mode==='learning'?'learning':'live'
 if(mode==='learning')return 'xrp'
 return sources.some(b=>b.dataset.source===mode)?mode:'xrp'
}
window.addEventListener('hashchange',()=>{if(scene&&!saving&&!recorder)choose(locationSource())})
$('rate').onchange=()=>{rate=Number($('rate').value);settings()}
$('xrpMode').onchange=()=>{
 history.replaceState(null,'',robotMode()==='learning'?'#learning':'#xrp')
 choose('xrp')
}
$('layers').onclick=()=>{layer=(layer+1)%3;settings()}
$('scrub').oninput=()=>{
 if(!pack.frames.length)return
 paused=true
 if(wheels()){wheelTime=wheelSeconds*Number($('scrub').value)/1000;pack.newLesson=false}
 else if(focus)focusTime=.005*Number($('scrub').value)
 else pos=Math.min(pack.frames.length-.0001,Number($('scrub').value)*pack.frames.length/1000)
 settings()
}
$('play').onclick=()=>{
 if(focus&&focusTime>=5)focusTime=0
 paused=!paused
 if(live()&&!focus&&!paused){empty('Resuming live sensors…');nextPoll=0}
 settings()
}
$('repeat').onclick=()=>{
 if(!pack.frames.length)return
 if(wheels()){replayWheel();return}
 focus=!focus;focusTime=0;paused=false
 if(!focus&&live()){empty('Resuming live sensors…');nextPoll=0}
 settings()
}
$('orbit').onclick=()=>{orbit=!orbit;settings()}
$('home').onclick=()=>{yaw=-.29;pitch=-.205;zoom=1;orbitTime=0;robotScene?.select(null)}
$('solo').onclick=()=>{solo=!solo;if(!solo)zoom=Math.min(zoom,1.02);settings()}
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];canvas.setPointerCapture(e.pointerId)}
canvas.onpointermove=e=>{
 if(!drag)return
 yaw=drag[2]+(e.clientX-drag[0])*.007
 pitch=clamp(drag[3]+(e.clientY-drag[1])*.006,-1.32,1.32)
}
canvas.onlostpointercapture=()=>drag=null
canvas.onpointerup=e=>{
 if(!robot()||!robotScene||!drag||solo||Math.hypot(e.clientX-drag[0],e.clientY-drag[1])>5)return
 const r=canvas.getBoundingClientRect()
 robotScene.pick(1600*(e.clientX-r.left)/r.width,900*(e.clientY-r.top)/r.height)
}
canvas.ondblclick=()=>$('home').click()
canvas.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.63,solo?1.65:1.13)}
$('help').onclick=()=>$('guide').showModal()
function cinema(on){
 document.body.classList.toggle('cinema',on)
 if(on){document.documentElement.requestFullscreen?.().catch(()=>{});peek()}
 else{if(document.fullscreenElement)document.exitFullscreen().catch(()=>{});$('exit').hidden=true}
}
function peek(){
 if(!document.body.classList.contains('cinema'))return
 clearTimeout(exitTimer)
 $('exit').hidden=false
 $('exit').textContent=recorder?'Stop recording  ·  R':'Exit cinema  ·  F'
 exitTimer=setTimeout(()=>$('exit').hidden=true,1900)
}
$('full').onclick=()=>cinema(true)
$('exit').onclick=()=>recorder?endRecording():cinema(false)
document.addEventListener('pointermove',peek)
document.addEventListener('fullscreenchange',()=>{if(!document.fullscreenElement)cinema(false)})
document.addEventListener('keydown',e=>{
 if($('guide').open||e.ctrlKey||e.altKey||e.metaKey||e.repeat||e.target.tagName==='SELECT')return
 const k=e.key.toLowerCase()
 if(k==='l'&&robot()){$('layers').click();return}
 if(k==='escape'||k==='f'){cinema(k==='f'&&!document.body.classList.contains('cinema'));return}
 const b=({' ':'play','r':'record','s':'repeat','0':'home','o':'orbit','h':'solo'})[k]
 if(b){e.preventDefault();$(b).click()}
})
function cleanup(){
 if(video)video.getTracks().forEach(t=>t.stop())
 video=null;recorder=null;saving=false
 $('xrpMode').disabled=false
 for(let b of sources)b.disabled=false
 $('record').classList.remove('active');$('record').querySelector('span').textContent='Record'
 peek()
}
function endRecording(){
 if(!recorder||saving)return
 saving=true;recorder.stop()
 $('record').disabled=true
}
async function record(){
 if(recorder){endRecording();return}
 if(!window.MediaRecorder||!canvas.captureStream){
  flash('Use a recent Safari or Chrome browser for recording. Cinema view also works with Mac screen recording.',8000);return
 }
 try{
  const types=['video/mp4;codecs=avc1.42002a','video/mp4','video/webm;codecs=vp9','video/webm']
  const mimeType=types.find(t=>MediaRecorder.isTypeSupported(t))
  video=canvas.captureStream(30)
  recorder=new MediaRecorder(video,{mimeType,videoBitsPerSecond:16_000_000})
  const parts=[],rec=recorder
  rec.ondataavailable=e=>{if(e.data.size)parts.push(e.data)}
  rec.onerror=()=>{flash('Recording failed. Try Safari or Chrome.');cleanup()}
  rec.onstop=async()=>{
   if(!parts.length){flash('No frames captured. Try a longer clip.');cleanup();return}
   const type=rec.mimeType.includes('mp4')?'video/mp4':'video/webm'
   const blob=new Blob(parts,{type})
   recorder=null;flash('Saving the film on this Mac…',0)
   try{
    let response=await fetch('/film',{method:'POST',headers:{'Content-Type':type,'X-Film-Key':key},body:blob})
    if(!response.ok)throw Error('Save failed')
    const saved=await response.json()
    flash('Saved to Films/'+saved.file,8500)
   }catch{
    const a=document.createElement('a')
    a.href=URL.createObjectURL(blob);a.download='Cadence.'+type.split('/')[1];a.textContent='Save a copy'
    flash('Could not save to Films.',0);$('notice').appendChild(a)
   }finally{cleanup()}
  }
  startRec=performance.now();recorder.start(1000)
  $('xrpMode').disabled=true
  if(wheels())replayWheel()
  if(robot()&&!live()&&!focus)pos=0
  if(!live()&&!focus&&paused)paused=false
  if(focus&&paused){focusTime=0;paused=false}
  settings()
  $('record').classList.add('active')
  for(let b of sources)b.disabled=true
  flash('Recording the canvas only. Press R to finish.',2800)
 }catch(e){cleanup();flash('Capture unavailable. Open the lab in Safari or Chrome. '+e.message,5900)}
}
$('record').onclick=record
window.addEventListener('beforeunload',e=>{if(recorder||saving){e.preventDefault();e.returnValue=true}})
async function start(){
 const [raw,session]=await Promise.all([fetch('/cortex.bin').then(r=>r.arrayBuffer()),get('/session'),
  document.fonts.load('600 36px Inter'),document.fonts.load('400 22px Inter')])
 scene=new Scene(canvas,raw,makeCanvas);key=session.key
 choose(locationSource())
 requestAnimationFrame(tick)
}
start().catch(e=>{$('loading').textContent=e.message})
