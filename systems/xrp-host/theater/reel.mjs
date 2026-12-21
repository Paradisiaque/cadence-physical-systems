// Optional offline director for the local demonstration. No sensor or actuator I/O.
// Run with @napi-rs/canvas and REEL_ASSETS set to a directory with Inter-{400,500,600,700}.ttf, archive.json and course.json.
import fs from 'node:fs'
import {once} from 'node:events'
import {createRequire} from 'node:module'
import {Scene} from './scene.mjs'
const {createCanvas,GlobalFonts}=createRequire(import.meta.url)('@napi-rs/canvas')
const tmp=process.env.REEL_ASSETS
for(const w of [400,500,600,700])GlobalFonts.registerFromPath(tmp+'/Inter-'+w+'.ttf','Inter')
const raw=fs.readFileSync('theater/cortex.bin')
const w=Number(process.env.W||1920),canvas=createCanvas(w,w*9/16)
const scene=new Scene(canvas,new Int16Array(raw.buffer,raw.byteOffset,raw.byteLength/2),createCanvas)
const load=name=>JSON.parse(fs.readFileSync(tmp+'/'+name+'.json'))
const recorded=load('archive'),virtual=load('course')
const dim='#a7b6cf',teal='#72eedb',gold='#ff9054'
const clamp=t=>Math.max(0,Math.min(1,t))
const smooth=x=>x*x*(3-2*x)
const ctx=scene.c, fps=30
const a=4,b=a+3*3.4,d=b+3.8,end=d+virtual.frames.length*.5+1
function fade(t){
 const x=Math.min(t/.44,(end-t)/.8,Math.abs(t-a)/.27,Math.abs(t-b)/.29,Math.abs(t-d)/.29)
 ctx.fillStyle='rgba(4,7,17,'+(1-smooth(clamp(x)))+')';ctx.fillRect(0,0,1600,900)
}
function title(t,sim=false){
 const c=scene.c,pack=sim?virtual:recorded,elapsed=sim?t-b:t
 const shift=sim?-.87+.24*elapsed:.74-.25*elapsed
 scene.draw({pack,index:sim?4:13,progress:clamp(elapsed*.39+.06),clock:t,yaw:shift,pitch:-.23,zoom:1.12,solo:true})
 // Recompose the same camera to the right of the opening copy.
 c.setTransform(w/1600,0,0,w/1600,0,0)
 c.drawImage(scene.bg,0,0,1600,900)
 c.save()
 c.translate(325,36)
 scene.camera(shift,-.245,1.17)
 scene.cortex()
 scene.strands(t,pack.frames[sim?4:13].choice,clamp(elapsed*.47))
 c.restore()
 const gradient=c.createLinearGradient(220,0,940,0)
 gradient.addColorStop(0,'rgba(4,7,17,.91)');gradient.addColorStop(.6,'rgba(4,7,17,.66)');gradient.addColorStop(1,'rgba(4,7,17,0)')
 c.fillStyle=gradient;c.fillRect(0,0,940,900)
 const x=100
 scene.label(sim?'02    /    SIMULATION':'01    /    XRP SENSOR RECORDINGS',x,274,sim?gold:teal,'left',19)
 scene.text(sim?'Taking the turn':'Cadence',x-5,405,sim?81:108,'#f6f7ff',600)
 scene.text(sim?'A virtual XRP follows an S-curve.':'Three inputs. One settling brain.',x,477,33,'#e0e7f7',500)
 scene.line(x,539,x+540,539,'#2e3b54')
 scene.text(sim?'A separate network trained on 13 synthetic examples':'Three stationary positions recorded over USB',x,595,23,dim,400)
 scene.text(sim?'Each decision drives the next virtual step.':'Each prediction is replayed one sweep at a time.',x,636,23,dim,400)
 scene.label('PROJECT  PAI     /     CADENCE  ×  XRP',x,812,'#8b9db9','left',15)
}
function paint(t){
 if(t<a)title(t)
 else if(t<b){
  const n=(t-a)/3.4,i=Math.min(2,Math.floor(n)),p=n-i
  scene.draw({pack:recorded,index:[13,78,174][i],progress:p,clock:t,
    focus:true,yaw:-.26+.57*Math.sin(n*1.76),pitch:-.19+.12*Math.sin(t*.59),zoom:.99})
 }else if(t<d)title(t,true)
 else{
  const f=(t-d)*2,index=Math.min(virtual.frames.length-1,Math.floor(f))
  // Half speed. The scene retains a short afterglow across decision boundaries.
  let progress=Math.min(1,f-index)
  scene.draw({pack:virtual,index,progress,clock:t,yaw:.59*Math.sin((t-d)*.229)-.14,
    pitch:-.145+.15*Math.sin(t*.243),zoom:.99+.017*Math.sin(t*.35)})
  scene.text('Course replay   ·   0.5×',800,104,16,dim,450,'center')
 }
 fade(t)
}
if(process.argv.length>2){
 for(const tm of process.argv.slice(2)){
  paint(+tm);fs.writeFileSync(tmp+'/frame-'+tm+'.png',canvas.toBuffer('image/png'))
 }
}else{
 for(let k=0;k<Math.round(end*fps);k++){
  paint(k/fps)
  if(!process.stdout.write(canvas.data()))await once(process.stdout,'drain')
  if(k%150===0)console.error('Rendered',k/fps,'seconds')
  if(k%10===0)await new Promise(resolve=>setImmediate(resolve))
 }
}
