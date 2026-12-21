// Canvas compositor. All positions, ribbons and cortex samples share a 3D camera.
// The surface is a visual reference only. Only the 83 labelled units are model state.
const pi=Math.PI, tau=2*pi, sin=Math.sin, cos=Math.cos, abs=Math.abs
const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(v,b)), mix=(a,b,t)=>a+(b-a)*t
export const names=['Stop','Forward','Left','Right','Signal']
const rgb=[[57,237,228],[147,140,255],[104,137,197],[255,137,69]]
const ink='#f4f7ff',muted='#a2afc7',mint='#5de8d7',orange='#ff955b',ice='#a69afa'
const higher='#70f5cc',lower='#ff9263',lilac='#c4beff'
const signed=n=>(n>0?'+':n<0?'−':'')+abs(n)
const mono='Menlo,monospace'
function hue(i){return i<30?0:i<54?1:i<78?2:3}
function rgba(c,a){return 'rgba('+c[0]+','+c[1]+','+c[2]+','+clamp(a)+')'}
function randgen(seed){return ()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}}
function cloud(raw){
 const src=new Int16Array(raw),pts=new Float32Array(src.length)
 for(let i=0;i<src.length;i+=8){
  for(let j=0;j<6;j++)pts[i+j]=src[i+j]/(j<3?256:255)
  pts[i+6]=src[i+6]/256
  pts[i+7]=src[i+7]
 }
 return pts
}

// Place the network by population. Keep the same positions as the weights change.
function layout(){
 const rand=randgen(8219),positions=[]
 function distribute(count,center,radii){
  for(let n=0;n<count;n++){
   let best=-1,p
   for(let t=0;t<145;t++){
    const u=rand()*2-1,a=rand()*tau,v=Math.sqrt(1-u*u),s=.35+.65*Math.cbrt(rand())
    let x=center[0]+radii[0]*s*v*cos(a),y=center[1]+radii[1]*s*u,z=center[2]+radii[2]*s*v*sin(a)
    let distance=1e6
    for(const other of positions){
     const dx=x-other.x,dy=y-other.y,dz=z-other.z
     distance=Math.min(distance,dx*dx+dy*dy+.046*dz*dz)
    }
    distance*=.9+.1*rand()
    if(distance>best){p={x,y,z}; best=distance}
   }
   positions.push(p)
  }
 }
 distribute(10,[-49,-24,2],[24,20,42])
 distribute(10,[-51,7,-2],[25,17,46])
 distribute(10,[-31,27,1],[26,16,34])
 distribute(24,[1,-9,6],[40,42,51])
 distribute(24,[27,-23,-11],[38,28,41])
 // Distinct motor units, ordered identically to the Cadence output indices.
 positions.push({x:43,y:27,z:-12},{x:61,y:-10,z:2},{x:41,y:-26,z:26},{x:48,y:6,z:24},{x:23,y:31,z:15})
 return positions
}

export class Scene{
 constructor(canvas,raw,makeCanvas){
  this.canvas=canvas;this.c=canvas.getContext('2d',{alpha:false})
  this.pts=cloud(raw);this.units=layout()
  this.glows=rgb.concat([[221,233,255],[147,188,255],[63,255,185],[255,114,54],[171,153,255]]).map(color=>{
   let s=makeCanvas(192,192),ctx=s.getContext('2d')
   let g=ctx.createRadialGradient(96,96,0,96,96,96)
   for(const [p,v] of [[0,1],[.03,.93],[.08,.68],[.16,.4],[.32,.19],[.52,.081],[.84,.012],[1,0]])g.addColorStop(p,rgba(color,v))
   ctx.fillStyle=g;ctx.fillRect(0,0,192,192);return s
  })
  this.bg=makeCanvas(1920,1080)
  const c=this.bg.getContext('2d')
  c.scale(1.2,1.2);c.fillStyle='#040711';c.fillRect(0,0,1600,900)
  function fog(x,y,r,col,a,s){
   c.save();c.translate(x,y);c.scale(1,s)
   const g=c.createRadialGradient(0,0,0,0,0,r)
   g.addColorStop(0,rgba(col,a));g.addColorStop(.55,rgba(col,a*.35));g.addColorStop(1,rgba(col,0))
   c.fillStyle=g;c.fillRect(-r,-r,r*2,r*2);c.restore()
  }
  fog(766,400,735,[23,43,88],.65,.85)
  fog(518,380,434,[0,127,143],.16,.83)
  fog(1041,382,429,[137,73,160],.16,.82)
  fog(1220,454,322,[190,58,23],.045,.92)
  const r=randgen(1101)
  for(let i=0;i<4200;i++){
   const x=r()*1600,y=r()*900,a=r()**4*(y<738?.45:.09),m=r()*1.4+.35
   c.fillStyle=rgba([162,197,237],a);c.fillRect(x,y,m,m)
  }
  this.dust=Array.from({length:290},()=>[r()*2-1,r()*2-1,r(),r()])
  this.buffer=makeCanvas(1200,960)
  this.out=this.buffer.getContext('2d')
  this.image=this.out.createImageData(1200,960)
  this.state=new Float64Array(83)
  this.motion=new Float64Array(83)
 }
 connect(net,delta){
  if(net===this.net&&delta===this.delta)return
  this.net=net;this.delta=delta
  // Pair every signed change with its original directed edge *before* sorting by brightness.
  const peak=delta?delta.reduce((m,d)=>Math.max(m,abs(d)),0):0
  this.raised=0;this.reduced=0
  const r=randgen(481)
  this.lines=net.edges.map(([i,j,w],index)=>{
   const a=this.units[i],b=this.units[j]
   const dx=b.x-a.x,dy=b.y-a.y,dz=b.z-a.z
   const d=Math.hypot(dx,dy,dz)
   const bend=(r()-.47)*d*.66
   const m={x:(a.x+b.x)/2-dy/d*bend,y:(a.y+b.y)/2+dx/d*bend,z:(a.z+b.z)/2+(r()-.5)*d*.6}
   const change=delta?.[index]||0
   if(change>0)this.raised++
   if(change<0)this.reduced++
   const amount=peak?Math.log1p(14*abs(change)/peak)/Math.log(15):0
   return {i,j,w,m,r:r(),q:r(),change,amount}
  }).sort((a,b)=>delta?a.amount-b.amount:abs(a.w)-abs(b.w))
 }
 // Full pinhole projection, including normals and camera-space depth.
 camera(angle,pitch,zoom){
  const a=cos(angle),b=sin(angle),c=cos(pitch),d=sin(pitch)
  const scale=this.scale=4.29*zoom
  this.cameraValues=[a,b,c,d]
  this.project=p=>{
   const z=p.z*a-p.x*b,y=p.y*c-z*d,depth=z*c+p.y*d
   const s=scale*470/(470-depth)
   p.u=800+(p.x*a+p.z*b)*s;p.v=411+y*s;p.k=depth
  }
  for(let u of this.units)this.project(u)
 }
 glow(x,y,id,r,a){
  if(a<=.001)return
  const c=this.c;c.globalAlpha=clamp(a)
  c.drawImage(this.glows[id],x-r,y-r,r*2,r*2);c.globalAlpha=1
 }
 text(str,x,y,size,colour=ink,weight=500,align='left',face='Inter'){
  const c=this.c;c.font=(Math.round(weight/100)*100)+' '+size+'px '+face
  c.textAlign=align;c.fillStyle=colour;c.fillText(str,x,y)
 }
 label(str,x,y,colour=muted,align='left',size=16){
  const c=this.c
  c.letterSpacing='1.7px';this.text(str,x,y,size,colour,600,align)
  c.letterSpacing='0px'
 }
 line(x,y,endX,endY,colour,w=1){
  const c=this.c;c.lineWidth=w;c.strokeStyle=colour
  c.beginPath();c.moveTo(x,y);c.lineTo(endX,endY);c.stroke()
 }
 dot(x,y,r,colour){
  const c=this.c;c.beginPath();c.arc(x,y,r,0,tau);c.fillStyle=colour;c.fill()
 }
 box(x,y,w,h,r,fill,stroke){
  const c=this.c;c.beginPath();c.roundRect(x,y,w,h,r)
  if(fill){c.fillStyle=fill;c.fill()}
  if(stroke){c.lineWidth=1;c.strokeStyle=stroke;c.stroke()}
 }
 cortex(wheel=false){
  const [a,b,c,d]=this.cameraValues
  const data=this.image.data; data.fill(0)
  const pts=this.pts
  // Bilinear point splats make subpixel movement continuous.
  for(let i=0;i<pts.length;i+=8){
   const x=pts[i],y=pts[i+1],z=pts[i+2],nz=pts[i+5]*a-pts[i+3]*b
   const k=z*a-x*b,depth=k*c+y*d,normal=nz*c+pts[i+4]*d
   const dist=470/(470-depth),s=5.45*dist
   const u=600+(x*a+z*b)*s,v=480+(y*c-k*d)*s
   const U=u|0,V=v|0,fu=u-U,fv=v-V
   let pos=(V*1200+U)<<2
   const rim=1-abs(normal)
   const light=(.053+pts[i+6]*pts[i+6]*1.54)*(.83+depth*.009)*(.25+rim*rim*rim*3.22+Math.max(0,normal)*.76)
   const t=clamp(.5+x*.0075)
   const red=(wheel?92+60*t:42+188*t)*light, green=(wheel?161-38*t:219-100*t)*light,blue=(242-21*t)*light
   if(pos<0 || pos>=data.length-4804)continue
   for(let j=0;j<4;j++){
    const m=(j&1?fu:1-fu)*(j&2?fv:1-fv)
    const p=pos+(j&1)*4+(j&2)*2400
    data[p]+=red*m;data[p+1]+=green*m;data[p+2]+=blue*m;data[p+3]=255
   }
  }
  this.out.putImageData(this.image,0,0)
  const ctx=this.c
  ctx.globalCompositeOperation='lighter'
  const ratio=this.scale/5.45
  ctx.globalAlpha=wheel?.71:.88
  ctx.drawImage(this.buffer,800-600*ratio,411-480*ratio,1200*ratio,960*ratio)
  ctx.globalAlpha=1
 }
 // Edges encode one completed update. Only nodes follow the prediction sweeps.
 changes(clock,choice,phase){
  const c=this.c,units=this.units,sparks=[]
  for(const e of this.lines){
   const {i,j,m,change,amount,r,q}=e,a=units[i],b=units[j]
   const front=clamp(.71+(a.k+b.k)/255,.29,1)
   this.project(m)
   const color=change>0?higher:lower
   c.strokeStyle=change?color:'#a8c0e4'
   c.beginPath();c.moveTo(a.u,a.v);c.quadraticCurveTo(m.u,m.v,b.u,b.v)
   c.globalAlpha=change?(.042+amount*.59)*front:.018*front
   c.lineWidth=.58+amount*1.72
   c.stroke()
   if(amount>.24){
    // Two optical radii, both computed from size of the signed weight change.
    c.globalAlpha=.084*amount*front;c.lineWidth=3.9+amount*5;c.stroke()
    c.globalAlpha=.029*amount*front;c.lineWidth=9+amount*8;c.stroke()
   }
   if(amount>.09&&(r<.46||amount>.42)){
    const t=(q+clock*(.16+.17*r))%1,s=1-t
    sparks.push([s*s*a.u+2*s*t*m.u+t*t*b.u,s*s*a.v+2*s*t*m.v+t*t*b.v,
     change>0?6:7,(.35+amount*.65)*front])
   }
  }
  c.globalAlpha=1
  for(const [x,y,id,a] of sparks){
   this.glow(x,y,id,9+a*17,a)
   this.dot(x,y,.75+1.55*a,rgba([242,249,255],a))
  }
  const winner=78+Number(choice)+2
  for(let i=0;i<units.length;i++){
   const {u:x,v:y,k}=units[i]
   const front=clamp(.8+k/200,.46,1),active=clamp((abs(this.state[i])*2.5)**.68)
   const selected=i===winner&&phase===1
   const size=((i>=78?4.5:2.85)+3.9*active+(selected?2.4:0))*front
   const luma=(.34+active*.65)*front
   this.glow(x,y,8,37+active*84,(.1+active*.56)*front)
   this.glow(x,y,4,size*4,luma)
   this.dot(x,y,size,rgba([159,161,253],luma))
   this.dot(x,y,size*.52,rgba([251,251,255],luma))
   if(selected){
    c.strokeStyle='#e3deff';c.lineWidth=1.7
    c.beginPath();c.arc(x,y,size+6,0,tau);c.stroke()
    this.glow(x,y,8,87,.65)
   }
  }
  c.globalCompositeOperation='source-over'
 }
 strands(clock,choice,phase){
  const ctx=this.c,units=this.units,st=this.state,motion=this.motion
  const bright=[],glass=ctx.createLinearGradient(410,0,1190,0)
  glass.addColorStop(0,'#3feadd');glass.addColorStop(.35,'#62c4fb');glass.addColorStop(.56,'#a387ff')
  glass.addColorStop(.77,'#eca1a2');glass.addColorStop(1,'#ff8d43')
  ctx.strokeStyle=glass
  // There is one quadratic per real directed synapse. No synthetic graph edges.
  const k=names.map(n=>n.toLowerCase()).indexOf(choice)+78
  for(let e of this.lines){
   const {i,j,w,m,r}=e,a=units[i],b=units[j]
   this.project(m)
   const mag=abs(w),motor=i>=78||j>=78,selected=(i==k||j==k)
   const drive=abs(st[i])*mag,flash=motion[i]*mag
   const intensity=clamp((drive*3.2+flash*.85)*(selected?1.28:1))
   const front=clamp(.64+(a.k+b.k)/260,.25,1)
   const power=(.018+mag*.09+intensity*.72)*front
   if(i>=54&&i<78){if(mag<.16)continue;ctx.globalAlpha=.017*front}
   else ctx.globalAlpha=power
   ctx.lineWidth=.63+intensity*2+mag*.67
   ctx.beginPath();ctx.moveTo(a.u,a.v);ctx.quadraticCurveTo(m.u,m.v,b.u,b.v);ctx.stroke()
   if(intensity>.028 && (r<.46||motor)){
    const t=(e.q+clock*(.13+.18*r)+phase*.57)%1,s=1-t
    const u=s*s*a.u+2*s*t*m.u+t*t*b.u,v=s*s*a.v+2*s*t*m.v+t*t*b.v
    bright.push([u,v,motor?3:i<30?0:1,clamp(power*1.65)])
   }
  }
  ctx.globalAlpha=1
  for(const [x,y,id,a] of bright){
   this.glow(x,y,id,6+a*14,a*.8)
   this.dot(x,y,.72+a*1.35,rgba([229,243,255],a))
  }
  const order=units.map((u,i)=>i).sort((i,j)=>units[i].k-units[j].k)
  for(const i of order){
   const u=units[i],id=hue(i),x=u.u,y=u.v,front=clamp(.74+u.k/174,.28,1)
   const active=clamp(Math.pow(abs(st[i])*(id==0?2.2:id==3?3:4.4),.68)),pulse=clamp(motion[i]*1.1)
   const isChoice=i===k&&phase>=1
   const size=(id===3?4.8:id===2?2.0:3.25)+active*3.4+(isChoice?3:0)
   const bright=clamp((id===2?.25:.59)+active*.44)*front
   if(id!==2)this.glow(x,y,id,42+active*86+pulse*44,(.24+active*.63+pulse*.3)*front)
   this.glow(x,y,id,size*5,bright)
   this.dot(x,y,size*front,rgba(rgb[id],bright))
   this.dot(x,y,size*front*.55,rgba([255,255,255],bright))
   if(active>.5||isChoice){
    const r=(size+4)*front
    ctx.strokeStyle=rgba(rgb[id],.45*front);ctx.lineWidth=1.1;ctx.beginPath();ctx.arc(x,y,r,0,tau);ctx.stroke()
   }
   if(isChoice){
    this.glow(x,y,3,107,.74)
    const t=(clock*.85)%1
    ctx.beginPath();ctx.arc(x,y,15+t*36,0,tau);ctx.strokeStyle=rgba(rgb[3],(1-t)*.72);ctx.lineWidth=1.7;ctx.stroke()
   }
  }
  ctx.globalCompositeOperation='source-over'
 }

 mark(){
  const c=this.c;c.save();c.translate(84,71);c.rotate(.28)
  c.lineWidth=6;c.lineCap='round'
  for(let j=0;j<5;j++){
   const h=[6,14,22,14,6][j]
   this.line((j-2)*9,-h,(j-2)*9,h,orange,5.7)
  }
  c.restore()
  this.text('Cadence',122,86,42,ink,600)
  this.line(331,51,331,91,'#475062',1.5)
  this.text('XRP',356,85,37,'#aab6cb',500)
 }
 wheelHeader(pack,progress,hold,solo=false){
  const w=pack.balance,newResult=pack.newLesson
  const kind=pack.disconnected?'OFFLINE   /   SAVED':hold?'PAUSED   /   REPLAY':
    progress<1?(newResult?'NEW LESSON':'SAVED REPLAY'):'LATEST LESSON'
  const color=hold||pack.disconnected?muted:newResult?mint:lilac
  const status=kind+'   /   '+String(w.history.length).padStart(2,'0')
  if(solo){
   this.label('WHEEL LEARNING   /   '+status,67,836,color)
   this.label('READ ONLY   ·   5 S REPLAY',1532,836,muted,'right')
   return
  }
  this.mark()
  this.label('WHEEL LEARNING',800,65,lilac,'center',18)
  this.text('Read only   ·   No motor commands',800,98,19,muted,500,'center')
  this.label(status,1532,70,color,'right',18)
  const origin=w.origin==='recorded'?'From saved trial':'From hardware trial'
  this.text(origin+'   /   '+w.time.slice(11,19)+' UTC',1533,101,18,muted,450,'right')
 }
 wheelEffort(x,title,pair){
  this.label(title,x,472,muted,'left',15)
  if(!pair){
   this.text('Blocked',x,525,31,ink,550);return
  }
  pair.forEach((value,i)=>{
   const u=x+131*i
   this.text(i?'R':'L',u,523,19,muted,550)
   this.text(value+'%',u+26,523,33,ink,550)
  })
 }
 wheelInfo(pack,f){
  const w=pack.balance,x=67,right=1278
  this.label('ENCODER INPUTS',x,177,lilac)
  ;['Left counts','Right counts','Previous trim'].forEach((label,j)=>{
   const y=227+80*j
   this.text(label,x,y,20,'#c1cbdb',500)
   this.text(j<2?String(w.counts[j]):signed(w.trim)+' pp',x+251,y,24,ink,600,'right')
   for(let n=0;n<10;n++){
    const power=clamp(abs(this.state[10*j+n])*2.35)
    this.box(x+n*25.6,y+17,21,6,2,'#293247')
    this.box(x+n*25.6,y+17,21,6,2,rgba([189,180,255],power))
    if(power>.5)this.glow(x+n*25.6+10,y+20,8,19,power*.52)
   }
  })
  this.wheelEffort(x,'PREVIOUS EFFORT',w.effort)
  this.line(x,558,x+251,558,'#2a3547')
  this.label('WHEEL GAP',x,598,muted,'left',15)
  this.text(abs(w.gap)+' count'+(abs(w.gap)===1?'':'s'),x,647,35,ink,550)
  const gap=w.counts[0]-w.counts[1]
  const lead=gap===0?'Even':(gap>0?'Left':'Right')+' ahead'
  this.text(lead+'   ·   Target ≤ '+w.tolerance,x,684,18,muted,450)
  this.label('TRIM PROPOSAL',right,177,lilac)
  this.text(signed(w.choice)+' pp',right,242,50,ink,600)
  const values=f.states.at(-1).slice(-5),max=Math.max(.001,...values.map(abs))
  values.forEach((v,i)=>{
   const y=286+34*i,selected=i===w.choice+2
   this.text(signed(i-2),right,y,20,selected?lilac:muted,selected?650:450)
   const center=right+92
   this.box(right+48,y-11,202,6,2,'#243041')
   this.line(center,y-16,center,y,'#6b7894',1.5)
   const len=v/max*(v<0?44:158)
   if(abs(len)>.2)this.box(center+Math.min(0,len),y-11,abs(len),6,2,selected?lilac:'#717e9d')
  })
  this.wheelEffort(right,'PROPOSED EFFORT',w.next)
  this.line(right,558,right+251,558,'#2a3547')
  this.label('LEARNING TIME',right,598,muted,'left',15)
  this.text(w.learn_ms.toFixed(2)+' ms',right,647,35,ink,550)
  this.text(w.history.length+' completed lesson'+(w.history.length===1?'':'s'),right,684,18,muted,450)
 }
 changeKey(w){
  // A persistent, recorded key separates synaptic updates from activations.
  this.box(411,652,778,64,15,'rgba(9,15,29,.91)','#293950')
  this.text(w.changed.toLocaleString('en-US')+' weights changed',435,692,19,ink,550)
  this.line(663,668,663,700,'#394258')
  for(const [x,id,color,sign,count,name] of [
   [693,6,higher,'+',this.raised,'higher'],[855,7,lower,'−',this.reduced,'lower']
  ]){
   this.glow(x+5,685,id,25,.48)
   this.text(sign,x+5,693,24,color,600,'center')
   this.text(count+' '+name,x+23,692,19,color,550)
  }
  this.line(997,668,997,700,'#394258')
  this.glow(1024,685,8,22,.75);this.dot(1024,685,4,lilac)
  this.text('Node activity',1041,692,18,lilac,500)
 }
 header(source,frame,pack,index,focus,hold){
  this.mark()
  let sim=source==='course',live=source==='live',ev=frame?.event
  const id=live?'LIVE XRP':sim?'SIMULATION':'XRP RECORDING'
  const color=live?mint:sim?orange:ice
  const status=frame==null?'WAITING':(live&&(hold||focus)?'XRP SNAPSHOT':id)+(hold?'   /   PAUSED':'')
  this.label(status,1532,70,hold?muted:color,'right',18)
  const width=this.c.measureText(status).width+status.length*1.7
  this.dot(1514-width,63,5.4,color)
  let info=frame==null?'No verified frame':live?(ev?'Supervised step':pack.lessons>0?pack.lessons+' lessons · Proposals only':'Untrained · Proposals only'):
    sim?'Virtual course   /   '+String(index+1).padStart(2,'0')+' of '+pack.frames.length:
     frame.position+'   /   '+(index+1)+' of '+pack.frames.length
  this.text(info,1533,101,19,muted,450,'right')
  const s=focus?'Single settlement   ·   Slow replay':'83 units    /    1,536 synapses'
  this.text(s,800,76,19,'#a1afc9',500,'center')
 }
 sensors(f,source){
  const x=67
  this.label('SENSORS',x,224,mint)
  const rows=[['Range',f.cm,0],['Left line',f.left,1],['Right line',f.right,2]]
  rows.forEach(([name,n,id],j)=>{
   const y=266+j*87
   this.text(name,x,y,20,'#c1cbdb',500)
   this.text(n.toFixed(id===0?1:2)+(id===0?' cm':''),x+254,y,22,ink,600,'right')
   const norm=id===0?clamp(n/60):n
   const start=[20,0,10][j]
   for(let i=0;i<10;i++){
    const a=clamp(abs(this.state[start+i])*2.35)
    this.box(x+i*25.9,y+17,21,6,2,'#273949')
    this.box(x+i*25.9,y+17,21,6,2,rgba(rgb[0],a))
    if(a>.50)this.glow(x+i*25.9+10,y+20,0,21,a*.46)
   }
  })
  if(source!=='course'){
   this.line(x,520,x+251,520,'#263445')
   const a=f.event
   this.label(a?'STEP SNAPSHOT':source==='archive'?'DISTANCE CLASS':'MOTOR POWER',x,566,muted, 'left',15)
   this.text(a?a.sample_age_seconds.toFixed(1)+' s ago':source==='archive'?f.proximity:f.powered?'On':'Off',x,611,34,ink,550)
   this.text(a?'Decision input':source==='archive'?'Saved classifier':(f.cm>30&&f.cm<=400?'Raw range above 30 cm':'Wheel range blocked'),x,645,18,muted)
  }
 }
 course(pack,f,index,blend){
  const {track,frames}=pack
  const next=frames[Math.min(index+1,frames.length-1)]
  const x=mix(f.x,next.x,blend),y=mix(f.y,next.y,blend),heading=mix(f.heading,next.heading,blend)
  const c=this.c
  this.line(67,520,318,520,'#263445')
  this.label('VIRTUAL XRP',67,562,muted,'left',15)
  const sx=y=>83+(y+84.4)*1.31,sy=x=>631+x*1.31
  c.save()
  // Map uses the drive axle coordinates and heading integrated by course.py.
  c.beginPath();track.forEach(([x,y],i)=>i?c.lineTo(sx(y),sy(x)):c.moveTo(sx(y),sy(x)))
  c.lineCap='round';c.lineWidth=6;c.strokeStyle='#394758';c.stroke()
  c.beginPath();c.moveTo(sx(frames[0].y),sy(frames[0].x))
  for(let i=0;i<=index;i++)c.lineTo(sx(frames[i].y),sy(frames[i].x))
  c.lineTo(sx(y),sy(x));c.strokeStyle=mint;c.lineWidth=3;c.stroke()
  this.box(sx(f.barrier_y),sy(f.barrier_x)-10,5,20,2,orange)
  if(f.signal)this.glow(sx(f.barrier_y),sy(f.barrier_x),3,44,1)
  c.translate(sx(y),sy(x));c.rotate(heading)
  this.glow(0,0,0,33,.45)
  this.box(-9,-12,13,6,2,'#8697af');this.box(-9,6,13,6,2,'#8697af')
  this.box(-9,-7,20,14,3,'#edf2fa');this.box(-6,-4,9,8,2,'#ea6734')
  this.line(5,-5,13,0,'#172d39',2);this.line(5,5,13,0,'#172d39',2)
  c.restore()
 }
 action(f,source,phase){
  const x=1278,ev=f.event
  let sub=source==='course'?'VIRTUAL ACTION':ev?'OPERATOR STEP':source==='archive'?'UNTRAINED OUTPUT':'PROPOSED ACTION'
  this.label(sub,x,224,orange)
  let s=f.choice[0].toUpperCase()+f.choice.slice(1)
  this.text(s,x,286,53,ink,600)
  const vals=f.states.at(-1).slice(-5),max=Math.max(.09,...vals.map(abs))*1.03
  const ctx=this.c
  for(let i=0;i<5;i++){
   const j=[1,2,3,0,4][i],y=338+i*47
   const selected=j===names.indexOf(s),v=vals[j]
   this.text(names[j],x,y,20,selected?orange:muted,selected?600:450)
   this.box(x+102,y-11,151,6,2,'#243041')
   const pos=x+131
   this.line(pos,y-16,pos,y,'#667187')
   const len=clamp(v/max*122,-29,122)
   if(abs(len)>.2)this.box(pos+Math.min(0,len),y-11,abs(len),6,2,selected?orange:'#6d7c99')
  }
  this.line(x,560,x+253,560,'#263445')
  let main='No step',detail='No motor command'
  if(source==='course'){
   main=f.signal?'Arm signal':'Wheel travel'
   detail=f.signal?'Virtual goal reached':'L  '+f.wheel_left_cm.toFixed(1)+'    R  '+f.wheel_right_cm.toFixed(1)+' cm'
  }else if(ev){
   main=({preview:'Preview',waiting:'Awaiting USER',dispatch:'Attempting step',finished:'Step returned',aborted:'Cancelled',unconfirmed:'Unconfirmed'})[ev.phase]
   detail=ev.counts?'Δ counts   '+ev.counts[0]+'  /  '+ev.counts[1]:ev.phase==='finished'?'Servo target  '+ev.degrees+'°':ev.phase==='dispatch'?'Awaiting board':ev.phase==='unconfirmed'?'Check the robot':'No command confirmed'
  }else{
   main=source==='archive'?'Recorded pose':'Observation only'
   detail=source==='archive'?'No motor command':'No step reported'
  }
  this.text(main,x,608,25,ink,550)
  this.text(detail,x,643,18,muted,450)
 }
 solver(f,t,phase,source){
  const ctx=this.c
  this.line(66,740,1534,740,'#2a3547',1.2)
  const r=f.residuals,step=Math.floor(t)
  this.label(source==='balance'?'SWEEP REPLAY   /   5 S':'SWEEP REPLAY',67,792)
  this.text(String(step).padStart(2,'0'),65,852,53,ink,550)
  this.text('/ '+f.steps,148,849,29,muted,500)
  for(let j=0;j<32;j++)this.box(230+j*5.1,826,3,18,1,j<32*t/f.steps?mint:'#2b394b')
  this.line(440,778,440,858,'#2a3547')
  this.label('RESIDUAL',495,792)
  const rt=mix(r[step],r[Math.min(step+1,r.length-1)],t-step)
  this.text(rt?.toExponential(1)||'—',493,849,36,ink,500)
  const xx=i=>708+299*i/f.steps, yy=v=>779+clamp(-Math.log10(Math.max(v,1e-12))/9.6)*79
  const lim=yy(f.tolerance)
  ctx.setLineDash([4,5]);this.line(708,lim,1007,lim,'#72819a');ctx.setLineDash([])
  const path=(idx,color,width)=>{
   ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineJoin='round';ctx.beginPath()
   ctx.moveTo(708,yy(r[0]))
   for(let i=1;i<=idx;i++)ctx.lineTo(xx(i),yy(r[i]))
   if(idx%1)ctx.lineTo(xx(idx),yy(rt))
   ctx.stroke()
  }
  path(f.steps,'#414961',1.8);path(t,mint,2.9)
  this.glow(xx(t),yy(rt),0,19,.9);this.dot(xx(t),yy(rt),4.5,'#cbfff4')
  this.line(1055,778,1055,858,'#2a3547')
  this.label('DECISION TIME',1110,792)
  this.text(f.settle_ms.toFixed(2)+' ms',1108,849,39,ink,550)
  const done=phase>=1
  this.box(1363,792,170,54,27,done?'#102c2c':'#181e32',done?'#23554d':'#39405f')
  this.dot(1390,819,4.5,done?mint:ice)
  this.text(done?'Settled':'Settling',1410,826,21,done?mint:ice,550)
 }
 draw({pack,index=0,progress=1,clock=0,yaw=0,pitch=0,zoom=1,focus=false,hold=false,solo=false,message='Waiting for XRP'}){
  const c=this.c,w=this.canvas.width,h=this.canvas.height
  c.setTransform(w/1600,0,0,h/900,0,0)
  c.drawImage(this.bg,0,0,1600,900)
  const f=pack.frames?.[index],source=pack.source,wheel=source==='balance'
  if(!f){
   this.header(source,null,pack,0,focus,false)
   this.text(wheel?'Wheel learning':'No verified sensor frame',800,422,44,ink,550,'center')
   if(wheel)this.text('Read only   ·   No motor commands',800,535,19,lilac,500,'center')
   this.text(message.slice(0,98),800,479,22,muted,400,'center');return
  }
  this.connect(pack.graph,wheel?pack.balance.delta:undefined)
  const phase=clamp(progress/.78)
  const t=f.steps*(.29*phase+.71*phase*phase),step=Math.floor(t)
  const a=f.states[step],b=f.states[Math.min(f.steps,step+1)],prev=f.states[Math.max(0,step-1)]
  for(let i=0;i<83;i++){
   this.state[i]=mix(a[i],b[i],t-step)
   this.motion[i]=Math.min(1,abs(b[i]-prev[i])*3)
  }
  if(!solo&&!wheel)this.header(source,f,pack,index,focus,hold)
  this.camera(yaw,pitch,zoom*(solo?1.19:1))
  c.save();if(solo)c.translate(0,42)
  if(!solo){c.beginPath();c.rect(320,109,949,623);c.clip()}
  c.globalCompositeOperation='lighter'
  for(const [x,y,w,v] of this.dust){
   const X=800+(x*443+18*sin(clock*.12+w*8)),Y=402+(y*295+12*sin(clock*.14+v*17))
   const r=(2+v*4)*(.85+.15*sin(clock*.6+w*12))
   this.glow(X,Y,x<-.35?0:x>.4?3:1,r,.16+w*.51)
  }
  this.cortex(wheel)
  // Leave a brief optical afterglow of the preceding solved state. No smoothing
  // is applied to the numeric readouts or to the isolated single-settle view.
  const tail=!focus&&phase<.48?(1-phase/.48)**2:0
  const previous=index?pack.frames[index-1]:pack.previous
  if(previous&&tail){
   for(let i=0;i<83;i++){
    const a=clamp(abs(previous.states.at(-1)[i])*3.7)*tail
    if(a<.02)continue
    let u=this.units[i]
    this.glow(u.u,u.v,hue(i),106,a*.54)
    this.glow(u.u,u.v,hue(i),38,a*.79)
   }
  }
  if(wheel)this.changes(clock,pack.balance.choice,phase)
  else this.strands(clock,f.choice,phase)
  c.restore()
  if(wheel){
   this.wheelHeader(pack,progress,hold,solo)
   this.changeKey(pack.balance)
   if(!solo){
    this.wheelInfo(pack,f)
    this.solver(f,t,phase,source)
   }
   return
  }
  if(solo){
   this.label(source==='course'?'SIMULATION':source==='live'?((focus||hold?'XRP SNAPSHOT':'LIVE XRP')+'  /  '+(f.event?.phase?.toUpperCase()||'PROPOSAL')):'XRP RECORDING',67,836,muted)
   this.label('SWEEP REPLAY   '+step+' / '+f.steps,1532,836,mint,'right')
   return
  }
  this.sensors(f,source)
  if(source==='course')this.course(pack,f,index,focus?clamp((progress-.78)/.22):progress)
  this.action(f,source,phase)
  this.solver(f,t,phase,source)
 }
}
