// One 3D coordinate system for the illustrated hardware and the Cadence graph.
// The composited 16:9 canvas is also the source for film capture.
import * as T from './vendor/three.module.min.js'
import {buildXRP} from './xrp-model.js'
import {createSoftwareRenderer} from './xrp-software.js'

const TAU=2*Math.PI, {sin,cos,abs}=Math
const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(v,b))
const lerp=(a,b,t)=>a+(b-a)*t
const ink='#f0f5ff',muted='#9baec9',faint='#637993',navy='#080f1d'
const mint='#41f7da',blue='#64cfff',violet='#ae93ff',amber='#ff9861'
const colors=[mint,violet,blue,amber]
const higher='#44ffbb',lower='#ff834f',activity='#c3b6ff'
const amount=n=>n.toLocaleString('en-US')
const caps=s=>s?s.charAt(0).toUpperCase()+s.slice(1):'Refused'
const signed=x=>(x>0?'+':'')+x
const v=(x,y,z)=>new T.Vector3(x,y,z)
const canvas=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h})
const expected=[['sensory',0,46],['module_0',46,32],['association',78,24],
 ['prefrontal',102,24],['motor',126,6],['observer_0',132,8],['history',140,46],
 ['recall',186,46],['next',232,46]]

// XRP local millimetres. +Z is forward, +X is the robot's own left.
// Memory and prediction units follow the same channel addresses as sensory units.
export function placement(){
 const nodes=[]
 function put(i,part,k,x,y,z){
  if(nodes[i])throw Error('Duplicate XRP address')
  nodes[i]={i,part,k,p:v(x,y,z),screen:v(0,0,0)}
 }
 for(const [bank,base] of [0,140,186,232].entries()){
  const height=[0,3,5.6,8][bank]
  for(const s of [1,-1]){
   for(let j=0;j<10;j++){
    const a=TAU*j/10+bank*.23,r=4.2+bank*1.48
    put(base+(s===1?0:10)+j,'line',bank?2:0,s*13+r*cos(a),5.1-height*.65,42+r*sin(a))
   }
   // The encoder board sits at the forward end of the motor.
   put(base+(s===1?36:37),s===1?'encL':'encR',bank?2:0,s*(59+(bank?3.6*cos(bank*TAU/3):0)),
       21+(bank?3.6*sin(bank*TAU/3):0),10.5)
  }
  for(let j=0;j<10;j++){
   const s=j<5?1:-1,a=TAU*(j%5)/5+bank*.38,r=4+bank*1.8
   put(base+20+j,'sonar',bank?2:0,s*13.45+r*cos(a),24+r*sin(a),64+height*.43)
  }
  for(let j=0;j<6;j++){
   const a=TAU*j/6+.29*bank,r=3.3+bank*1.32
   put(base+30+j,'imu',bank?2:0,-15.24+r*cos(a),37.2+height,-12.13+r*sin(a))
  }
  for(let j=0;j<8;j++)put(base+38+j,'board',bank?2:1,(j-3.5)*4.6,39+bank*3.8,-29.5)
 }
 for(const s of [1,-1]){
  for(let j=0;j<2;j++)put((s===1?126:128)+j,s===1?'motorL':'motorR',3,s*61,31.5,-34-j*8)
 }
 for(let j=0;j<2;j++)put(130+j,'arm',3,-41,61+j*5,-100+j*3)
 // Lift the processing layers just above the RP2350 so each plane can be inspected.
 for(const [first,n,h,rx,rz] of [[46,32,45,26,20],[78,24,51,22,17],[102,24,57,18,15],[132,8,62,11,8]]){
  for(let j=0;j<n;j++){
   const r=Math.sqrt((j+.65)/n),a=j*2.39996+h
   put(first+j,'board',1,rx*cos(a)*r,h+sin(a*3)*1.3,-6+rz*sin(a)*r)
  }
 }
 return nodes
}

function bloom(color){
 const tile=canvas(100,100),c=tile.getContext('2d'),g=c.createRadialGradient(50,50,0,50,50,50)
 for(const [at,alpha] of [[0,'ff'],[.08,'cb'],[.18,'70'],[.4,'26'],[.68,'0a'],[1,'00']])
  g.addColorStop(at,color+alpha)
 c.fillStyle=g;c.fillRect(0,0,100,100)
 return tile
}
function backdrop(){
 const bg=canvas(1920,1080),c=bg.getContext('2d');c.scale(1.2,1.2)
 const g=c.createRadialGradient(805,405,25,805,405,800)
 g.addColorStop(0,'#182946');g.addColorStop(.53,'#0a1428');g.addColorStop(1,'#050916')
 c.fillStyle=g;c.fillRect(0,0,1600,900)
 for(let x=8;x<1600;x+=21)for(let y=12;y<900;y+=21){
  c.fillStyle='rgba(146,191,246,'+(.04+.105*Math.exp(-((x-800)**2+(y-430)**2)/270000))+')'
  c.fillRect(x,y,1.15,1.15)
 }
 return bg
}
function renderer(root){
 let surface=canvas(1920,1080),gl
 try{
  gl=new T.WebGLRenderer({canvas:surface,alpha:true,antialias:true,preserveDrawingBuffer:true})
 }catch{
  surface=canvas(1600,900)
  const raster=createSoftwareRenderer(surface,root)
  return {surface,software:true,render:(camera,moving)=>raster(camera,moving)}
 }
 const scene=new T.Scene()
 scene.add(root,new T.HemisphereLight(0xe0efff,0x647795,1.3))
 for(const [c,p,x,y,z] of [[0xeff9ff,2.45,-100,160,70],[0x9fcaff,2.15,150,40,-185],[0xfce7d6,1.2,110,85,160],[0x8faaff,1,-50,-80,130]]){
  const light=new T.DirectionalLight(c,p);light.position.set(x,y,z);scene.add(light)
 }
 return {surface,render:camera=>gl.render(scene,camera)}
}

export function createRobot(screen){return new RobotScene(screen)}

class RobotScene{
 constructor(screen){
  this.c=screen.getContext('2d')
  this.bg=backdrop();this.flare=[...colors,higher,lower,activity].map(bloom)
  const {root}=buildXRP(T)
  this.camera=new T.OrthographicCamera(-160,160,90,-90,1,1800)
  this.engine=renderer(root)
  this.nodes=placement()
  this.targets=[];this.selected=null
  this.vertices=[]
  for(const mesh of root.children){
   const a=mesh.geometry.attributes.position
   for(let i=0;i<a.count;i+=91)this.vertices.push(new T.Vector3().fromBufferAttribute(a,i))
  }
 }
 select(id){this.selected=id}
 pick(x,y){
  let hit=this.targets.find(a=>abs(a.x-x)<132&&abs(a.y-y)<(a.imu?14:52))?.id
  let min=30
  if(!hit)for(const n of this.nodes){
   const d=Math.hypot(x-n.screen.x,y-n.screen.y)
   if(d<min){min=d;hit=n.part}
  }
  this.select(this.selected===hit?null:hit||null)
 }
 text(t,x,y,size,col=ink,weight=500,align='left',spacing=0){
  const c=this.c
  c.font=weight+' '+size+'px Inter, sans-serif';c.textAlign=align;c.fillStyle=col
  c.letterSpacing=spacing+'px';c.fillText(t,x,y);c.letterSpacing='0px'
 }
 label(t,x,y,col=muted,align='left'){this.text(t,x,y,15,col,620,align,1.8)}
 dot(x,y,r,color){const c=this.c;c.beginPath();c.arc(x,y,r,0,TAU);c.fillStyle=color;c.fill()}
 line(x,y,u,w,color,width=1){
  const c=this.c;c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(x,y);c.lineTo(u,w);c.stroke()
 }
 glow(x,y,k,r,alpha){
  const c=this.c;c.globalAlpha=clamp(alpha)
  c.drawImage(this.flare[k],x-r,y-r,r*2,r*2);c.globalAlpha=1
 }
 project(point){
  point.project(this.camera)
  point.x=800*(1+point.x);point.y=450*(1-point.y)
  return point
 }
 orient(yaw,pitch,zoom,solo){
  const cam=this.camera,angle=.77-(yaw+.29),elevation=clamp(.45+pitch+.205,-1.51,1.51)
  const key=[angle,elevation,zoom,solo].join('|')
  if(key===this.lastView)return
  const dir=v(sin(angle)*cos(elevation),sin(elevation),cos(angle)*cos(elevation))
  cam.position.copy(dir).multiplyScalar(640);cam.lookAt(0,0,0);cam.updateMatrixWorld()
  const ext=new T.Box3(),q=new T.Vector3()
  for(const p of this.vertices)ext.expandByPoint(q.copy(p).applyMatrix4(cam.matrixWorldInverse))
  const size=ext.getSize(v()),mid=ext.getCenter(v())
  const scale=Math.min((solo?1320:895)/size.x,(solo?770:588)/size.y)*zoom
  const centerY=mid.y-(solo?0:13)/scale
  cam.left=mid.x-800/scale;cam.right=mid.x+800/scale
  cam.bottom=centerY-450/scale;cam.top=centerY+450/scale
  cam.updateProjectionMatrix()
  for(const n of this.nodes)this.project(n.screen.copy(n.p))
  this.engine.render(cam,this.engine.software&&!!this.lastView)
  this.lastView=key
 }
 connect(graph){
  if(this.graph===graph)return
  if(JSON.stringify(graph.groups)!==JSON.stringify(expected)||graph.edges.length!==8176)
    throw Error('Unexpected XRPBrain layout.')
  this.graph=graph;this.lastFrame=null
  this.edges=graph.edges.map(([i,j,w],id)=>{
   const a=this.nodes[i],b=this.nodes[j]
   const offset=((id*137.5)%101)/101
   const p=a.p.clone().lerp(b.p,.5)
   const d=a.p.distanceTo(b.p)
   p.y+=d*(.1+offset*.4);p.z+=d*(offset-.5)*.38
   p.x+=d*sin(id*3.17)*.15
   const k=a.k===0?0:b.k===3?3:a.k
   return {a,b,w,k,p,id,offset,screen:v(),score:0}
  })
 }
 updateChanges(update){
  const id='learning|'+update.id+'|'+(this.selected||'')
  if(id===this.lastFrame)return
  this.lastFrame=id
  this.increased=0;this.decreased=0
  const ranked=[]
  // Match the original directed edge index before selecting or sorting.
  for(const e of this.edges){
   const delta=update.delta[e.id]
   if(delta===0)continue
   if(delta>0)this.increased++
   else this.decreased++
   if(this.selected&&e.a.part!==this.selected&&e.b.part!==this.selected)continue
   e.change=delta
   ranked.push(e)
  }
  ranked.sort((a,b)=>abs(b.change)-abs(a.change))
  // Keep the strongest overall and the strongest signed changes per route.
  // Otherwise one dense board-to-board bundle can obscure the entire robot.
  const bundles=new Map(),peak=abs(ranked[0]?.change||0)
  this.paths=[]
  for(const e of ranked){
   const local=e.a.part===e.b.part
   const key=e.a.part+'/'+e.b.part+'/'+(e.change>0?1:-1)
   const count=bundles.get(key)||0
   if(this.paths.length>=28&&count>=(local?22:this.selected?15:9))continue
   bundles.set(key,count+1)
   e.amount=Math.log1p(24*abs(e.change)/peak)/Math.log(25)
   this.paths.push(e)
   if(this.paths.length===144)break
  }
  this.paths.reverse()
 }
 updateFrame(f){
  const id=f.frame+'|'+(this.selected||'')
  if(id===this.lastFrame)return
  this.lastFrame=id
  const peak=this.nodes.map(({i})=>Math.max(...f.states.map(a=>abs(a[i]))))
  const groups=new Map()
  for(const e of this.edges){
   if(this.selected&&e.a.part!==this.selected&&e.b.part!==this.selected)continue
   const key=e.a.part+'-'+e.b.part
   if(!groups.has(key))groups.set(key,[])
   e.score=abs(e.w)*(.018+peak[e.a.i])
   groups.get(key).push(e)
  }
  // Thin dense bundles for legibility while retaining the strongest paths
  // per component pair. No interpolated or invented graph connections.
  this.paths=[]
  for(const group of groups.values()){
   group.sort((a,b)=>b.score-a.score)
   const top=group[0].score||1
   const local=group[0].a.part===group[0].b.part
   for(const e of group.slice(0,this.selected?72:local?62:18)){
    e.contrast=e.score/top
    this.paths.push(e)
   }
  }
 }
 anatomy(layer,learning){
  const c=this.c
  const q=this.project(v(0,0,-24)),r=this.project(v(85,0,-24)),s=this.project(v(0,0,77))
  c.save();c.transform((r.x-q.x)/85,(r.y-q.y)/85,(s.x-q.x)/101,(s.y-q.y)/101,q.x,q.y)
  const shadow=c.createRadialGradient(0,0,35,0,0,115)
  shadow.addColorStop(0,'#000714bf');shadow.addColorStop(1,'#00051000')
  c.fillStyle=shadow;c.fillRect(-125,-125,250,250)
  for(const radius of [113,119]){
   c.beginPath();c.arc(0,0,radius,0,TAU)
   c.strokeStyle=radius===113?'#7fbafa36':'#92bdff19';c.lineWidth=.26;c.stroke()
  }
  for(let i=0;i<120;i++){
   const a=i*TAU/120,b=i%10?116:113
   this.line(cos(a)*b,sin(a)*b,cos(a)*119,sin(a)*119,i%10?'#8bb8f233':'#9ad1ff88',.23)
  }
  c.restore()
  c.globalAlpha=learning?[.53,.05,1][layer]:[.71,.08,1][layer]
  c.drawImage(this.engine.surface,0,0,1600,900);c.globalAlpha=1
 }
 changeNetwork(state,progress){
  const c=this.c,hot=clamp(progress/.34),sparks=[]
  // A fixed visual pulse illustrates one completed change. Its travel time
  // is independent of the measured update duration and the following solve.
  const surge=sin(hot*Math.PI),unfold=clamp((progress-.34)/.56)
  c.save();c.globalCompositeOperation='source-over';c.lineCap='round'
  for(const e of this.paths){
   const a=e.a.screen,b=e.b.screen,h=this.project(e.screen.copy(e.p))
   const local=e.a.part===e.b.part,up=e.change>0,color=up?higher:lower
   const intensity=(.15+.85*e.amount)*(local?.68:1)
   const power=intensity*(.74+surge*.26)
   c.beginPath();c.moveTo(a.x,a.y);c.quadraticCurveTo(h.x,h.y,b.x,b.y)
   c.strokeStyle=color
   // Source-over avoids additive white patches where dense paths intersect.
   c.globalAlpha=.12*power;c.lineWidth=5+5*e.amount;c.stroke()
   c.globalAlpha=.085+.76*power;c.lineWidth=.6+1.65*power;c.stroke()
   if(hot>=1||e.amount<.04)continue
   const t=clamp(hot*1.34-e.offset*.34),s=1-t
   if(t===0||t===1)continue
   const x=s*s*a.x+2*s*t*h.x+t*t*b.x,y=s*s*a.y+2*s*t*h.y+t*t*b.y
   sparks.push([x,y,up?4:5,color,intensity*sin(Math.PI*t)])
  }
  c.globalAlpha=1
  for(const [x,y,k,color,a] of sparks){
   this.glow(x,y,k,13+19*a,.92*a)
   c.globalAlpha=.08+.9*a
   this.dot(x,y,.9+2.05*a,color)
   this.dot(x,y,.5+a*.85,k===4?'#cefff2':'#fff0d4')
  }
  c.globalAlpha=1
  for(const {i,screen:{x,y},k,part} of this.nodes){
   const strength=clamp(Math.sqrt(abs(state[i])*1.85))
   const dim=this.selected&&this.selected!==part?.14:1
   const radius=(k===3?4:k===2?1.05:k===0?2.2:1.7)+strength*1.7
   const light=dim*(.24+.76*strength)*(.64+.36*clamp(unfold*8))
   if(strength>.04)this.glow(x,y,6,7*radius,.67*light)
   c.globalAlpha=light
   this.dot(x,y,radius+.65,'#111837')
   this.dot(x,y,radius,activity)
   if(strength>.26)this.dot(x,y,.46*radius,'#eeeaff')
  }
  c.restore()
 }
 network(state,clock){
  const c=this.c
  c.save();c.globalCompositeOperation='screen'
  for(const e of this.paths){
   const a=e.a.screen,b=e.b.screen,h=this.project(e.screen.copy(e.p))
   const signal=abs(state[e.a.i]*e.w)
   const bright=clamp(Math.sqrt(signal)*2.9)*Math.sqrt(e.contrast)
   const local=e.a.part===e.b.part
   c.beginPath();c.moveTo(a.x,a.y);c.quadraticCurveTo(h.x,h.y,b.x,b.y)
   c.lineWidth=local?.55:.62+.80*bright
   c.globalAlpha=(local?.038:.03)+bright*(local?.18:.62)
   c.strokeStyle=colors[e.k];c.stroke();c.globalAlpha=1
   if(bright>.15&&e.offset>.56){
    const t=(clock*.63+e.offset*3.18)%1,u=1-t
    const x=u*u*a.x+2*u*t*h.x+t*t*b.x,y=u*u*a.y+2*u*t*h.y+t*t*b.y
    this.glow(x,y,e.k,14,bright);this.dot(x,y,.6+1.55*bright,colors[e.k])
   }
  }
  for(const {i,screen:{x,y},k,part} of this.nodes){
   const a=clamp(Math.sqrt(abs(state[i])*1.8)),muted=this.selected&&this.selected!==part
   const size=k===3?5.1:k===0?2.45:k===1?1.95:1.15
   const r=size+a*(k===3?2:1.53)
   const dim=muted?.18:1
   this.glow(x,y,k,6*r,(.2+.76*a)*dim)
  }
  c.globalCompositeOperation='source-over'
  for(const {i,screen:{x,y},k,part} of this.nodes){
   const a=clamp(Math.sqrt(abs(state[i])*1.8)),dim=this.selected&&this.selected!==part
   const r=(k===3?4.2:k===2?1.36:1.92)+a*1.45
   c.globalAlpha=(dim?.17:1)*(.49+.51*a)
   this.dot(x,y,r+.95,'#0a1232')
   this.dot(x,y,r,colors[k])
   if(a>.15)this.dot(x,y,.52*r,ink)
   c.globalAlpha=1
  }
  c.restore()
 }

 learningLabels(f,update){
  const labels=[]
  for(const [index,side,name,port] of [[1,0,'RIGHT','Motor R'],[0,1,'LEFT','Motor 3']]){
   const next=update.next?update.next[index]+'%':'—'
   const suffix=index?'R':'L'
   labels.push(['motor'+suffix,index?129:127,side,201,name+' EFFORT',
     update.effort[index]+'% → '+next,update.next?'Used   →   Proposed':'Used   ·   Next blocked',activity])
   labels.push(['enc'+suffix,36+index,side,353,name+' ENCODER',
    signed(update.counts[index])+' counts',port+'   /   Measured',blue])
  }
  const gap=abs(update.gap),lead=update.counts[0]>update.counts[1]?'Left':'Right'
  const result=gap===0?'Even':lead+' ahead'
  if(update.memory_summary)this.memoryReadout(update)
  else labels.push(
   ['sonar',24,0,507,'ULTRASONIC',f.row.cm.toFixed(1)+' cm','Range after pulse',blue],
   ['line',5,1,507,'LINE SENSORS',f.row.left.toFixed(3)+'    '+f.row.right.toFixed(3),'Left   /   Right reflectance',blue])
  labels.push(
   ['board',67,0,663,'WHEEL GAP',gap+' count'+(gap===1?'':'s'),result+'   ·   Target ≤ '+update.tolerance,activity],
   ['arm',130,1,663,'AFTER LEARNING',caps(f.choice),f.reason?'Output refused':'Proposal   ·   Arm '+(f.slots[2]?'signal':'at rest'),activity])
  return labels
 }
 memoryReadout(update){
  // This window lives in the host. No leader pointing at a fictitious neuron.
  const c=this.c,m=update.memory_summary,latest=update.memory.at(-1)
  c.save()
  this.label('LAST 5   /   LEFT − RIGHT',60,482,blue)
  update.memory.forEach(({delta_encoder_counts:[left,right],trim},i)=>{
   const same=trim===latest.trim,x=60+i*48
   c.fillStyle=same?'#64cfff25':'#9baec910'
   c.beginPath();c.roundRect(x,495,43,37,6);c.fill()
   const diff=left-right
   this.text(signed(diff),x+21.5,520,abs(diff)>=100?15:19,same?ink:muted,600,'center')
   if(same)this.line(x+6,532,x+37,532,blue,2)
  })
  this.text('Blue marks matching effort',60,557,16,muted,450)
  this.label('MEAN INPUT   /   '+m.comparable+' OF 5',1305,482,blue)
  this.text(m.cue_counts[0]+' L   ·   '+m.cue_counts[1]+' R',1305,522,30,ink,560)
  this.text('Leads   L '+m.left_ahead+'   R '+m.right_ahead+'   ·   Need 3',1305,557,16,muted,450)
  c.restore()
 }
 labels(f,state,update){
  const c=this.c,row=f.row
  const delta=row.delta_encoder_counts
  const measure=i=>delta?signed(delta[i])+' counts':'Unavailable'
  const encoderSource=delta?(f.profile==='demo'?'Simulated change':'Measured change'):'See Pulse replay'
  const drive=i=>f.reason?'Refused':f.slots[i]?'Drive':'Stop'
  const caption=row.imu?'6 axes · '+Math.hypot(...row.imu.slice(0,3)).toFixed(2)+' g':'IMU unavailable'
  const labels=update?this.learningLabels(f,update):[
   ['arm',130,0,201,'SERVO ARM',f.reason?'Refused':f.slots[2]?'Signal':'Rest','2 output neurons',amber],
   ['motorR',129,0,353,'RIGHT MOTOR',drive(1),'Motor R   /   2 outputs',amber],
   ['encR',37,0,507,'RIGHT ENCODER',measure(1),encoderSource,mint],
   ['sonar',24,0,663,'ULTRASONIC',row.cm.toFixed(1)+' cm','10 distance inputs',mint],
   ['board',67,1,201,'CONTROLLER','RP2350',caption,violet],
   ['motorL',127,1,353,'LEFT MOTOR',drive(0),'Motor 3   /   2 outputs',amber],
   ['encL',36,1,507,'LEFT ENCODER',measure(0),encoderSource,mint],
   ['line',5,1,663,'LINE SENSORS',row.left.toFixed(3)+'    '+row.right.toFixed(3),'Left   /   Right reflectance',mint]
  ]
  this.targets=[]
  // Keep callouts off the model. Leaders stay attached through a full rotation.
  for(const [id,index,side,y,name,value,detail,col] of labels){
   const imu=!update&&id==='board'&&this.selected==='imu'
   const x=side?1305:60,a=side?1284:303,t=this.nodes[imu?30:index].screen
   const active=id===this.selected||imu,dim=this.selected&&!active
   this.targets.push({id,x:x+113,y:y+4})
   if(!update&&id==='board')this.targets.unshift({id:'imu',x:x+113,y:y+46,imu:true})
   const elbow=side?1225:365
   c.save();c.globalAlpha=dim?.24:1
   c.beginPath();c.moveTo(a,y);c.lineTo(elbow,y)
   c.lineTo(t.x+(side?19:-19),t.y);c.lineTo(t.x,t.y)
   c.strokeStyle=col+(active?'fa':'86');c.lineWidth=active?1.9:1;c.stroke()
   c.beginPath();c.arc(t.x,t.y,active?13:8,0,TAU);c.strokeStyle=col;c.stroke()
   this.dot(a,y,3.3,col)
   this.label(name,x,y-23,col)
   const size=value.length>=12?27:32
   this.text(value,x,y+17,size,value==='Unavailable'?muted:ink,560)
   this.text(detail,x,y+46,16,!update&&id==='board'?mint:muted,450)
   c.restore()
  }
 }
 header(pack,f,hold,progress){
  const c=this.c
  c.save();c.translate(60,54)
  for(let i=0;i<3;i++){
   c.beginPath();c.moveTo(i*12,31);c.lineTo(i*12+12,0);c.lineWidth=7
   c.strokeStyle='#ff8148';c.stroke()
  }
  c.restore()
  this.text('Cadence',116,83,36,ink,650)
  this.text('XRP',311,83,36,muted,420)
  this.line(290,52,290,88,'#7696bb88')
  if(pack.mode==='learning'){
   const w=pack.learning
   const phase=progress<.34?'Weight changes':progress<1?'Prediction after learning':'Update complete'
   const status=pack.disconnected?'OFFLINE   /   SAVED':hold?'HELD REPLAY':
    progress<1?(pack.newLesson?'NEW MEASUREMENT':'SAVED REPLAY'):'LATEST SAVED UPDATE'
   this.label('XRPBRAIN   /   '+phase.toUpperCase(),800,61,activity,'center')
   this.text('278 neurons   ·   '+(w.memory?'5-pulse memory   ·   ':'')+'5 s replay   ·   Read only',800,91,18,muted,500,'center')
   this.label(status,1540,59,pack.newLesson&&!pack.disconnected?mint:blue,'right')
   const origin=w.origin==='recorded'?'Recorded trial':'Hardware trial'
   this.text(origin+'   /   '+w.time.slice(11,19)+' UTC',1540,91,18,ink,500,'right')
   this.line(60,118,1540,118,'#8db3df35')
   return
  }
  const tone=pack.mode==='demo'?amber:pack.mode==='live'?mint:blue
  this.label((hold?'HELD   /   ':'')+f.label.toUpperCase(),800,61,tone,'center')
  const power=pack.mode==='live'?(f.row.powered===true?'   ·   Motor power on':f.row.powered===false?'   ·   Motor power off':'   ·   Power unknown'):''
  this.text('Read only'+power,800,90,18,muted,500,'center')
  this.label('PROPOSAL',1540,55,muted,'right')
  this.text(caps(f.choice),1540,92,33,f.choice?ink:amber,600,'right')
  this.line(60,118,1540,118,'#8db3df35')
 }
 weightTotals(update,layer){
  this.label('WEIGHTS CHANGED',60,797)
  this.text(amount(update.changed),60,842,33,ink,600)
  this.text('/ 8,176',175,841,22,muted,500)
  this.line(283,788,283,849,'#8db3df42')
  this.text('+ '+amount(this.increased)+' higher',317,804,20,higher,600)
  this.text('− '+amount(this.decreased)+' lower',317,842,20,lower,600)
  this.line(513,788,513,849,'#8db3df42')
  this.label('UPDATE TIME',547,797)
  this.text(update.learn_ms.toFixed(2)+' ms',547,842,27,ink,560)
  const focused=this.selected&&this.nodes.find(n=>n.part===this.selected)
  const component=focused?({line:'Line sensors',motorL:'Left motor',motorR:'Right motor',
   encR:'Right encoder',encL:'Left encoder',arm:'Servo arm',imu:'IMU',board:'Controller',sonar:'Sonar'})[this.selected]:'All components'
  const paths=this.paths.length===1?'path':'paths'
  const detail=layer===2?'Chassis only':component+'   ·   '+this.paths.length+' highlighted '+paths
  this.text(detail,60,873,16,muted,450)
  if(layer!==2){
   this.dot(548,867,4,activity)
   this.text('Node activity',563,873,16,activity,520)
  }
 }
 summary(f,state,sweep,residual,settled,update,layer){
  const c=this.c
  this.line(60,755,1540,755,'#8db3df42')
  if(update)this.weightTotals(update,layer)
  else if(this.selected){
   const subset=this.nodes.filter(n=>n.part===this.selected)
   const descriptions={
    arm:'Servo arm  /  Rest and signal',line:'Line sensors  /  Left and right',
    motorL:'Motor 3  /  Stop and drive',motorR:'Motor R  /  Stop and drive',
    encL:'Left encoder  /  Count change',encR:'Right encoder  /  Count change',
    sonar:'Sonar  /  Range inputs',imu:'IMU  /  Acceleration and rotation',board:'Controller  /  Processing and context'}
   const peak=Math.max(...subset.map(n=>abs(state[n.i])))
   this.label('INSPECTING   /   '+subset.length+' NEURONS',60,797,violet)
   this.text(descriptions[this.selected],60,839,24,ink,560)
   this.label('PEAK ACTIVITY',553,797)
   this.text(peak.toFixed(3),553,839,30,ink,580)
  }else{
   this.label('XRPBRAIN   /   NETWORK',60,797)
   this.text('278',60,842,33,ink,600);this.text('neurons',132,841,18,muted)
   this.text('8,176',236,842,33,ink,600);this.text('synapses',334,841,18,muted)
   for(const [j,label] of ['Sensors','Processing','Memory','Outputs'].entries()){
    const x=j%2?610:486,y=j<2?799:835
    this.dot(x,y-5,4.4,colors[j]);this.text(label,x+13,y,16,ink)
   }
  }
  this.line(748,788,748,849,'#8db3df42')
  this.label(update?'AFTER   /   SWEEP':'SWEEP',788,797)
  this.text(String(Math.floor(sweep)),788,842,32,ink,600)
  this.text('/ '+f.steps,861,841,20,muted)
  this.label('RESIDUAL',971,797)
  this.text(residual.toExponential(1),971,841,28,ink,570)
  const vals=f.residuals.map(x=>Math.log10(Math.max(1e-11,x))),lo=Math.min(...vals),hi=Math.max(...vals)
  const xs=f.sweeps.map(s=>1110+172*s/Math.max(1,f.steps))
  const ys=vals.map(n=>795+43*(hi-n)/Math.max(.001,hi-lo))
  const traceColor=update?activity:mint
  for(let n=1;n<vals.length;n++)
    this.line(xs[n-1],ys[n-1],xs[n],ys[n],f.sweeps[n]<=sweep?traceColor:'#445677',2)
  const end=xs.findLastIndex((_,i)=>f.sweeps[i]<=sweep)
  this.dot(xs[end],ys[end],4.2,traceColor)
  this.label(settled?'SETTLED':update&&sweep===0?'BEFORE SOLVE':'SETTLING',1540,797,settled?traceColor:violet,'right')
  this.text(f.settle_ms.toFixed(2)+' ms',1540,841,30,ink,600,'right')
 }
 draw({pack,index,progress,clock,yaw,pitch,zoom,solo,layer,hold,message}){
  const c=this.c;c.setTransform(1.2,0,0,1.2,0,0)
  c.drawImage(this.bg,0,0,1600,900)
  const learning=pack.mode==='learning',update=learning?pack.learning:null
  this.orient(yaw,pitch,zoom,solo);this.anatomy(layer,learning)
  const f=pack.frames?.[index]
  if(!f){
   this.label('CADENCE   /   XRPBRAIN',800,81,mint,'center')
   this.text(message||'Waiting for sensors…',800,793,22,ink,550,'center')
   this.text(learning?'Watching for a completed weight update   ·   Read only':'Choose Pulse replay or Synthetic demo to inspect saved data.',800,835,18,muted,450,'center')
   return
  }
  this.connect(pack.graph)
  if(update)this.updateChanges(update)
  else this.updateFrame(f)
  const sweep=f.steps*clamp(update?(progress-.34)/.56:progress/.78)
  const j=Math.max(0,f.sweeps.findLastIndex(x=>x<=sweep)),k=Math.min(j+1,f.sweeps.length-1)
  const t=(sweep-f.sweeps[j])/Math.max(1,f.sweeps[k]-f.sweeps[j])
  const state=f.states[j].map((n,i)=>lerp(n,f.states[k][i],t))
  if(layer!==2){
   if(update)this.changeNetwork(state,progress)
   else this.network(state,clock)
  }
  if(!solo){
   this.header(pack,f,hold,progress)
   this.labels(f,state,update)
   this.summary(f,state,sweep,lerp(f.residuals[j],f.residuals[k],t),sweep===f.steps,update,layer)
  }
 }
}
