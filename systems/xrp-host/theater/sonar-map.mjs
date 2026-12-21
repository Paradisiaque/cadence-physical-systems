// The front sensor measures individual echoes. Never join them into a wall or
// fill in space between bearings. Zero is the scan's starting direction.
const deg=Math.PI/180
const angle=n=>((Math.round(n*10)%3600+3600)%3600/10).toFixed(1)+'°'
const distance=cm=>Number.isFinite(cm)&&cm>0&&cm<=400
const polar=(a,r)=>[r*Math.sin(a*deg),-r*Math.cos(a*deg)]

export function createSonarMap(canvas,tip){
 const c=canvas.getContext('2d')
 let points=[],live=false,yaw=null,echo=null,cursor=null
 function draw(){
   const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(2,devicePixelRatio||1)
   if(w<90||h<90)return
   const width=Math.round(w*dpr),height=Math.round(h*dpr)
   if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height}
   c.setTransform(dpr,0,0,dpr,0,0)
   c.clearRect(0,0,w,h)
   c.translate(w/2,h/2)
   const radius=Math.min(w/2-35,h/2-22)
   const far=Math.max(echo||0,...points.map(p=>p[1]))
   const scale=[20,40,60,80,100,160,200,300,400].find(n=>n>=far)
   const project=(a,cm)=>polar(a,cm*radius/scale)
   function circle(x,y,r,color,fill=true){
     c.beginPath();c.arc(x,y,r,0,2*Math.PI)
     if(fill){c.fillStyle=color;c.fill()}else{c.strokeStyle=color;c.stroke()}
   }
   function line(from,to,color){
     c.strokeStyle=color;c.beginPath();c.moveTo(...from);c.lineTo(...to);c.stroke()
   }
   // The compass and rings are a reference grid, independent of scan coverage.
   c.lineWidth=1
   for(let a=0;a<360;a+=15){
     line(polar(a,radius-1),polar(a,radius+(a%90?3:6)),a%90?'#405875':'#829ab6')
     if(a%45===0)line([0,0],polar(a,radius),'#1c3048')
   }
   c.font='500 10px Inter,sans-serif'
   c.textBaseline='middle';c.textAlign='center'
   const rings=radius>=95?4:2
   for(let n=1;n<=rings;n++){
     const r=radius*n/rings
     circle(0,0,r,n===rings?'#3f5876':'#273d57',false)
     const [x,y]=polar(315,r)
     c.fillStyle='#87a0be';c.fillText((scale*n/rings)+(n===rings?' cm':''),x,y-5)
   }
   c.fillStyle='#98adca'
   c.fillText('90°',radius+21,0);c.fillText('270°',-radius-21,0)
   c.fillText('180°',0,radius+15)
   c.fillStyle='#ccdbee';c.fillText('0°  START',0,-radius-15)
   let nearest=null,near=13
   function mark(a,cm,current){
     const [x,y]=project(a,cm)
     line([0,0],[x,y],current?'#ffac74':live?'#68baff37':'#8797ab22')
     if(current)circle(x,y,9,'#ffa26d33')
     circle(x,y,current?4:2.6,current?'#ffad78':live?'#70bcff':'#8595a9')
     if(cursor){
       const d=Math.hypot(x+w/2-cursor.x,y+h/2-cursor.y)
       if(d<=near){near=d;nearest={x,y,a,cm,current}}
     }
   }
   for(const [a,cm] of points)mark(a,cm,false)
   // Heading may remain available when this ping had no echo. Draw the
   // orientation pointer alone in that case, with no inferred range.
   if(yaw!==null){
     c.save();c.rotate(yaw*deg)
     c.beginPath();c.moveTo(0,-12);c.lineTo(5,-3);c.lineTo(-5,-3)
     c.fillStyle='#e2f1ff';c.fill()
     c.restore()
   }
   circle(0,0,5,'#f0f8ff');circle(0,0,3,'#152439')
   if(echo!==null&&yaw!==null)mark(yaw,echo,true)
   tip.hidden=!nearest
   if(nearest){
     const {x,y,a,cm,current}=nearest
     circle(x,y,6,'#eef7ff',false)
     tip.textContent=(current?'Current':'Stored')+' · '+angle(a)+' · '+cm.toFixed(1)+' cm'
     tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,w/2+x+10))+'px'
     tip.style.top=Math.max(0,Math.min(h-tip.offsetHeight,h/2+y-32))+'px'
   }
 }
 canvas.onpointermove=e=>{cursor={x:e.offsetX,y:e.offsetY};draw()}
 canvas.onpointerleave=()=>{cursor=null;draw()}
 new ResizeObserver(draw).observe(canvas)
 return function update(scan,offline,paused,link){
   if(Array.isArray(scan?.points)){
     points=scan.points.filter(p=>Array.isArray(p)&&Number.isFinite(p[0])&&distance(p[1]))
   }else if(!offline&&!paused)points=[]
   live=!offline&&!paused&&scan?.live===true
   yaw=live&&Number.isFinite(scan.yaw)?scan.yaw:null
   echo=live&&distance(scan.cm)?scan.cm:null
   const count=points.length+' / '+(scan?.bins||120)
   const bearing=yaw===null?'—':angle(yaw)
   const front=echo===null?(live?'No echo':'—'):echo.toFixed(1)+' cm'
   const status=live?'Live'+link:paused?'Paused':offline?'Offline':'Waiting'
   const state=document.getElementById('scanState')
   state.textContent=status+(!live&&points.length?' · Last scan':'')
   state.classList.toggle('active',live)
   document.getElementById('coverage').textContent=count
   document.getElementById('bearing').textContent=bearing
   document.getElementById('frontEcho').textContent=front
   document.getElementById('mapStatus').textContent=offline?'Scan unavailable.':
     paused?'Scan paused.':scan?.status||'Waiting for sonar and heading.'
   canvas.setAttribute('aria-label',state.textContent+'. Measured directions '+count+
     '. Bearing '+bearing+'. Front echo '+front+'. Blank areas are unknown.')
   draw()
   return {status:document.getElementById('mapStatus').textContent,live,yaw,cm:echo,
     points,bins:scan?.bins||120}
 }
}
