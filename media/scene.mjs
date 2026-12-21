// Node only. Bake the repository's original XRP mesh and cutaway room to vertex streams.
import * as T from '../experiments/005-xrp-navigation/vendor/three.module.min.js'
import {buildXRP} from '../experiments/005-xrp-navigation/xrp-model.js'
import {RoundedBoxGeometry} from '../experiments/005-xrp-navigation/vendor/RoundedBoxGeometry.js'
import {readFileSync} from 'node:fs'

const {rectangles}=JSON.parse(readFileSync(new URL('../experiments/007-xrp-spatial/trajectory.json',import.meta.url)))
const buffers=[[],[],[],[]] // room, body, left and right wheels
function bake(geo,color,target,kind){
 const g=geo.index?geo.toNonIndexed():geo
 const {position:p,normal:n}=g.attributes
 const [r,green,b]=color.toArray()
 for(let i=0;i<p.count;i+=3){
   const wheel=kind==='drive' && [i,i+1,i+2].every(j=>Math.abs(p.getX(j))>=74 && Math.abs(p.getX(j))<82 && Math.hypot(p.getY(j)-30,p.getZ(j)+48)<30.1)
   const out=wheel?buffers[p.getX(i)>0?2:3]:buffers[target]
   for(let j=i;j<i+3;j++){
     let x=p.getX(j),y=p.getY(j),z=p.getZ(j)
     if(target===1){ x/=10;y/=10;z=z/10+4.8; if(wheel)y-=3 }
     out.push(x,y,z,n.getX(j),n.getY(j),n.getZ(j),r,green,b)
   }
 }
}
for(const mesh of buildXRP(T).root.children)bake(mesh.geometry,mesh.material.color,1,mesh.name)
function box(x,y,z,w,h,d,r,c) {
 const g=r?new RoundedBoxGeometry(w,h,d,2,r):new T.BoxGeometry(w,h,d)
 bake(g.translate(x,y,z),new T.Color(c),0)
}
rectangles.forEach(([x0,y0,x1,y1],i)=>{
 const x=(x0+x1)/2,z=-(y0+y1)/2,w=x1-x0,d=y1-y0
 const wall=i<4,h=wall?6:11
 box(x,h/2,z,w,h,d,wall?.48:1.15,wall?0x6b879c:0xb2c4ca)
 box(x,.6,z,w+.13,1.2,d+.13,.32,0x43596c)
 box(x,h+.02,z,w-.7,.38,d-.7,.18,wall?0x9db5be:0xd4dedb)
 if(!wall) {
   // Recesses and registration lines on a low block, independent of sensing.
   for(const s of [-1,1])for(const t of [-1,1]){
     const xx=x+s*(w/2-2),zz=z+t*(d/2-2)
     box(xx-s*1.3,h+.24,zz,2.9,.05,.30,0,0x527384)
     box(xx,h+.24,zz-t*1.3,.30,.05,2.9,0,0x527384)
   }
 }
})
for(const data of buffers){
 const bytes=Buffer.from(new Float32Array(data).buffer), n=Buffer.alloc(4)
 n.writeUInt32LE(bytes.length)
 process.stdout.write(n);process.stdout.write(bytes)
}
