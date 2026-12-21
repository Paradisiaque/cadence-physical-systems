// Miniature cutaway, centimetres. The simulator's +y points toward world −z.
import { RoundedBoxGeometry } from './vendor/RoundedBoxGeometry.js'
import { mergeGeometries } from './vendor/BufferGeometryUtils.js'

// Seeded grain and staggered board ends. All surface maps are generated locally.
function texture(T, wood) {
  const n=wood?1024:128, data=new Uint8Array(n*n*4)
  let seed=32768
  const noise=()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296
  const tau=2*Math.PI
  for(let y=0;y<n;y++){
    const row=Math.floor(y/64), v=y%64
    for(let x=0;x<n;x++){
      const i=4*(x+n*y), u=(x+row*173)%512
      let k
      if(wood){
        const grain=v+3*Math.sin(x*tau/n+row)+1.5*Math.sin(x*3*tau/n+v*.23)
        k=228+7*Math.sin(grain*.87)+4*Math.cos(grain*2.2)+8*(noise()-.5)
        k+=8*Math.sin(row*55+Math.floor((x+row*173)%1024/512)*19)
        if(!v||!u)k-=61
        if(v===1||u===1)k+=11
      }else k=225+28*(noise()-.5)+10*((x+y)%2)+7*(y%2)
      data[i]=data[i+1]=data[i+2]=Math.min(255,k)
      data[i+3]=255
    }
  }
  const map=new T.DataTexture(data,n,n)
  map.wrapS=map.wrapT=T.RepeatWrapping
  map.magFilter=T.LinearFilter;map.minFilter=T.LinearMipmapLinearFilter
  map.generateMipmaps=true;map.anisotropy=4;map.needsUpdate=true
  map.repeat.setScalar(wood?1/208:2)
  return map
}

// Woven border and fringe in a single masked surface to avoid coplanar layers.
function rugTexture(T){
  const w=536,h=408,data=new Uint8Array(w*h*4)
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const x=Math.abs((i+.5-w/2)/4),z=Math.abs((j+.5-h/2)/4)
    const edge=Math.min(64-x,51-z)
    let color=0x728f91
    if(edge<0){
      if(Math.abs(z-Math.round(z/2.75)*2.75)>.72||z>48)continue
      color=0xece1c4
    }else if(Math.abs(edge-3)<.4||Math.abs(edge-11)<.4)color=0xd9d8be
    else if(Math.abs(edge-5)<.4)color=0xa5bcad
    else if((Math.abs(z-43)+Math.abs(x-Math.round(x/10)*10)<2.2&&x<54)||
            (Math.abs(x-56)+Math.abs(z-Math.round(z/7)*7)<1.9&&z<39))color=0xe1dcc0
    const k=4*(w*j+i),weave=6*((i+j)%2)-4+3*(j%2)
    data[k]=(color>>16)+weave;data[k+1]=((color>>8)&255)+weave
    data[k+2]=(color&255)+weave;data[k+3]=255
  }
  const map=new T.DataTexture(data,w,h)
  map.colorSpace=T.SRGBColorSpace;map.generateMipmaps=true
  map.magFilter=T.LinearFilter;map.minFilter=T.LinearMipmapLinearFilter
  map.anisotropy=4;map.needsUpdate=true
  return map
}

export function createRoom(T,room){
  const group=new T.Group(), pi=Math.PI
  group.name='Maple room'
  const oak=0xae7045, walnut=0x72422c, ivory=0xfff4da, gold=0xd9a35c, sage=0x789989
  const buckets=new Map()
  let frame=new T.Matrix4()
  function place(x,y,z,angle=0,sx=1,sy=1,sz=1){
    frame=new T.Matrix4().makeRotationY(angle).scale(new T.Vector3(sx,sy,sz)).setPosition(x,y,z)
  }
  function add(geo,color,x,y,z,material='paint',rx=0,ry=0,rz=0){
    const g=geo.index?geo.toNonIndexed():geo
    g.applyMatrix4(new T.Matrix4().makeRotationFromEuler(new T.Euler(rx,ry,rz)).setPosition(x,y,z))
    g.applyMatrix4(frame)
    const c=new T.Color(color), rgb=new Float32Array(3*g.attributes.position.count)
    for(let i=0;i<rgb.length;i+=3)c.toArray(rgb,i)
    g.setAttribute('color',new T.BufferAttribute(rgb,3))
    if(!buckets.has(material))buckets.set(material,[])
    buckets.get(material).push(g)
  }
  function box(x,y,z,w,h,d,color,r=0,mat='paint',rx=0,ry=0,rz=0){
    const geo=r?new RoundedBoxGeometry(w,h,d,r>1?2:1,r):new T.BoxGeometry(w,h,d)
    add(geo,color,x,y,z,mat,rx,ry,rz)
  }
  function round(x,y,z,top,base,h,color,material='paint'){
    add(new T.CylinderGeometry(top,base,h,32),color,x,y,z,material)
  }
  function oval(x,y,z,w,h,d,color,angle=0,tilt=0,mat='paint'){
    const g=new T.SphereGeometry(1,14,9).scale(w,h,d)
    add(g,color,x,y,z,mat,0,angle,tilt)
  }
  const shape=new T.Shape(room.outline.map(([x,y])=>new T.Vector2(x,y)))
  const plinth=new T.ExtrudeGeometry(shape,{depth:5,bevelEnabled:false})
  add(plinth,walnut,0,-5.05,0,'paint',-pi/2)
  add(new T.ShapeGeometry(shape),0xf4d5ab,0,0,0,'maple',-pi/2)

  // The wall profile lies outside the measured inner perimeter.
  const flip=T.ShapeUtils.isClockWise(shape.getPoints())?-1:1
  room.outline.forEach(([x,y],i)=>{
    const [a,b]=room.outline[(i+1)%room.outline.length], len=Math.hypot(a-x,b-y)
    const angle=Math.atan2(b-y,a-x)+(flip<0?pi:0)
    place((x+a)/2,0,-(y+b)/2,angle)
    const h=(a-x)*flip>0?15:27
    box(0,(h-5)/2,3.5,len+6.8,h+5,5,0xbac6b7)
    box(0,-2.4,3.5,len+6.9,5,6.3,walnut,.35)
    box(0,2,3,len+5,4,5.9,ivory,.32)
    box(0,4.4,3,len+4,.9,5.4,0xe6dfc9,.2)
    const n=Math.max(1,Math.round(len/34)), step=len/n
    for(let j=0;j<n;j++){
      const u=-len/2+(j+.5)*step
      box(u,h/2+1,.88,step-4,h-10,.5,0xd9dfcf,.23)
      box(u,h/2+1,.55,step-6,h-12,.3,0xc4d2c2)
    }
    box(0,h-1.7,3,len+6,1.3,5.3,0xe2dec9,.25)
    box(0,h,3.1,len+6.95,2.2,6.2,ivory,.42)
  })

  const tableArea=room.obstacles.find(o=>o.kind==='table')
  if(tableArea){
    const [x,y,a,b]=tableArea.box
    place((x+a)/2,0,-(y+b)/2)
    add(new T.PlaneGeometry(134,102),0xffffff,0,.04,0,'rug',-pi/2)
  }

  function plant(x,y,z){
    round(x,y+4,z,6,4.3,8,0xd7875e)
    round(x,y+7.8,z,6.4,6.4,1.4,0xeaac82)
    round(x,y+8.56,z,5.5,5.5,.2,0x493426)
    for(let i=0;i<15;i++){
      const a=i*2.4, r=i<8?4.3:2.3, h=i<8?11.2:13.9
      oval(x+Math.cos(a)*r,y+h,z-Math.sin(a)*r,1.9,5.9,1.12,
           [0x376850,0x58825a,0x739958,0x9fb76c][i%4],a,i<8?-1.02:-.43)
    }
  }
  function book(x,y,z,w,d,color,a){
    box(x,y+1.6,z,w-.6,2.4,d-.45,ivory,.2,'paint',0,a)
    for(const dy of [.25,2.95])box(x,y+dy,z,w,.48,d,color,.18,'paint',0,a)
    box(x-Math.cos(a)*w/2,y+1.6,z+Math.sin(a)*w/2,.8,3.2,d,color,.35,'paint',0,a)
  }
  function table(){
    for(const s of [-1,1])for(const t of [-1,1]){
      box(s*18,24,t*21,4.5,48,4.5,oak,.6)
      box(s*18,2,t*21,4.65,4,4.65,gold,.4,'brass')
    }
    box(0,12,0,40,2.7,46,0xbc885b,1)
    box(0,45,0,44,9,50,0x496e62,1)
    box(0,49,0,47,2,53,0xc39869,.7)
    box(0,52,0,48,5,54,sage,2,'linen')
    plant(-10,54.5,-11)
    book(6,54.5,9,21,24,0x994f3f,-.16)
    book(7,57.7,9,18,22,0x274956,.06)
    box(7,60.94,6,11,.12,4,0xe7bc7c,0,'brass',0,.06)
    round(-12,55,10,5,5,.9,0xc3935c)
    round(-12,58,10,4,3.25,5.7,ivory)
    round(-12,60.9,10,3.38,3.38,.15,0x714130)
    oval(-8,58,10,1.7,1.9,.85,ivory)
  }
  function sofa(){
    for(const x of [-29,29])for(const z of [-11,11])
      round(x,5,z,2.5,1.7,10,walnut)
    box(0,17,0,68,17,30,0xb06629,4,'linen')
    box(0,44,-10,67,56,10,0xc78334,4,'linen')
    for(const s of [-1,1]){
      box(s*30.4,30,0,9,33,30.6,0xd7933b,4,'linen')
      box(s*13,28,3,25.7,10,24,0xe2a34a,3.4,'linen')
      box(s*13,51,-5,25.6,36,10,0xe2a04a,4.4,'linen',-.14)
      for(const h of [45,57])for(const a of [-6,6])
        oval(s*13+a,h,h===45?1.1:-.6,.88,.88,.6,0xb67332)
      box(s*17.2,42,6,15,17,7,s<0?0x396b65:0xf4ddae,3.4,'linen',-.2,0,s*.18)
      oval(s*17.2,42,9.6,.95,.95,.45,s<0?0x224e46:0xc1a479)
    }
  }
  function cabinet(){
    box(0,4,0,65,8,24,walnut,1)
    box(0,54,0,73,95,28,oak,1.2)
    box(0,101,0,75,3.2,31,0xd19c6e,.7)
    for(const s of [-1,1]){
      box(s*17.8,44,13.8,34.7,69,2.3,0xc98a56,.6)
      box(s*17.8,44,15,28,62,.3,0x96613e)
      for(let i=-6;i<=6;i++)box(s*17.8+i*2.15,44,15.23,1.54,61,.5,0xd5a36e,.24)
      box(s*2,48,15,1.5,15,.95,gold,.42,'brass')
      box(s*17.8,89,13.8,34.7,17,2.4,0xb67849,.7)
      box(s*17.8,89,15,12,1.75,.9,gold,.43,'brass')
    }
    book(-16,102.6,0,24,20,0x354e44,-.05)
    book(-15,105.8,0,21,19,0xad5847,.1)
    round(16,103.3,0,10.5,10,1.4,0x503731)
    round(16,105.4,0,10.5,6,3.5,0x8da598)
    round(16,107.2,0,9.5,9.5,.1,0x466a64)
  }
  function bin(){
    round(0,1.5,0,12,12,3,0x883e33)
    round(0,22.5,0,14,12,41,0xbc6453)
    for(let i=0;i<36;i++){
      const a=i*pi/18
      box(13*Math.sin(a),22.5,13*Math.cos(a),1.05,40,1.1,0xe18a72,.5,'paint',.048*Math.cos(a),a,-.048*Math.sin(a))
    }
    round(0,43,0,15,15,2,0x944638)
    round(0,45,0,14.5,15,2,0xe38b78)
    round(0,46.4,0,12.6,13,.8,0xd47966)
    box(0,47.4,0,9,1.2,2,0x864335,.5)
  }
  const models={table:[table,48,74,54],sofa:[sofa,70,72,31],cabinet:[cabinet,75,110,31],bin:[bin,30,48,30]}
  for(const {kind,box:bounds,height} of room.obstacles){
    const [a,b,c,d]=bounds, w=c-a, depth=d-b
    const [draw,W,H,D]=models[kind]
    const turn=(kind==='sofa'||kind==='cabinet')&&w<depth
    place((a+c)/2,0,-(b+d)/2,turn?pi/2:0,(turn?depth:w)/W,height/H,(turn?w:depth)/D)
    draw()
  }
  for(const [name,geos] of buckets){
    const style={vertexColors:true,roughness:.78}
    if(name==='maple')Object.assign(style,{map:texture(T,true),roughness:.64,polygonOffset:true,polygonOffsetUnits:-1})
    if(name==='rug')Object.assign(style,{map:rugTexture(T),alphaTest:.5,roughness:1,polygonOffset:true,polygonOffsetUnits:-2})
    if(name==='linen')Object.assign(style,{map:texture(T,false),roughness:1})
    if(name==='brass')Object.assign(style,{metalness:.5,roughness:.36})
    const mesh=new T.Mesh(mergeGeometries(geos),new T.MeshStandardMaterial(style))
    mesh.name=name
    mesh.castShadow=name!=='maple'&&name!=='rug'; mesh.receiveShadow=true
    group.add(mesh)
  }
  return group
}
