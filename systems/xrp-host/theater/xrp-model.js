import { RoundedBoxGeometry } from './vendor/RoundedBoxGeometry.js'
import { mergeGeometries } from './vendor/BufferGeometryUtils.js'

// Illustrated XRP v1. Layout based on SparkFun's assembled kit (27644).
// Millimetres, +Y up, +Z forward. Nominal 60 mm wheels on a 155 mm track.
export function buildXRP(T) {
  const root = new T.Group()
  root.name = 'XRP · v1'
  const V = (x,y,z) => new T.Vector3(x,y,z)
  const anchors = {
    range: V(0,24,64), line: V(0,8,50), controller: V(0,39,-8),
    drive: V(77.5,59,-48), servo: V(-38,62,-101), battery: V(7,18,-12)
  }
  const pi = Math.PI, q = pi/2
  const mat = (color,roughness=.54,metalness=.03) => new T.MeshStandardMaterial({color, roughness, metalness})
  const frame = mat(0x9fa9b3), edge = mat(0xb6c1cb), shadow = mat(0x56616e)
  const inset = mat(0x394450), rubber = mat(0x18191e,.77), black = mat(0x191c23,.43)
  const shell = mat(0x272933,.42), white = mat(0xf5efe1,.45)
  const pcb = mat(0xce1620,.38), red = mat(0xf32124,.43)
  const gold = mat(0xf5ba58,.36,.5), tin = mat(0xd6dce3,.28,.54)
  const screen = mat(0x777e88,.36,.45), green = mat(0x058164)
  const yellow = mat(0xffc117), blue = mat(0x285ace)
  const groups = {}
  let part = 'chassis'
  // Bake transforms and batch by component and material, keeping picking cheap.
  function add(g,m,x=0,y=0,z=0,rx=0,ry=0,rz=0) {
    if (g.index) g = g.toNonIndexed()
    g.deleteAttribute('uv')
    if (rx) g.rotateX(rx)
    if (ry) g.rotateY(ry)
    if (rz) g.rotateZ(rz)
    g.translate(x,y,z)
    const batch = groups[part] ??= new Map()
    if (!batch.has(m)) batch.set(m,[])
    batch.get(m).push(g)
  }
  function box(m,x,y,z,w,h,d,r=0,...rot) {
    const g = r ? new RoundedBoxGeometry(w,h,d,1,r) : new T.BoxGeometry(w,h,d)
    add(g,m,x,y,z,...rot)
  }
  const cyl = (m,x,y,z,r,h,axis='y',n=28) =>
    add(new T.CylinderGeometry(r,r,h,n),m,x,y,z,axis==='z'?q:0,0,axis==='x'?q:0)
  const ring = (m,x,y,z,r,t,axis='y',n=48) =>
    add(new T.TorusGeometry(r,t,8,n),m,x,y,z,axis==='y'?q:0,axis==='x'?q:0)
  const ball = (m,x,y,z,r) => add(new T.SphereGeometry(r,32,18),m,x,y,z)
  function tube(m,t,pts,n=24) {
    const line = new T.CatmullRomCurve3(pts.map(p=>V(...p)))
    add(new T.TubeGeometry(line,n,t,7,false),m)
  }
  function outline(points) {
    return new T.Shape(points.map(p=>new T.Vector2(...p)))
  }
  function hole(shape,x,y,r) {
    shape.holes.push(new T.Path().absarc(x,y,r,0,2*pi,true))
  }
  function slab(m,shape,depth,x,y,z,axis='y',bevel=.25) {
    const g = new T.ExtrudeGeometry(shape,{
      depth: depth-2*bevel, bevelEnabled:!!bevel, bevelSize:bevel, bevelThickness:bevel,
      bevelSegments:1, curveSegments:10
    })
    g.translate(0,0,-depth/2+bevel)
    add(g,m,x,y,z,axis==='y'?q:0,axis==='x'?-q:0)
  }
  function annulus(m,x,y,z,r,inner,h,axis='y') {
    const a=h/2, b=Math.min(h*.32, .32)
    const profile = [[r,-a+b],[r,a-b],[r-b,a],[inner+b,a],[inner,a-b],
      [inner,-a+b],[inner+b,-a],[r-b,-a],[r,-a+b]].map(v=>new T.Vector2(...v))
    add(new T.LatheGeometry(profile,56),m,x,y,z,axis==='z'?q:0,0,axis==='x'?q:0)
  }
  // Strokes for the printed chassis lettering and board silkscreen.
  const glyph = {
    X:['00 46','06 40'], R:['06 00 30 41 42 33 03','13 46'],
    P:['06 00 30 41 42 33 03'], W:['00 16 23 36 40'], I:['00 40','20 26','06 46'],
    H:['00 06','03 43','40 46'], C:['40 10 01 05 16 46'], '-':['03 43'],
    S:['40 10 01 02 13 33 44 45 36 06'], 0:['10 30 41 45 36 16 05 01 10'],
    4:['40 04 44','30 36'], A:['06 20 46','14 34'], F:['06 00 40','03 33'],
    K:['00 06','40 03 46'], U:['00 05 16 36 45 40'], N:['06 00 46 40']
  }
  function type(m,text,x,y,z,h,t,face='deck') {
    const unit = h/6, half = (text.length*6-2)/2
    for (const [i,ch] of [...text].entries()) for (const path of glyph[ch]) {
      const pts = path.split(' ')
      for (let j=1; j<pts.length; j++) {
        const [a,b] = pts[j-1].split('').map(Number), [c,d] = pts[j].split('').map(Number)
        const u = ((a+c)/2 + i*6 - half)*unit, v = ((b+d)/2-3)*unit
        const len = Math.hypot(c-a,d-b)*unit + .35*t, angle = Math.atan2(d-b,c-a)
        if (face==='front') box(m,x+u,y-v,z,len,t,.12,0,0,0,-angle)
        else if (face==='pcb') box(m,x+u,y,z+v,len,.1,t,0,0,-angle)
        else box(m,x-v,y,z+u,len,.19,t,0,0,-q-angle)
      }
    }
  }

  // U-shaped slotted perimeter. The lower holes align with the drive shafts.
  for (const s of [-1,1]) {
    const side = outline([[-76,13],[79,13],[79,35],[-76,35]])
    hole(side,-48,26,6.7)
    slab(frame,side,11,90.5*s,0,0,'x')
    for (const x of [86.6,94.4]) box(frame,s*x,36.5,1.5,3.2,3.3,155,.43)
    box(shadow,90.5*s,35.37,0,4.64,.25,152)
    for (const z of [-60,-20,20,60]) {
      cyl(inset,90.5*s,35.58,z,2.1,.25)
      cyl(black,90.5*s,35.8,z,1.5,.22)
    }
    for (let z=-65;z<70;z+=20) box(shadow,s*90.4,12.8,z,11,.76,2.4)
    // Two concentric lips carry the rail around each rear corner.
    function corner(m,r1,r2,y,height) {
      const end = s>0 ? 0 : -pi
      const arc = new T.Shape().absarc(0,0,r2,-q,end,s<0)
        .absarc(0,0,r1,end,-q,s>0)
      arc.closePath()
      slab(m,arc,height,s*76,y,-76,'y',0)
    }
    corner(frame,9,20,24,22)
    corner(shadow,11,18,35.1,.4)
    corner(frame,9,12.2,36.5,3.2)
    corner(frame,16.8,20,36.5,3.2)
    // Slotted caster shells leave the outer lower quadrant of the balls visible.
    const cx = s*80
    annulus(frame,cx,31,80,16,5.1,14.2)
    annulus(edge,cx,38.12,80,14.85,5.5,.38)
    annulus(shadow,cx,28,80,5.16,4.32,10)
    const skirt = new T.Shape().absarc(0,0,15.85,0,1.58*pi,false).absarc(0,0,13.45,1.58*pi,0,true)
    skirt.closePath()
    const cup = new T.ExtrudeGeometry(skirt,{depth:17.6,bevelEnabled:false,curveSegments:28})
    add(cup,frame,cx,24.1,80,q,s===1?-1.49:pi)
    ball(white,cx,12.7,80,12.7)

    // Cutout decks above the motors, joined to the central controller cradle.
    const deck = outline([[46,-85],[70,-85],[70,-21],[71,-18],[74,-16],[85,-16],[85,25],[46,25]])
    const slot = new T.Path().moveTo(54,-11).lineTo(54,6).quadraticCurveTo(54,9,57,9)
      .lineTo(63,9).quadraticCurveTo(66,9,66,6).lineTo(66,-11)
      .quadraticCurveTo(66,-14,63,-14).lineTo(57,-14).quadraticCurveTo(54,-14,54,-11)
    deck.holes.push(slot)
    if (s<0) for (const p of [deck,slot]) for (const c of p.curves)
      for (const key of ['v0','v1','v2']) if (c[key]) c[key].x *= -1
    slab(frame,deck,3.1,0,36.48,0)
    box(frame,34*s,25,-30,3,26,110,.5)
    for (const z of [-72,-26,10,23]) box(frame,41*s,35,z,11.5,6,3,.3)
    for (const x of [49,67]) box(frame,x*s,26,-9,3.6,18,11,.7)
    box(frame,s*60,21,-73,11,10,26,1)
    box(frame,s*60,30,-73,11,12,13,.46)
  }
  type(shadow,'WPI',-58,38.12,-53,15.3,1.52)
  type(shadow,'XRP',58,38.12,-53,16.3,2.45)
  type(shadow,'SPARKFUN',76,38.12,4,4.55,.76)
  type(shadow,'XRP',-76,38.12,4,7,1.25)
  for (const z of [-90.5,30]) {
    const w = z<0?152:170
    box(frame,0,24,z,w,22,11,.38)
    for (const i of [-1,1]) box(frame,0,36.54,z+i*3.9,w,3.25,3.2,.38)
    box(shadow,0,35.28,z,w,.6,4.6)
    for (const x of [-60,-20,20,60]) cyl(inset,x,35.7,z,1.9,.34)
  }
  for (const s of [-1,1]) box(frame,s*18,14,-47,29,4,22,.7)
  annulus(frame,0,21,-47,10,6,18)

  part = 'drive'
  for (const s of [-1,1]) {
    const x = s*77.5
    // O-ring tire, raised rim and five injection-moulded spokes.
    ring(rubber,x,30,-48,28.27,1.73,'x',80)
    annulus(frame,x,30,-48,27.8,24.5,5.1,'x')
    for (const t of [-1,1]) ring(frame,x+t*2.04,30,-48,27.18,.76,'x')
    for (let i=0; i<5; i++) {
      const a = i*pi*.4+.35
      box(frame,x,30+14*Math.cos(a),-48+14*Math.sin(a),4.4,22.3,4.1,.73,a)
    }
    cyl(frame,x,30,-48,5.62,6,'x')
    cyl(white,x+s*2.9,30,-48,2.8,1.4,'x')
    cyl(shadow,x+s*3.62,30,-48,1.3,.18,'x')
    cyl(frame,s*71.6,30,-48,4.8,7.2,'x')
    // Gear housing and offset cylindrical motor with encoder.
    box(red,60*s,24,-42,19,21.5,38,1.9)
    box(pcb,60*s,24,-42,19.35,21.7,1,.35)
    cyl(red,60*s,22,-9,9.6,30,'z')
    cyl(pcb,60*s,22,-9,9.85,2,'z')
    box(red,60*s,31,-3,13,10,23,1.8)
    box(red,s*59,21,8,24,16,7,1)
    box(black,s*48,21,8,5,9,5,.4)
    for (const z of [-55,-29]) cyl(tin,69.7*s,22,z,1.15,.37,'x',12)
  }

  part = 'battery'
  box(black,0,29,-9,64,3,56,.9)
  for (const s of [-1,1]) {
    box(shell,0,20,-9+s*27,64,18,2,.5)
    box(shell,31*s,20,-9,2,18,53,.55)
    box(frame,s*32,14,-8,3,7,54,.38)
  }
  for (const x of [-22.5,-7.5,7.5,22.5]) {
    const s = Math.sign(Math.sin(x/15*pi))
    cyl(shell,x,20,-9,7.15,48,'z')
    cyl(gold,x,20,-9+19*s,7.18,8.8,'z')
    cyl(tin,x,20,-9+24.6*s,2.9,2.4,'z')
    for(let i=0;i<3;i++) ring(screen,x,20,-9-(24+i*.8)*s,4.4,.33,'z',18)
  }
  box(frame,0,11,-8,65,2,20,.3)
  for(const s of [-1,1]) box(frame,0,9.4,-8+s*4.25,61,1.7,1.9,.4)

  part = 'controller'
  // Red RP2350 controller, dual expansion headers, Wi-Fi shield and front JSTs.
  box(pcb,0,34,-8,64,1.7,54,.52)
  box(black,0,35.55,-10,10.4,1.5,10.4,.25)
  type(screen,'XRP',0,36.35,-10,2,.4,'pcb')
  for(const x of [-1,1]) {
    for(let i=0;i<12;i++) {
      box(tin,x*5.55,35.15,-14.4+i*.8,.94,.35,.32)
      box(tin,-4.4+i*.8,35.15,-10+x*5.55,.32,.35,.94)
    }
    box(shell,x*10.25,39.1,-8,5.15,8.65,53.5,.34)
    for(let i=0;i<20;i++) for(const offset of [-1.27,1.27]) {
      const a = x*10.25+offset, b = -32.25+i*2.54
      box(inset,a,43.44,b,2.19,.15,2.18)
      box(black,a,43.58,b,1.23,.2,1.2)
    }
    for(const z of [-32,16]) {
      cyl(white,29*x,35,z,1.65,.35,'y',16)
      cyl(black,29*x,35.26,z,1.27,.28,'y',16)
    }
    box(frame,x*35,37,-35,8,4,7,.68)
    box(frame,x*30,37,21,8,3,6,.45,0,x*.72)
    box(white,x*29.35,34.93,1.5,5.3,.17,21)
    for(const z of [-5.1,6.6]) {
      box(white,x*30.05,37.13,z,3.65,4.5,8.6,.31)
      box(gold,x*30.4,39.39,z,2.05,.13,7.06)
      for(let i=0;i<6;i++) box(tin,x*27.5,35.15,z+i*1.25-3.15,1.9,.6,.41)
    }
    for (const a of [15.3,22]) {
      box(white,x*a,34.96,15,5,.2,8)
      box(black,x*a,36.48,16.3,3.7,3.2,6.2,.3)
      for (let j=0;j<4;j++) box(tin,a*x-1.53+j,35.25,12.4,.43,.62,2)
    }
    for (const z of [-17,-27]) {
      box(white,x*29,34.94,z,5.7,.18,9)
      box(black,x*30.6,36.4,z,2.4,3,7.3)
      for (const o of [-2.5,0,2.5]) box(gold,x*30.6,39.9,z+o,.72,4.9,.72)
    }
    // Regulator, motor driver and passive components.
    box(black,x*22,35.64,1.6,3.54,1.6,3.54,.19)
    for(const z of [-12,-8,6]) for (let i=0; i<4; i++) {
      const a = x*(14.5+i*2.8)
      box(tin,a,35.24,z,1.4,.7,2.3)
      box((i+z)%3===0?shell:screen,a,35.5,z,1.5,.83,1.33)
    }
    for(const z of [-17,-20.3,-24.8]) {
      box(black,x*16.7,35.68,z,4.5,1.56,2.3)
      for(let i=-1;i<2;i++) box(tin,x*16.7+i*1.35,35.18,z,.55,.44,3.67)
    }
  }
  for(const z of [-31,-25,-19]) {
    box(tin,-24,35.63,z,4.1,1.58,4.1,.36)
    cyl(black,-24,36.91,z,1.28,1.1,'y',16)
  }
  box(tin,-17,36,-32,6,2.3,3)
  box(white,-18.4,37,-33,2,2,3)
  box(green,0,35.48,10.7,14.46,1.43,16.5)
  box(tin,0,37.07,9.58,12.1,2.2,9.5,.49)
  box(tin,0,36.28,-31.74,9.6,3.4,7.6,.86)
  box(black,0,36.3,-35.57,8.1,2.35,.42,.19)
  box(screen,0,36.35,-35.86,6.42,.71,.29)
  box(black,-4,35.72,-19,5.8,1.73,5.8,.2)
  // The six-axis IMU on the controller. Approximate U6 footprint.
  box(black,-15.24,35.52,-12.13,3,.95,2.5,.17)
  box(screen,17,36.65,-4.8,6.8,3.76,6.8,.35)
  type(white,'XRP',-19,34.99,-4.15,3.25,.62,'pcb')
  type(white,'SPARKFUN',18.5,34.99,9.7,1.52,.31,'pcb')

  part = 'battery'
  box(shell,19,40,-27.6,9.2,10.2,13.62,.72)
  cyl(black,19,40,-34.6,4.5,4,'z')
  cyl(black,19,40,-43.65,4.2,15,'z')
  for(let j=0;j<5;j++) cyl(black,19,40,-52-j*1.43,3.65-.21*j,.98,'z',16)
  for (const s of [-1,1]) tube(s===1?red:black,.84,[
    [19+s,40,-57],[20+s*2,39,-65],[26+s*2,32,-64],[29+s*2,20,-49],[28+s*2,21,-35]
  ],16)
  part = 'drive'
  for (const s of [-1,1]) {
    const colors = [black,red,white,green,yellow,blue]
    // The physical left motor (+X) uses Motor 3 on this rig.
    const socket=s===1?-5.1:6.6
    box(white,30*s,40.5,socket,3,3.3,7.4,.42)
    colors.forEach((m,i)=>{
      const a = (i-2.5)*1.12
      tube(m,.53,[[s*30,41,socket+a],[s*32,47,socket-4+a],[s*39,51,-9+a],
        [s*43,43,-18+a],[s*41,29,-12+a],[s*41,21,5+a*.54],[s*48,21+a,8]],22)
    })
  }

  // Front rail clips carry the reflectance board below the ultrasonic pair.
  part = 'line'
  box(black,0,8.72,45,36,1.5,17.5,.35)
  for(const s of [-1,1]) {
    box(frame,s*16.5,12,44,7,4,20,.63)
    box(frame,s*19,10,45,2.2,6,17.6,.44)
    box(frame,s*16,16,38,6,16,5,.63)
    box(shell,s*13,6.77,42,5,2.6,4.3,.35)
    for(const o of [-1,1]) {
      box(tin,s*13+o*1.22,5.6,42,1.8,.73,3)
      box(inset,s*13+o*1.22,5.1,42,1.16,.45,1.53)
      box(tin,s*5+o*2,7.67,42,1.5,.6,4)
      box(shell,s*5+o*2,7.3,42,1.5,.55,2.38)
    }
  }
  box(black,0,12.3,50,10.5,6.3,3)
  part = 'range'
  box(pcb,0,24,52,45,1.62,20,.32,q)
  type(white,'HC-SR04',0,32.13,52.86,1.94,.27,'front')
  for (let i=0; i<4; i++) {
    cyl(tin,-3.8+i*2.54,16,53.18,.85,.76,'z',12)
    box(tin,-3.8+i*2.54,16,48,.67,.65,7)
  }
  box(black,0,18,47,10.43,7,3)
  for (const s of [-1,1]) {
    const x = s*13.45
    box(frame,x,36.6,43,11.2,2.4,22,.48)
    box(frame,x,39.15,31,11.2,2.4,10,.52)
    box(frame,x,37.9,36,11.2,2.36,4.83,.26,.68)
    box(frame,x,38,27,11.2,3.2,2.5,.35)
    box(frame,s*23,24.15,43,2.3,19.63,20,.59)
    box(frame,s*18,24,40,10,20,3,.43)
    box(frame,s*17,13.5,47,13,2.3,13,.4)
    for (const y of [15.7,32.34]) cyl(black,s*20.9,y,53.04,.9,.76,'z',14)
    // Metal transducer cans, diaphragms and woven front grilles.
    annulus(tin,x,24,58.49,8.3,6.92,11.1,'z')
    ring(tin,x,24,63.97,7.65,.49,'z')
    cyl(black,x,24,61.7,7,2.2,'z')
    cyl(inset,x,24,62.83,5.22,.32,'z')
    cyl(screen,x,24,63.1,3.2,.45,'z')
    for(let j=-7; j<=7; j++) {
      const a = j*.9, l = 2*Math.sqrt(49-a*a)
      box(shell,x+a,24,63.62,.28,l,.19)
      box(black,x,24+a,63.73,l,.19,.19)
    }
    part = s===1?'line':'range'
    const wires = [yellow,black,blue,red]
    wires.forEach((m,i)=>{
      const a=i-1.5
      tube(m,.53,[[s*(22+a*1.03),37,17],[s*(23+a),43,22],[s*(31+a),43,23],
        [s*(39+a),38,19],[s*(41+a),23,17],[s*(41+a),10,24],[s*(38+a),10,37],
        [s*34,22,48+a],[s*32,30,48+a],[s*25,41+a,46+a],
        [s*12,45+a,46+a],[s*(5+a),36,46+a],[s*(2+a),s===1?14:20,48+a]],38)
    })
    tube(shell,1.77,[[s*35,19.8,47],[s*34,22,48],[s*32,30,48],[s*30,33,47]],9)
    part = 'range'
  }

  part = 'servo'
  // Microservo on the rear bracket with a side-mounted horn and hooked lifter.
  const bracket = outline([[-114,51],[-106,51],[-96,38],[-94,39],[-94,18],[-98,20]])
  slab(frame,bracket,7,-26,0,0,'x')
  box(frame,-26,39,-91,8,2.7,10,.38)
  box(shell,-24,60,-103,23,14,21,1.4)
  box(black,-24,66,-103,23.62,2.7,22,.52)
  for(const s of [-1,1]) {
    box(frame,-26,59.3,-103+s*11,6,18,2.4,.48)
    box(frame,-26,68,-103+s*10,6,2.4,4,.4)
    cyl(tin,-12.26,62,-103+s*8,.75,.9,'x',12)
  }
  cyl(black,-37.4,61,-100,5.55,6.1,'x')
  cyl(white,-40.76,61,-100,3.89,2.3,'x')
  const arm = outline([[-104,62],[-94,51],[-91,51],[-36,106],[-42,112],
    [-43.45,110.55],[-39.9,107],[-59.5,87.4],[-63.1,91],[-94,60.1],[-98,64],[-102,64]])
  slab(frame,arm,9,-44,0,0,'x',.43)
  cyl(tin,-48.7,61,-100,2.62,1.2,'x')
  box(black,-49.4,61,-100,.2,3.3,.5)
  box(black,-49.4,61,-100,.2,.5,3.3)
  box(black,30.6,40,-17,3,7.2,7.5,.3)
  const servoLeads = [black,red,white]
  servoLeads.forEach((m,i)=>{
    const a=(i-1)*1.35
    tube(m,.71,[[-13,58+a,-95],[-5,55+a,-91],[12,49+a,-85],
      [35+a,39,-78],[41+a,25,-69],[41+a,21,-48],[41+a,34,-33],
      [36+a,45,-26],[31,47,-17+a],[30.5,43,-17+a*2]],33)
  })

  for (const [key,batch] of Object.entries(groups)) {
    for (const [material,list] of batch) {
      const mesh = new T.Mesh(mergeGeometries(list),material)
      mesh.name = key
      mesh.userData.part = key
      mesh.castShadow = mesh.receiveShadow = true
      root.add(mesh)
    }
  }
  return {root,anchors}
}
