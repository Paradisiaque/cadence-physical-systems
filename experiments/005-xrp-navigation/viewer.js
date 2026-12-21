import * as T from './vendor/three.module.min.js'
import {buildXRP} from './xrp-model.js'
import {createRoom} from './room.js'

const $ = id => document.getElementById(id)
const stage = $('stage'), map = $('map'), rad = Math.PI / 180
const clamp = (x, a, b) => Math.max(a, Math.min(x, b))
const mix = (x, y, t) => x + (y - x) * t
const ratio = () => Math.min(devicePixelRatio || 1, 2)
const viewport = document.createElement('canvas')
stage.prepend(viewport)
viewport.setAttribute('aria-label', 'Simulated XRP, route and current sonar return')

function context(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight, d = ratio()
  if (canvas.width !== Math.round(w*d) || canvas.height !== Math.round(h*d)) {
    canvas.width = Math.round(w*d)
    canvas.height = Math.round(h*d)
  }
  const ctx = canvas.getContext('2d')
  ctx.setTransform(d, 0, 0, d, 0, 0)
  ctx.clearRect(0, 0, w, h)
  return [ctx, w, h]
}

function dot(ctx, x, y, radius, color) {
  ctx.beginPath()
  ctx.arc(x, y, radius, 0, 2*Math.PI)
  ctx.fillStyle = color
  ctx.fill()
}

function line(ctx, points, color, width, fill) {
  ctx.beginPath()
  for (const [x,y] of points) ctx.lineTo(x, y)
  if (fill) {
    ctx.closePath()
    ctx.fillStyle = fill
    ctx.fill()
  }
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.lineCap = ctx.lineJoin = 'round'
  ctx.stroke()
}

function drawMap(trace, index, p) {
  // Project each available range on the estimated heading. No true hits or
  // wall geometry enter the map, even after jumping backward in the replay.
  const [ctx, w, h] = context(map)
  const scale = Math.min(w/394, h/354)
  ctx.translate(w/2, h/2)
  ctx.scale(scale, -scale)
  ctx.translate(-170, -150)
  for (let x = -130; x <= 470; x += 25)
    line(ctx, [[x,-100],[x,400]], '#193139', .9/scale)
  for (let y = -100; y <= 400; y += 25)
    line(ctx, [[-130,y],[470,y]], '#193139', .9/scale)
  const trail = []
  for (let i=0; i<=index; i++) {
    const {est_x:x, est_y:y, est_heading, cm} = trace[i]
    const a = rad*est_heading
    dot(ctx, x + Math.sin(a)*cm, y + Math.cos(a)*cm,
        (i===index ? 3.5 : 1.85)/scale, i===index ? '#fff' : '#7de5cace')
    trail.push([x,y])
  }
  trail.push([p.est_x,p.est_y])
  line(ctx, trail, '#ffb075', 2/scale)
  dot(ctx, ...trail[0], 3/scale, '#ffb075')
  ctx.translate(p.est_x, p.est_y)
  ctx.rotate(-p.est_heading*rad)
  ctx.scale(1/scale, 1/scale)
  line(ctx, [[0,9],[-6,-6],[0,-3],[6,-6]], '#103947', 1.5, '#fff')
}

function fallback(room, trace) {
  $('legend').textContent = '2D view · Drag to rotate · Scroll to zoom'
  return (i, p, view) => {
    const [c,w,h] = context(viewport)
    const angle = view.angle
    const co = Math.abs(Math.cos(angle)), si = Math.abs(Math.sin(angle))
    const k = Math.min(w/(co*360+si*320), (h-86)/(co*320+si*360))*view.zoom
    c.translate(w/2,h/2+8)
    c.rotate(angle)
    c.scale(k,-k)
    c.translate(-view.x,-view.y)
    line(c, room.outline, '#f5ead8', 4, '#d5b995')
    for (const {kind,box:[a,b,d,e]} of room.obstacles) {
      const color = {table:'#518577',bin:'#c65a40',cabinet:'#8f592c',sofa:'#cf8933'}[kind]
      line(c, [[a,b],[d,b],[d,e],[a,e]], '#55412d', 1.5, color)
    }
    line(c, [...trace.slice(0,i+1).map(f => [f.x,f.y]),[p.x,p.y]], '#007665', 1.7)
    line(c, [[p.x,p.y],trace[i].hit], '#0262a7', 1.3)
    dot(c, ...trace[i].hit, 2.6, '#00fbdd')
    c.translate(p.x,p.y)
    c.rotate(-p.heading*rad)
    dot(c,0,0,12,'#16242e')
    line(c, [[0,10],[-7,-7],[0,-4],[7,-7]], '#ff835d', 2, '#fff')
  }
}

function make3D(room, trace, gl) {
  const renderer = new T.WebGLRenderer({canvas:viewport, context:gl, alpha:true, antialias:true})
  renderer.setPixelRatio(ratio())
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = T.PCFSoftShadowMap
  const scene = new T.Scene()
  const camera = new T.OrthographicCamera(-1,1,1,-1,1,1800)
  const light = new T.DirectionalLight(0xffefd6, 2.25)
  light.position.set(10,490,45)
  light.target.position.set(170,0,-150)
  light.castShadow = true
  light.shadow.mapSize.set(2048,2048)
  Object.assign(light.shadow.camera,{left:-275,right:275,bottom:-275,top:275,near:5,far:960})
  light.shadow.camera.updateProjectionMatrix()
  light.shadow.normalBias = .14
  light.shadow.bias = -.00015
  scene.add(createRoom(T,room), light, light.target, new T.HemisphereLight(0xe8f4ff,0xf9dcbe,1.85))
  const robot = new T.Group(), {root,anchors} = buildXRP(T)
  root.scale.setScalar(.1)
  root.position.z = 4.8
  robot.add(root)
  scene.add(robot)
  const flat = (color,props={}) => new T.MeshBasicMaterial({color,...props})
  const ring = new T.Mesh(new T.RingGeometry(12.1,13.2,56),flat(0x006c66))
  ring.rotation.x = -Math.PI/2
  ring.position.y = .21
  robot.add(ring)
  const route = new T.BufferGeometry().setFromPoints(trace.map(f=>new T.Vector3(f.x,.19,-f.y)))
  const trail = new T.Line(route,new T.LineBasicMaterial({color:0x00675b}))
  const dots = new T.InstancedMesh(new T.CircleGeometry(1.15,12),flat(0x00675b),trace.length)
  const counts = []
  let n=0, last=null
  for (const f of trace) {
    if (!last || Math.hypot(f.x-last.x, f.y-last.y)>9) {
      dots.setMatrixAt(n++,new T.Matrix4().makeRotationX(-Math.PI/2).setPosition(f.x,.23,-f.y))
      last = f
    }
    counts.push(n)
  }
  dots.frustumCulled = false
  const beam = new T.Mesh(new T.CylinderGeometry(.45,.45,1,8),flat(0x0466ad))
  const glow = new T.Mesh(new T.SphereGeometry(2.5,14,10),flat(0x09ffe2))
  const pulse = new T.Mesh(new T.RingGeometry(3.1,4.2,28),flat(0x006b74,{side:T.DoubleSide}))
  pulse.rotation.x = -Math.PI/2
  const vertical = new T.Vector3(0,1,0)
  scene.add(trail,dots,beam,glow,pulse)
  let width=0, height=0
  return (i,p,view) => {
    const w = stage.clientWidth, h = stage.clientHeight
    if (!w || !h) return
    if (w!==width || h!==height) {
      renderer.setSize(w,h,false)
      width=w
      height=h
    }
    robot.position.set(p.x,0,-p.y)
    robot.rotation.y = Math.PI - rad*p.heading
    const source = root.localToWorld(anchors.range.clone())
    const [hx,hy] = trace[i].hit
    glow.position.set(hx,source.y,-hy)
    pulse.position.set(hx,.24,-hy)
    const delta = glow.position.clone().sub(source)
    beam.position.copy(source).lerp(glow.position,.5)
    beam.scale.y = delta.length()
    beam.quaternion.setFromUnitVectors(vertical,delta.normalize())
    route.setDrawRange(0,i+1)
    dots.count = counts[i]
    const {angle:a, tilt:b} = view
    const target = new T.Vector3(view.x,13,-view.y)
    camera.position.set(Math.sin(a)*Math.cos(b),Math.sin(b),Math.cos(a)*Math.cos(b))
      .multiplyScalar(720).add(target)
    camera.lookAt(target)
    // Fit the cutaway even on tall screens. Leave space above for the toolbar.
    const c = Math.abs(Math.cos(a)), s = Math.abs(Math.sin(a))
    const span = Math.max((360*c+320*s)*h/w,
      ((320*c+360*s)*Math.sin(b)+57*Math.cos(b))*h/Math.max(100,h-88)) / view.zoom
    camera.top = span*(.5+9/h)
    camera.bottom = camera.top-span
    camera.right = span*w/h/2
    camera.left = -camera.right
    camera.updateProjectionMatrix()
    renderer.render(scene,camera)
  }
}

async function start() {
  const response = await fetch('./trajectory.json')
  if (!response.ok) throw Error('Missing trajectory')
  const {room,trace} = await response.json()
  const gl = viewport.getContext('webgl2',{alpha:true,antialias:true})
  const draw = gl ? make3D(room,trace,gl) : fallback(room,trace)
  const last = trace.length-1
  const distance = [0]
  for (let i=1;i<=last;i++) distance.push(distance[i-1]+Math.hypot(
    trace[i].x-trace[i-1].x,trace[i].y-trace[i-1].y))
  const initial = {x:170,y:150,angle:-.41,tilt:.96,zoom:1}
  let mode='room', playing=true, cursor=0, previous=performance.now(), dragging=null
  const view = {...initial}, target = {...initial}
  $('bar').max = last
  function play(value) {
    playing=value
    $('play').textContent = playing ? 'Pause' : cursor>=last ? 'Replay' : 'Play'
  }
  function camera(id) {
    mode=id
    Object.assign(target, initial)
    if (id==='top') Object.assign(target,{angle:0,tilt:Math.PI/2-.0001})
    if (id==='follow') Object.assign(target,{zoom:3.6,angle:-.28,tilt:1.02})
    for (const key of ['room','follow','top']) {
      $(key).classList.toggle('on',key===id)
      $(key).setAttribute('aria-pressed',key===id)
    }
  }
  for (const id of ['room','follow','top']) $(id).onclick=()=>camera(id)
  camera(mode)
  $('play').onclick=()=>{ if (cursor>=last) cursor=0; play(!playing) }
  $('restart').onclick=()=>{cursor=0;play(true)}
  $('bar').oninput=()=>{cursor=Number($('bar').value);play(false)}
  viewport.onpointerdown=e=>{
    viewport.setPointerCapture(e.pointerId)
    dragging=[e.clientX,e.clientY]
    viewport.style.cursor='grabbing'
  }
  viewport.onpointermove=e=>{
    if (!dragging) return
    target.angle -= (e.clientX-dragging[0])*.009
    target.tilt = clamp(target.tilt+(e.clientY-dragging[1])*.007,.32,Math.PI/2-.0001)
    dragging=[e.clientX,e.clientY]
  }
  viewport.onlostpointercapture=()=>{ dragging=null;viewport.style.cursor='grab' }
  viewport.addEventListener('wheel',e=>{
    e.preventDefault()
    target.zoom = clamp(target.zoom*Math.exp(-e.deltaY*.0015),.65,7)
  },{passive:false})
  let shown=-1
  function tick(now) {
    const dt=clamp(now-previous,0,150)
    previous=now
    if (playing) {
      cursor=Math.min(last,cursor+dt*Number($('speed').value)/200)
      if (cursor===last) play(false)
    }
    const i=Math.floor(cursor), t=cursor-i, a=trace[i], b=trace[Math.min(last,i+1)]
    const p={}
    for (const k of ['x','y','heading','est_x','est_y','est_heading']) p[k]=mix(a[k],b[k],t)
    if (mode==='follow') Object.assign(target,{x:p.x,y:p.y})
    for (const k of Object.keys(view)) view[k]=mix(view[k],target[k],1-Math.exp(-dt/105))
    if (i!==shown) {
      $('seq').textContent = (i+1)+' / '+trace.length
      $('returns').textContent = (i+1)+(i ? ' returns' : ' return')
      $('move').textContent = a.action
      $('cm').textContent = a.cm.toFixed(1)+' cm'
      $('cue').textContent = (a.error_deg>0?'+':'')+a.error_deg.toFixed(1)+'°'
      $('slots').textContent = a.slots.join(' / ')
      $('steps').textContent = a.steps
      shown=i
    }
    $('distance').textContent = (mix(distance[i],distance[Math.min(last,i+1)],t)/100).toFixed(2)+' m'
    $('bar').value=cursor
    draw(i,p,view)
    drawMap(trace,i,p)
    requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
}

start().catch(error=>{
  $('move').textContent='Replay unavailable'
  $('legend').textContent='Serve this folder over local HTTP to load the simulation.'
  console.error(error)
})
