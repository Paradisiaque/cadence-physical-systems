// Read-only adapter for the XRP theater. The camera is local to this page.
import {createRobot} from './xrp-scene.mjs'

const layout = [['sensory',0,46],['module_0',46,32],['association',78,24],
  ['prefrontal',102,24],['motor',126,9],['observer_0',135,8],['history',143,46],
  ['recall',189,46],['next',235,46]]
const clamp = (n,lo,hi) => Math.min(hi,Math.max(lo,n))

// Keep the six physical output addresses. Place the three additional
// forecast outputs just above the two ultrasonic transducers.
function addForecast(nodes) {
  const point = nodes[20].p
  nodes.splice(132,0,...[-1,0,1].map(side => ({
    part:'sonar', k:3, p:point.clone().set(side*10,41,69), screen:point.clone()
  })))
  nodes.forEach((node,i) => { node.i=i })
}

// The original viewer has a fixed 278-cell layout. Project the extended
// graph using its curve convention, preserving every directed edge index.
function connect(scene,graph) {
  if (graph?.edges?.length!==8368 || JSON.stringify(graph.groups)!==JSON.stringify(layout))
    throw Error('Unexpected forecast network layout.')
  const edges = scene.edges ?? []
  graph.edges.forEach(([i,j,w],id) => {
    const a=scene.nodes[i], b=scene.nodes[j]
    if (!a || !b || !Number.isFinite(w)) throw Error('Invalid forecast connection.')
    const old=edges[id]
    if (old && old.a===a && old.b===b) { old.w=w; return }
    const offset=((id*137.5)%101)/101, d=a.p.distanceTo(b.p)
    const p=a.p.clone().lerp(b.p,.5)
    p.y+=d*(.1+offset*.4); p.z+=d*(offset-.5)*.38; p.x+=d*Math.sin(id*3.17)*.15
    const k=a.k===0 ? 0 : b.k===3 ? 3 : a.k
    edges[id]={a,b,w,k,p,id,offset,screen:p.clone(),score:0}
  })
  scene.edges=edges
}

export function createSensorScene(container) {
  const canvas=document.createElement('canvas')
  canvas.tabIndex=0
  canvas.setAttribute('aria-label','XRP neural activity. Drag or use arrows to rotate, scroll to zoom, double-click or press Home to reset.')
  Object.assign(canvas.style,{display:'block',width:'100%',height:'100%',touchAction:'none',cursor:'grab'})
  container.append(canvas)
  const scene=createRobot(canvas), c=scene.c
  addForecast(scene.nodes)
  const events=new AbortController(), reduced=matchMedia('(prefers-reduced-motion: reduce)')
  const on=(name,fn) => canvas.addEventListener(name,fn,{signal:events.signal,passive:false})
  let yaw=-.29, pitch=-.205, zoom=1, drag=null, orbit=false, layer='activity'
  let frame=null, changes=null, key=null, serial=0, arrived=0, changedAt=0
  let raf=0, lastDraw=0, dirty=true, refine=0
  function wake() {
    dirty=true
    if (!raf) raf=requestAnimationFrame(draw)
  }
  function resize() {
    const dpr=Math.min(devicePixelRatio||1,2)
    canvas.width=Math.max(1,Math.round(container.clientWidth*dpr))
    canvas.height=Math.max(1,Math.round(container.clientHeight*dpr))
    wake()
  }
  function draw(now) {
    raf=0
    if (!dirty && !orbit) return
    raf=requestAnimationFrame(draw)
    const elapsed=now-lastDraw
    if (elapsed<(scene.engine.software && orbit ? 80 : 30)) return
    if (orbit) yaw+=Math.min(90,elapsed)*.00019
    dirty=false; lastDraw=now
    const {width:w,height:h}=canvas, scale=Math.max(w/1600,h/900)
    const fit=Math.min(.95*w/(1320*scale),.80*h/(770*scale))
    c.setTransform(scale,0,0,scale,w/2-800*scale,h/2-450*scale)
    c.drawImage(scene.bg,0,0,1600,900)
    scene.orient(yaw,pitch,fit*zoom,true)
    const learning=layer==='changes'
    scene.anatomy(!frame || layer==='chassis' ? 2 : 0,learning)
    if (!frame || layer==='chassis') return
    // Display only recorded states. Slow down a solve for visibility while
    // allowing fresh frames to supersede it immediately.
    const progress=reduced.matches ? 1 : clamp((now-arrived)/105,0,1)
    dirty=progress<1
    const index=frame.sweeps.findLastIndex(step=>step<=frame.steps*progress)
    const state=frame.states[Math.max(0,index)]
    if (learning) {
      scene.updateChanges(changes)
      const pulse=reduced.matches ? 1 : clamp((now-changedAt)/400,0,1)
      scene.changeNetwork(state,pulse)
      dirty ||= pulse<1
    } else {
      scene.updateFrame(frame)
      scene.network(state,reduced.matches ? 0 : now/1000)
    }
  }
  function clear() {
    frame=changes=key=null
    scene.lastFrame=null
    wake()
  }
  function update(graph,f) {
    if (!f) return clear()
    const delta=f.delta?.length===0 ? null : f.delta
    if ((f.version!=null && f.version!==graph?.version) || !f.states?.length ||
        f.states.length!==f.sweeps?.length || f.sweeps.at(-1)!==f.steps ||
        f.states.some(s=>s.length!==281 || !s.every(Number.isFinite)) ||
        (delta!=null && (delta.length!==8368 || !delta.every(Number.isFinite)))) {
      clear()
      throw Error('Inconsistent forecast trace.')
    }
    const id=f.frame ?? f.stream_index
    const next=id==null ? null : [graph.version,id,f.time ?? ''].join('|')
    if (next!==null && next===key) return
    try { connect(scene,graph) } catch (e) { clear(); throw e }
    key=next; arrived=performance.now()
    frame={...f, frame:++serial}
    // In the changes layer the most recent measured update remains visible
    // between lessons. Before the first lesson there are no highlighted edges.
    if (!changes || graph.version!==changes.version || (delta && !changes.measured)) {
      changes={id:serial,version:graph.version,measured:!!delta,delta:delta ?? new Float32Array(8368)}
      changedAt=delta ? arrived : -Infinity
    }
    wake()
  }
  function setOrbit(enabled) {
    if (orbit===!!enabled) return
    orbit=!!enabled
    container.dispatchEvent(new CustomEvent('sensororbit',{detail:{enabled:orbit}}))
    moved()
  }
  function moved() {
    pitch=clamp(pitch,-1.3,.75); zoom=clamp(zoom,.63,1.75)
    // Restore the software renderer's supersampled pass after a gesture.
    if (scene.engine.software && !orbit) {
      clearTimeout(refine)
      refine=setTimeout(()=>{ scene.lastView=null; wake() },180)
    }
    wake()
  }
  function reset() {
    setOrbit(false)
    yaw=-.29; pitch=-.205; zoom=1
    moved()
  }
  on('pointerdown',e=>{
    if (!e.isPrimary || e.button!==0) return
    setOrbit(false)
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,yaw,pitch}
    canvas.setPointerCapture(e.pointerId)
    canvas.style.cursor='grabbing'
  })
  on('pointermove',e=>{
    if (drag?.id!==e.pointerId) return
    yaw=drag.yaw+(e.clientX-drag.x)*.008
    pitch=drag.pitch+(e.clientY-drag.y)*.006
    moved()
  })
  on('lostpointercapture',()=>{ drag=null; canvas.style.cursor='grab' })
  on('wheel',e=>{
    if (e.ctrlKey || e.metaKey) return
    e.preventDefault()
    zoom*=Math.exp(-e.deltaY*(e.deltaMode===1?.025:.0012))
    moved()
  })
  on('dblclick',reset)
  on('keydown',e=>{
    const keys={ArrowLeft:()=>yaw-=.12,ArrowRight:()=>yaw+=.12,ArrowUp:()=>pitch+=.1,
      ArrowDown:()=>pitch-=.1,'+':()=>zoom*=1.12,'-':()=>zoom/=1.12,Home:reset}
    if (!Object.hasOwn(keys,e.key)) return
    e.preventDefault(); setOrbit(false); keys[e.key](); moved()
  })
  const observer=new ResizeObserver(resize)
  observer.observe(container)
  resize()
  return {update,reset,clear,setOrbit,
    setLayer(mode) {
      if (!['activity','changes','chassis'].includes(mode)) throw Error('Unknown XRP layer.')
      layer=mode
      wake()
    },
    destroy() {
      observer.disconnect(); events.abort()
      clearTimeout(refine); cancelAnimationFrame(raf)
      canvas.remove()
    }
  }
}
