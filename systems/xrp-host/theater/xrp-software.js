import * as T from './vendor/three.module.min.js'

// Keep orbiting and part selection available on devices without WebGL.
// The robot is rigid, so transform each mesh into world space just once.
export function createSoftwareRenderer(canvas, root) {
  const output = canvas.getContext('2d')
  const buffer = canvas.ownerDocument.createElement('canvas')
  const ctx = buffer.getContext('2d')
  const meshes = []
  root.updateMatrixWorld(true)
  root.traverseVisible(mesh => {
    if (!mesh.isMesh) return
    const g = mesh.geometry
    const p = g.attributes.position.clone().applyMatrix4(mesh.matrixWorld).array
    const n = g.attributes.normal.clone().applyNormalMatrix(new T.Matrix3().getNormalMatrix(mesh.matrixWorld)).array
    meshes.push({p, n, index:g.index?.array, material:mesh.material, projected:new Float32Array(p.length)})
  })

  let depth, normals, ids, image
  return function draw(camera, moving = false) {
    if (!canvas.width || !canvas.height) return
    // Supersample when settled and use a lighter pass during a gesture.
    const ratio = Math.min(moving ? 1 : 2,
      Math.sqrt((moving ? 220000 : 2800000) / (canvas.width * canvas.height)))
    const w = Math.max(1, Math.round(canvas.width * ratio))
    const h = Math.max(1, Math.round(canvas.height * ratio))
    if (!image || buffer.width !== w || buffer.height !== h) {
      buffer.width = w
      buffer.height = h
      image = ctx.createImageData(w, h)
      depth = new Float32Array(w*h)
      normals = new Int8Array(3*w*h)
      ids = new Uint16Array(w*h)
    }
    depth.fill(-Infinity)
    image.data.fill(0)
    camera.updateMatrixWorld()
    const view = camera.matrixWorldInverse
    const px = w * camera.projectionMatrix.elements[0] / 2
    // Z in pixel units, increasing toward the viewer like the sample offsets below.
    const matrix = new T.Matrix4().makeTranslation(w/2-.5, h/2-.5, 0)
      .multiply(new T.Matrix4().makeScale(w/2, -h/2, -px*(camera.far-camera.near)/2))
      .multiply(camera.projectionMatrix).multiply(view).elements
    for (let id=0; id<meshes.length; id++) {
      raster(meshes[id], matrix, w, h, depth, normals, ids, id)
    }

    const v = view.elements
    const taps = []
    for (let k=0; k<16; k++) {
      const r = 1 + px * (1 + 14 * (k/16)**2)
      const x = Math.round(r*Math.cos(2.4*k)), y = Math.round(r*Math.sin(2.4*k))
      taps.push({x, y, offset:x-y*w})
    }
    for (let i=0; i<depth.length; i++) {
      if (depth[i] === -Infinity) continue
      const x=normals[3*i], y=normals[3*i+1], z=normals[3*i+2]
      const length = Math.sqrt(x*x+y*y+z*z) || 1
      const nx=(v[0]*x+v[4]*y+v[8]*z)/length
      const ny=(v[1]*x+v[5]*y+v[9]*z)/length
      const nz=Math.abs(v[2]*x+v[6]*y+v[10]*z)/length
      const ao = moving ? 1 : occlusion(taps, depth, i, px, nx, ny, nz)
      shade(image.data, i*4, meshes[ids[i]].material, nx, ny, nz, ao)
    }
    ctx.putImageData(image, 0, 0)
    output.clearRect(0, 0, canvas.width, canvas.height)
    output.drawImage(buffer, 0, 0, canvas.width, canvas.height)
  }
}

// Interpolate normals in the same space as the source model. Only the
// nearest fragment per pixel needs lighting, even through many layers.
function raster({p, n, index, projected:s, material}, m, w, h, depth, normals, ids, id) {
  for (let i=0; i<p.length; i+=3) {
    const x=p[i], y=p[i+1], z=p[i+2]
    s[i]   = m[0]*x+m[4]*y+m[8]*z+m[12]
    s[i+1] = m[1]*x+m[5]*y+m[9]*z+m[13]
    s[i+2] = m[2]*x+m[6]*y+m[10]*z+m[14]
  }
  const length = index ? index.length : p.length/3
  for (let k=0; k<length; k+=3) {
    const a=3*(index ? index[k] : k)
    const b=index ? 3*index[k+1] : a+3
    const c=index ? 3*index[k+2] : a+6
    const x=s[a], y=s[a+1], bx=s[b]-x, by=s[b+1]-y, cx=s[c]-x, cy=s[c+1]-y
    const det = bx*cy-by*cx
    if (Math.abs(det)<1e-6 || (det>0 && material.side===T.FrontSide)) continue
    const left = Math.max(0, Math.ceil(Math.min(x,s[b],s[c])))
    const right = Math.min(w-1, Math.floor(Math.max(x,s[b],s[c])))
    const top = Math.max(0, Math.ceil(Math.min(y,s[b+1],s[c+1])))
    const bottom = Math.min(h-1, Math.floor(Math.max(y,s[b+1],s[c+1])))
    if (left>right || top>bottom) continue
    const du=cy/det, dv=-by/det, sign=det<0 ? 126 : -126
    for (let row=top; row<=bottom; row++) {
      let u=(left-x)*du-(row-y)*cx/det
      let v=(left-x)*dv+(row-y)*bx/det
      for (let col=left; col<=right; col++,u+=du,v+=dv) {
        const t=1-u-v
        if (u<-.000001 || v<-.000001 || t<-.000001) continue
        const i=row*w+col
        const z=t*s[a+2]+u*s[b+2]+v*s[c+2]
        if (z<=depth[i]) continue
        depth[i]=z
        ids[i]=id
        for (let j=0; j<3; j++) {
          normals[3*i+j]=sign*(t*n[a+j]+u*n[b+j]+v*n[c+j])
        }
      }
    }
  }
}

function occlusion(taps, depth, i, px, nx, ny, nz) {
  let blocked=0
  for (let j=0; j<taps.length; j++) {
    const tap=taps[j], dz=depth[i+tap.offset]-depth[i]
    if (!(Math.abs(dz)<22*px)) continue
    const d=Math.sqrt(tap.x*tap.x+tap.y*tap.y+dz*dz)
    const cosine=(nx*tap.x+ny*tap.y+nz*dz)/d
    blocked+=Math.max(0,cosine-.04)*(1-d/(32*px))
  }
  return Math.exp(-4.1*blocked/taps.length)
}

// Linear light to sRGB with a soft shoulder for bright reflections.
const rgb = Uint8ClampedArray.from({length:4096}, (_, i) => {
  const l=i/1024
  const x=l<.6 ? l : 1-.4*Math.exp((.6-l)/.4)
  return 255*(x<.00313 ? 12.92*x : 1.055*x**(1/2.4)-.055)
})
const softbox = t => 1/(1+t*t*3)
function shade(pixels, i, m, x, y, z, ao) {
  const metal=m.metalness, rough=m.roughness*m.roughness
  const key=Math.max(0,-.52*x+.68*y+.53*z)
  const fill=Math.max(0,.92*x+.22*y+.29*z)
  const diffuse=(.26+.13*y+1.1*key+.46*fill)*(1-metal)
  const rx=2*x*z, ry=2*y*z, rz=2*z*z-1
  const reflection=(.17+.14*ry+
    2.2*softbox((ry-.78)/(.22+.36*rough))+
    3*softbox((rx+.65)/(.2+.25*rough))*Math.max(0,rz)+
    3.7*softbox((rx-.85)/(.08+.28*rough))*Math.max(0,ry+.6)+
    1.5*softbox((rz+.82)/(.14+.24*rough)))*(1-.67*rough)
  const rim=(1-z)**5*(1-.65*rough)
  const base=1024*ao*(diffuse+reflection*metal*(1-rim))
  const spec=1024*ao*reflection*(rim+.04*(1-metal)*(1-rim))
  const glow=m.emissiveIntensity*1024
  pixels[i]=rgb[Math.min(4095,Math.round(base*m.color.r+spec+glow*m.emissive.r))]
  pixels[i+1]=rgb[Math.min(4095,Math.round(base*m.color.g+spec+glow*m.emissive.g))]
  pixels[i+2]=rgb[Math.min(4095,Math.round(base*m.color.b+spec+glow*m.emissive.b))]
  pixels[i+3]=255
}
