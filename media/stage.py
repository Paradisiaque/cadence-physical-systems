"""Native perspective renderer. Centimetres, Y up, X right, Z toward the viewer."""
from math import sin, cos, pi, tan, radians
from pathlib import Path
from subprocess import check_output
import struct

import moderngl as gl
import numpy as np
from PIL import Image


WIDTH, HEIGHT = 1280, 720
VERTEX = """
#version 330
uniform mat4 camera, model;
in vec3 pos, normal, color;
out vec3 point, norm, pigment;
void main(){
  point=(model*vec4(pos,1.)).xyz;
  norm=mat3(model)*normal;
  pigment=color;
  gl_Position=camera*vec4(point,1.);
}
"""
FRAGMENT = """
#version 330
in vec3 point, norm, pigment;
out vec4 frag;
uniform vec3 eye;
uniform mat4 light;
uniform sampler2DShadow depth;
uniform bool ground;
uniform vec3 axle;
uniform float sonar;
uniform float beat;
uniform int steps;
uniform vec2 path[120];

float stripe(vec2 p){
  vec2 a=abs(fract(p-.5)-.5)/max(fwidth(p),vec2(.0001));
  return 1.-smoothstep(.12,1.,min(a.x,a.y));
}
float shade(){
  vec3 uv=(light*vec4(point,1.)).xyz*.5+.5;
  if(any(greaterThan(abs(uv.xy-.5),vec2(.499))))return 1.;
  float sum=0.;
  for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++)
    sum+=texture(depth,vec3(uv.xy+vec2(i,j)*.00032,uv.z-.00034));
  return sum/9.;
}
void main(){
  vec3 N=normalize(norm),V=normalize(eye-point),L=normalize(vec3(-.43,1.,.55));
  vec3 base=pigment;
  vec2 p=point.xz;
  float occ=shade();
  vec3 radiance=vec3(0.);
  if(ground){
    float pool=exp(-.00011*dot(p-axle.xy,p-axle.xy));
    base=mix(vec3(.004,.011,.023),vec3(.016,.048,.079),pool*.82);
    base+=vec3(.016,.035,.041)*(.38*stripe(p/8.)+.47*stripe(p/40.));
    vec2 local=p-axle.xy;
    vec2 dir=vec2(sin(axle.z),-cos(axle.z));
    float along=dot(local,dir),side=abs(dot(local,vec2(dir.y,-dir.x)));
    base*=1.-.67*exp(-.013*dot(local-2.*dir,local-2.*dir));
    if(sonar>0. && along>8. && along<sonar+1.5){
      float aperture=max(1.5,along*.157);
      float r=length(local);
      float beam=1.-smoothstep(.87,1.,side/aperture);
      float band=1.-smoothstep(0.,max(.13,fwidth(along)),abs(fract(r/14.-beat)-.5)*10.);
      radiance+=vec3(1.,.38,.045)*(beam*(.17+band*.45)+.65*exp(-side*2.4)+.88*exp(-abs(r-sonar)*1.15)*beam);
    }
    float trail=100000.;
    for(int i=1;i<steps;i++){
      vec2 v=path[i]-path[i-1],w=p-path[i-1];
      vec2 s=w-v*clamp(dot(w,v)/max(dot(v,v),.00001),0.,1.);
      trail=min(trail,dot(s,s));
    }
    radiance+=vec3(.018,.72,.55)*(.21*exp(-.23*trail)+.87*(1.-smoothstep(.07,.46,trail)));
  }
  float diffuse=max(0.,dot(L,N));
  float rim=pow(1.-max(0.,dot(V,N)),3.);
  vec3 c=base*(vec3(.43,.49,.56)+.17*N.y+vec3(1.,.95,.87)*diffuse*occ*.83);
  float spec=pow(max(dot(normalize(L+V),N),0.),35.);
  if(!ground){
    c+=vec3(.18,.32,.46)*rim*.28+vec3(.33,.32,.29)*spec*occ;
    c*=.68+.32*smoothstep(0.,2.,point.y);
  }
  c+=radiance;
  frag=vec4(pow(max(c,vec3(0.)),vec3(1./2.2)),1.);
}
"""


def unit(v):
    return v/np.linalg.norm(v)


def view(eye, focus):
    z=unit(eye-focus)
    x=unit(np.cross([0.,1.,0.],z))
    r=np.array([x,np.cross(z,x),z])
    m=np.eye(4)
    m[:3,:3]=r
    m[:3,3]=-r@eye
    return m


def transform(x,y,z,a=0,spin=0):
    c,s=cos(a),sin(a)
    u,v=cos(spin),sin(spin)
    return np.array([[c,s*v,s*u,x],[0,u,-v,y],[-s,c*v,c*u,z],[0,0,0,1.]])


def mat(m):
    return m.T.astype('f4').tobytes()


class Stage:
    def __init__(self):
        ctx=self.ctx=gl.create_standalone_context(require=330)
        ctx.enable(gl.DEPTH_TEST)
        self.main=ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
        self.shadow=ctx.program(vertex_shader=VERTEX,fragment_shader='#version 330\nvoid main(){}')
        self.out=ctx.simple_framebuffer((WIDTH,HEIGHT),components=4,samples=4)
        self.img=ctx.simple_framebuffer((WIDTH,HEIGHT))
        tex=self.depth=ctx.depth_texture((2048,2048))
        tex.repeat_x=tex.repeat_y=False
        self.shadow_map=ctx.framebuffer(depth_attachment=tex)
        raw=check_output(['node','scene.mjs'],cwd=Path(__file__).resolve().parent)
        self.vaos=[]
        for _ in range(4):
            n=struct.unpack('<I',raw[:4])[0]
            self.mesh(raw[4:n+4])
            raw=raw[n+4:]
        floor=[[x,0,z,0,1,0,1,1,1] for x,z in
               [(-900,-900),(-900,900),(900,900),(-900,-900),(900,900),(900,-900)]]
        self.mesh(np.array(floor,dtype='f4').tobytes())

    def mesh(self,raw):
        buf=self.ctx.buffer(raw)
        self.vaos.append((self.ctx.vertex_array(self.main,[(buf,'3f 3f 3f','pos','normal','color')]),
                          self.ctx.vertex_array(self.shadow,[(buf,'3f 24x','pos')])))

    def project(self,point):
        p=self.camera@np.array([*point,1.])
        return (p[0]/p[3]+1)*WIDTH/2,(1-p[1]/p[3])*HEIGHT/2

    def draw(self,xyz,look,distance,azimuth,altitude,sonar,beat,trail=(),spins=(0.,0.),studio=False,
             screen=(448,345)):
        x,y,heading=xyz
        h=radians(heading)
        focus=np.array(look,dtype=float)
        a,e=radians(azimuth),radians(altitude)
        eye=focus+distance*np.array([sin(a)*cos(e),sin(e),cos(a)*cos(e)])
        q=1/tan(radians(38)/2)
        # Off-axis projection leaves the right third for the 2D map.
        projection=np.array([[q*HEIGHT/WIDTH,0,1-2*screen[0]/WIDTH,0],
                             [0,q,2*screen[1]/HEIGHT-1,0],[0,0,-1.002,-2.002],[0,0,-1.,0]])
        self.camera=projection@view(eye,focus)
        span=32 if studio else 170
        light=np.diag([1/span,1/span,-1/400,1])@view(focus+np.array([-129,300,165]),focus)
        light[2,3]-=np.linalg.norm([-129,300,165])/400
        transforms=[np.eye(4),transform(x,0,-y,pi-h)]
        transforms.extend(transforms[1]@transform(0,3,0,spin=v) for v in spins)
        self.shadow_map.use()
        self.shadow_map.clear(depth=1.)
        self.shadow['camera'].write(mat(light))
        for i,m in enumerate(transforms):
            if i==0 and studio:continue
            self.shadow['model'].write(mat(m))
            self.vaos[i][1].render()
        self.out.use()
        self.out.clear(depth=1.)
        self.depth.use(0)
        pr=self.main
        pr['camera'].write(mat(self.camera))
        pr['light'].write(mat(light))
        pr['eye'].value=tuple(eye)
        pr['axle'].value=(x,-y,h)
        pr['sonar'].value=sonar or 0.
        pr['beat'].value=beat
        path=np.zeros((120,2),dtype='f4')
        if len(trail):path[:len(trail)]=trail
        pr['path'].write(path.tobytes())
        pr['steps'].value=len(trail)
        for i,m in enumerate(transforms+[np.eye(4)]):
            if i==0 and studio:continue
            pr['ground'].value=i==4
            pr['model'].write(mat(m))
            self.vaos[i][0].render()
        self.ctx.copy_framebuffer(self.img,self.out)
        return Image.frombytes('RGB',(WIDTH,HEIGHT),self.img.read(components=3),'raw','RGB',0,-1)
