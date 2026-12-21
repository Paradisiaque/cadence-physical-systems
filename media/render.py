"""Render study 007 as an offline, silent film from public measurements."""
import argparse
from functools import lru_cache
import json
from math import sin, cos, radians, tau
import sys
from pathlib import Path
from subprocess import Popen, PIPE

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stage import Stage, WIDTH, HEIGHT

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'experiments'/'007-xrp-spatial'
sys.path.insert(0,str(DATA))
from spatial_room import Room

FPS,SECONDS=24,44
START,MISS,STOP,RESULTS=10.,34.,37.5,40.
WHITE='#f4f9fc'
SUB='#adc5d5'
MINT='#56efd6'
GOLD='#ffb968'
RED='#ff866d'
INK='#091624'
GRID='#223b50'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def smooth(t):
    x=max(0,min(t,1))
    return x*x*(3-2*x)


def blend(a,b,t):
    return a+(b-a)*t


@lru_cache(None)
def face(size,weight):
    folder=Path('/System/Library/Fonts')
    if (folder/'Avenir Next.ttc').exists():
        if weight=='mono':
            return ImageFont.truetype(str(folder/'Menlo.ttc'), size)
        return ImageFont.truetype(str(folder/'Avenir Next.ttc'),size,index={'regular':5,'bold':0,'semi':2}[weight])
    return ImageFont.truetype('DejaVuSansMono.ttf' if weight=='mono' else
                              'DejaVuSans-Bold.ttf' if weight=='bold' else 'DejaVuSans.ttf',size)


def label(d,x,y,text,size=20,color=WHITE,weight='semi',align='l',width=1000):
    font=face(size,weight)
    while font.getlength(text)>width:
        size-=1
        font=face(size,weight)
    d.text((x,y),text,font=font,anchor=align+'m',fill=color)


def brand(d):
    for i in range(3):
        x=43+10*i
        d.polygon([(x,44),(x+7,26),(x+14,26),(x+7,44)],'#ff8257')
    label(d,91,36,'CADENCE   /   007',18,WHITE,'bold')
    d.rounded_rectangle((275,21,411,50),14,fill='#153f45')
    label(d,343,36,'SIMULATION',15,MINT,'bold','m')


def arrow(d,x,y,heading,r):
    a=radians(heading)
    d.polygon([(x+(u*cos(a)-v*sin(a))*r,y+(u*sin(a)+v*cos(a))*r)
               for u,v in [(0,-1.25),(.85,1),(0,.6),(-.85,1)]],WHITE)


def minimap(im,row,history,training=False):
    # The trace contains exact Cadence cell centres. Do not accumulate a
    # second history, as the sheet can lose or merge earlier activations.
    size=328
    m=Image.new('RGB',(size*2,size*2),'#0d2031')
    d=ImageDraw.Draw(m)
    pitch=8 if not training else 10
    def xy(p):
        return (size+pitch*p[0]/4,size+pitch*((44 if training else 12)-p[1])/4)
    for n in range(-32,33):
        x,y=xy((8*n,8*n))
        tint=GRID if n%5==0 else '#162d40'
        d.line((x,0,x,size*2),fill=tint,width=2)
        d.line((0,y,size*2,y),fill=tint,width=2)
    if len(history)>1:
        d.line([xy(p) for p in history],fill='#6395ae',width=5,joint='curve')
    for hit in row['hits']:
        x,y=xy(hit)
        d.rounded_rectangle((x-pitch+1,y-pitch+1,x+pitch-1,y+pitch-1),3,fill=MINT)
    x,y=xy(row['pose'])
    h=radians(row['pose'][2])
    dist=(row['cm'] or 0)*pitch/4
    tip=(x+dist*sin(h),y-dist*cos(h))
    d.line((x,y,*tip),fill=GOLD,width=4)
    d.ellipse((tip[0]-6,tip[1]-6,tip[0]+6,tip[1]+6),fill=GOLD)
    d.ellipse((x-24,y-24,x+24,y+24),fill='#244352',outline=WHITE,width=2)
    arrow(d,x,y,row['pose'][2],15)
    im.paste(m.resize((size,size),Image.Resampling.LANCZOS),(920,79))
    draw=ImageDraw.Draw(im)
    draw.rectangle((920,79,1247,406),outline='#325266')
    draw.rectangle((922,423,933,434),fill=MINT)
    label(draw,942,429,str(len(row['hits']))+' hit cells',17,SUB)
    draw.line((1090,429,1111,429),fill=GOLD,width=3)
    label(draw,1121,429,'Front sonar',17,SUB)


def style_background():
    y,x=np.mgrid[:HEIGHT,:WIDTH]
    top=.90*np.clip((234-y)/96,0,1)
    bottom=np.clip((y-500)/78,0,1)
    side=np.clip((x-790)/100,0,1)**2
    mask=np.maximum.reduce([top,bottom,side])*228
    out=Image.new('RGBA',(WIDTH,HEIGHT),'#041221')
    out.putalpha(Image.fromarray(mask.astype('u1')))
    return out


class Film:
    def __init__(self):
        self.stage=Stage()
        self.training=read(HERE/'training.json')
        data=read(DATA/'trajectory.json')
        self.report=read(DATA/'report.json')
        self.rows=data['frames']
        assert data['seed']==8100 and len(self.rows)==116
        assert self.rows[-2]['action']=='right' and self.rows[-2]['cm']<=40
        assert self.rows[-1]['action']=='stop'
        self.poses=np.array([[r['x'],r['y'],r['heading']] for r in self.rows])
        # The trace omits encoders. Replay the exact 100 ms pulses and check
        # every pose before using the reconstructed left/right wheel counts.
        # Room uses independent random streams for sensor noise and motion.
        room=Room(data['seed'])
        states=[]
        for i,row in enumerate(self.rows):
            pose=(room.x,room.y,room.heading)
            if not np.allclose(pose,self.poses[i],rtol=0,atol=1e-8):
                raise ValueError(f'Motion replay diverged at decision {i+1}')
            states.append((*pose,*room.sense()['counts']))
            if row['action']=='stop':
                break
            for pulse in range(6):
                if not room.step(row['action']):
                    raise ValueError(f'Unexpected contact at decision {i+1}')
                if pulse<5:
                    states.append((room.x,room.y,room.heading,*room.sense()['counts']))
        self.motion=np.array(states)
        self.motion[:,3:]*=tau/585
        self.overlay=style_background()

    def moving_scene(self,t):
        # Interpolate only the visible mesh and camera between decision frames.
        # Readouts and map data are held at the decision that preceded motion.
        f=min(114.,max(0.,(t-START)*114/(MISS-START)))
        if t>=MISS:
            f=114+smooth((t-STOP+.65)/.65)
        i=int(f); j=min(i+1,115)
        u=f*6
        k=int(u)
        state=blend(self.motion[k],self.motion[min(k+1,len(self.motion)-1)],u-k)
        pose,spin=state[:3],state[3:]
        row=self.rows[i]
        x,y,h=pose
        # Smooth the camera target across turns without changing the motion.
        lookahead=lambda k: np.mean(self.poses[max(0,k-5):k+6,2])
        ahead=blend(lookahead(i),lookahead(j),f-i)
        angle=radians(ahead)
        front=18-7*smooth((f-105)/10)
        focus=(x+front*sin(angle),2,-y-front*cos(angle))
        overview=1-smooth(f/19)+.6*sin(radians(180*min(1,max(0,(f-62)/42))))**2
        distance=137+27*sin(f*.036)**2-42*smooth((f-106)/8)+208*overview
        azimuth=-23+42*sin(f*.035)
        alt=48+9*sin(f*.043)**2+12*overview
        path=[(r['x'],-r['y']) for r in self.rows[:i+1]]+[(x,-y)]
        scene=self.stage.draw(pose,focus,distance,azimuth,alt,row['cm'],t*1.4,path,spin,screen=(439,348))
        return scene,row,i

    def frame(self,t):
        train=t<START
        if train:
            data=self.training
            mirror=t>=6.1
            key='mirror' if mirror else 'example'
            example=data['teacher'][data[key+'_index']]
            row=dict(example,pose=[0,0,0])
            idx=round(smooth((t-.4)/8.7)*(len(data['checkpoints'])-1))
            check=data['checkpoints'][idx]
            scene=self.stage.draw((0,0,0),(0,4,-3),47+8*smooth(t/10),130+3*t,32+8*smooth(t/10),
                                  row['cm'],t*1.2,studio=True,screen=(430,344))
        else:
            scene,row,i=self.moving_scene(t)
        scene.paste(self.overlay,mask=self.overlay.getchannel('A'))
        d=ImageDraw.Draw(scene)
        d.rectangle((888,0,1280,720),INK)
        d.line((888,0,888,720),fill='#2a4257')
        brand(d)
        if train:
            title='Teaching the XRP to remember'
            label(d,44,96,title,40,WHITE,'bold',width=796)
            label(d,45,143,'Simulated lesson    /    Same front range, opposite side echoes',21,SUB)
            label(d,920,41,'Teacher example',26,WHITE,'bold')
            label(d,1246,42,'MIRROR' if mirror else 'ORIGINAL',15,MINT,'bold','r')
            minimap(scene,row,[],True)
            cx,cy=1084+(10 if mirror else -10),263
            d.ellipse((cx-17,cy-17,cx+17,cy+17),outline=MINT,width=2)
            sign=1 if mirror else -1
            d.line((cx+17*sign,cy,cx+43*sign,cy),fill=MINT,width=2)
            label(d,cx+51*sign,cy,'Right' if mirror else 'Left',17,MINT,'bold','l' if mirror else 'r')
            for x,text,value in [(920,'Teacher',row['action']),(1096,'Cadence',check[key])]:
                label(d,x,478,text,18,SUB)
                label(d,x,514,value.title(),32,WHITE if x==920 else MINT,'bold')
            label(d,920,571,'Original examples matched',18,SUB)
            label(d,920,616,str(check['correct'])+' / '+str(check['total']),36,WHITE,'bold')
            d.rounded_rectangle((920,658,1247,668),5,fill=GRID)
            d.rounded_rectangle((920,658,920+327*check['correct']/check['total'],668),5,fill=MINT)
            if t<3.1:
                cap='Cadence starts with 214 labeled examples.'
                note='The teacher sees the same sensor features as the robot.'
            elif t<6.1:
                cap='It saw a close echo on the left.'
                note='The front now reads 99.91 cm. The teacher asks for a right turn.'
            else:
                cap='With the echo on the right, Cadence turns left.'
                note='The front reading stays the same. Only the remembered side changes.'
            footer='Training update  '+str(check['update'])+' / 144'
            progress=check['update']/144
            color=MINT
        else:
            title='Testing in an unseen room'
            label(d,44,96,title,40,WHITE,'bold')
            label(d,45,143,'Room 8100    /    Weights frozen    /    Empty map at start',21,SUB)
            label(d,920,41,'Echo memory',26,WHITE,'bold')
            label(d,1246,42,'8 cm cells',17,MINT,'semi','r')
            minimap(scene,row,[p['pose'] for p in self.rows[:i+1]])
            label(d,920,489,'Front sonar',20,SUB)
            label(d,920,538,f"{row['cm']:.2f} cm",43,GOLD,'bold')
            label(d,920,608,'Cadence choice',20,SUB)
            color=RED if i==114 else MINT
            label(d,920,659,row['action'].title(),43,color,'bold')
            if i<20:
                cap='The XRP enters with an empty map.'
                note='Each decision uses the nearest valid return from three sonar polls.'
            elif i<42:
                cap='Past echoes stay on the map.'
                note='The white arrow tracks estimated position from wheel counts and yaw.'
            elif i<64:
                cap='The robot sees only a narrow beam.'
                note='The room is visible to us. Cadence gets no floor plan or true position.'
            elif i<86:
                cap='The map keeps evidence of nearby surfaces.'
                note='Blank cells are unknown. The teal path follows the simulated robot.'
            elif i<105:
                cap='The weights stay fixed throughout this run.'
                note='Its estimate changes as new echoes arrive and the wheels turn.'
            elif i<114:
                cap='A close obstacle comes into view.'
                note='The teacher’s stop threshold is 40 cm.'
            elif i==114:
                cap='Missed stop at 37.66 cm'
                note='The policy chose Right. The teacher would have stopped here.'
            else:
                cap='One decision later, the XRP stops.'
                note='The front range is 35.86 cm. This is a simulated run.'
            footer=f'Decision  {i+1} / 116'
            progress=(i+1)/116
        label(d,44,586,cap,31,RED if not train and i==114 else WHITE,'bold',width=805)
        label(d,45,630,note,21,SUB,'regular',width=802)
        label(d,45,680,footer,17,color,'semi')
        d.rounded_rectangle((300,678,843,683),2,fill='#344b5f')
        if progress:d.rounded_rectangle((300,678,300+543*progress,683),2,fill=color)
        return scene

    def poster(self):
        scene=self.stage.draw((0,0,0),(0,4,-3),42,-132,34,99.91,.7,studio=True,screen=(895,334))
        d=ImageDraw.Draw(scene)
        grad=Image.new('RGBA',(WIDTH,HEIGHT),'#071623')
        x=np.arange(WIDTH)
        a=np.clip((785-x)/380,0,1)*236
        grad.putalpha(Image.fromarray(np.broadcast_to(a.astype('u1'),(HEIGHT,WIDTH)).copy()))
        scene.paste(grad,mask=grad.getchannel('A'))
        brand(d)
        label(d,48,185,'SPATIAL MEMORY',21,MINT,'bold')
        label(d,43,268,'Teaching the',70,WHITE,'bold')
        label(d,43,353,'XRP to',70,WHITE,'bold')
        label(d,43,438,'remember',70,MINT,'bold')
        label(d,49,550,'One front sensor. A map of past echoes.',24,WHITE,'semi')
        label(d,49,593,'From training to an unseen room',23,SUB,'regular')
        return scene

    def result(self,t):
        scene=self.stage.draw((0,0,0),(0,4,-3),49,-120-3*(t-40),36,0.,0.,studio=True,screen=(958,351))
        d=ImageDraw.Draw(scene)
        grad=Image.new('RGBA',(WIDTH,HEIGHT),'#071623')
        a=np.clip((815-np.arange(WIDTH))/270,0,1)*240
        grad.putalpha(Image.fromarray(np.broadcast_to(a.astype('u1'),(HEIGHT,WIDTH)).copy()))
        scene.paste(grad,mask=grad.getchannel('A'))
        brand(d)
        label(d,44,131,'16 unseen rooms',52,WHITE,'bold')
        label(d,47,193,'Rooms with simulated contact',26,SUB)
        totals=self.report['summary']
        for y,k,title,color in [(267,'remembered','Echo memory',MINT),(345,'current_only','Current echo only',WHITE)]:
            label(d,48,y,title,28,color)
            label(d,538,y,str(totals[k]['collisions'])+' / 16',41,color,'bold','r')
        d.line((49,401,538,401),fill=GRID,width=2)
        label(d,48,460,'Two missed stops',34,RED,'bold')
        label(d,48,513,'94 of 96 separate stop probes passed.',24,WHITE)
        label(d,48,628,'Simulation only. No physical deployment.',22,SUB)
        return scene


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',type=Path,help='Save sample frames to this directory instead of encoding')
    args=parser.parse_args()
    film=Film()
    if args.preview:
        args.preview.mkdir(parents=True,exist_ok=True)
        film.poster().save(args.preview/'poster.png')
        for t in (0,4,9,10,12,14,17,21,25,28,30,33,35,39,43):
            (film.frame(t) if t<RESULTS else film.result(t)).save(args.preview/f'frame-{t}.png')
        return
    film.poster().save(HERE/'spatial-nursery.png',optimize=True)
    with Popen([get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','17','-maxrate','1500k',
                '-bufsize','2400k','-pix_fmt','yuv420p','-movflags','+faststart',str(HERE/'spatial-nursery.mp4')],
               stdin=PIPE) as ff:
        for n in range(SECONDS*FPS):
            t=n/FPS
            frame=film.frame(t) if t<RESULTS else film.result(t)
            ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("Encoding failed")


if __name__=='__main__':
    main()
