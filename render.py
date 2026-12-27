"""Render the actual ranked outputs and the 24 samples that led to each one."""
from match import load, rank
import numpy as np, cv2, subprocess

labels={'power':'Power jump','tuck':'Tuck jump','press':'Overhead push press',
        'lunge':'Forward lunge','stagger':'Staggered squat jump','deadlift':'Sumo deadlift'}
cream=(228,243,246)
mint=(159,239,138)
orange=(92,154,255)
grey=(167,159,151)
def text(x,y,s,size=.6,color=cream,width=1):
    cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,width,cv2.LINE_AA)

def panel(x,rows,i,caption,color):
    text(x,170,caption,.54,color)
    cv2.rectangle(img,(x,186),(x+247,466),(43,35,28),-1)
    if rows[i] is None:
        text(x+44,332,'Tracking gap',.6,grey)
        return
    p=np.asarray(rows[i])
    center=p[6:8,:2].mean(0)
    scale=max(.06,np.linalg.norm(p[:2,:2].mean(0)-center))
    pts=np.rint((p[:,:2]-center)*38/scale+[124,140]).astype(int)
    tile=img[186:467,x:x+248]
    for a,b in [(0,1),(0,2),(2,4),(1,3),(3,5),(0,6),(1,7),(6,7),(6,8),(7,9),(8,10),(9,11)]:
        if min(p[a,2],p[b,2])>.5:
            cv2.line(tile,tuple(pts[a]),tuple(pts[b]),color,3,cv2.LINE_AA)
    for j,point in enumerate(pts):
        if p[j,2]>.5: cv2.circle(tile,tuple(point),4,cream,-1,cv2.LINE_AA)
    cv2.line(tile,(0,278),(int(247*(i+1)/24),278),color,3)

if __name__=='__main__':
    clips,bank=load()
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
            '-s','960x540','-r','8','-i','-','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',
            '-movflags','+faststart','demo.mp4'],stdin=subprocess.PIPE,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        for idx,(name,clip) in enumerate(clips.items(),1):
            hits=rank(bank,clip['query'])
            pred=hits[0][0]
            color=mint if pred==name else orange
            for i in range(32):
                img=np.full((540,960,3),(27,21,16),np.uint8)
                text(38,42,'MOTION INDEX     /     VIDEO RETRIEVAL                              %02d   OF   06'%idx,.59,mint)
                text(38,110,labels[name],1.35,cream,2)
                panel(38,clip['query'],min(i,23),'QUERY    %ds'%clip['seconds'][1],cream)
                panel(305,clips[pred]['reference'],min(i,23),'NEAREST REFERENCE',color)
                text(590,209,'DISTANCE    /    LOWER WINS',.52,grey)
                for j,(k,d) in enumerate(hits):
                    y=252+54*j
                    text(590,y,labels[k],.61,color if j==0 else cream)
                    text(867,y,'%.2f'%d,.58)
                text(590,436,'MATCH' if pred==name else 'MISS',.89,color,2)
                text(38,508,'3 s windows   /   8 Hz   /   same source per class   /   Army Combat Fitness Test',.52,grey)
                proc.stdin.write(img.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('ffmpeg failed')
