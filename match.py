"""One reference segment per label, no filename or time in the features."""
import json, sys
from pathlib import Path
import numpy as np

def encode(rows):
    good = [r for r in rows if r and np.median(np.asarray(r)[:,2])>.55]
    if len(good)<len(rows)*.6: return None
    xy=np.asarray(good)[:,:,:2]
    hip=xy[:,6:8].mean(1)
    shoulder=xy[:,:2].mean(1)
    size=np.linalg.norm(shoulder-hip,axis=1)
    keep=size>.045
    if keep.sum()<len(rows)*.5: return None
    xy=(xy[keep]-hip[keep,None,:])/size[keep,None,None]
    # Collapse left/right ordering. Vertical travel and bilateral separation
    # survive a horizontally flipped view.
    pairs=xy.reshape(len(xy),6,2,2)
    height=np.sort(pairs[:,:,:,1],axis=2).reshape(len(xy),12)
    width=np.linalg.norm(pairs[:,:,0]-pairs[:,:,1],axis=2)
    z=np.clip(np.c_[height,width],-3,3)
    if np.max(np.ptp(z,axis=0))<.15: return None
    return np.r_[np.percentile(z,[10,50,90],axis=0).ravel(),
                 np.mean(abs(np.diff(z,axis=0)),axis=0)].astype('float32')

def rank(bank, rows, k=3):
    query=encode(rows)
    if query is None: return []
    names=list(bank)
    distances=np.linalg.norm(np.stack(list(bank.values()))-query,axis=1)
    return [(names[i],round(float(distances[i]),4)) for i in np.argsort(distances)[:k]]

def load():
    clips=json.loads(Path('clips.json').read_text())
    bank={key:encode(pair['reference']) for key,pair in clips.items()}
    if any(v is None for v in bank.values()): raise ValueError('Invalid reference')
    return clips,bank

if __name__=='__main__':
    clips,bank=load()
    if len(sys.argv)>1:
        rows=json.loads(Path(sys.argv[1]).read_text())
        for i in range(0,len(rows)-23,8):
            print(i//8,rank(bank,rows[i:i+24]) or 'insufficient motion or pose')
    else:
        results={name:rank(bank,pair['query']) for name,pair in clips.items()}
        print(json.dumps(results,indent=2))
