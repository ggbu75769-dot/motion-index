from match import load,rank,encode
import numpy as np, json
from pathlib import Path
clips,bank=load()
assert len(bank)==6
assert not rank(bank,[None]*24)
for k,v in clips.items():
    a,b=v['seconds']
    assert b>=a+3 and len(v['query'])==len(v['reference'])==24
    assert rank(bank,v['reference'])[0]==(k,0.0)
    assert not rank(bank,[v['reference'][0]]*24)
    reflected=[[[2-x,y,w] for x,y,w in frame] if frame else None for frame in v['reference']]
    assert np.allclose(encode(reflected),bank[k],atol=1e-5)
scores={k:rank(bank,v['query']) for k,v in clips.items()}
assert json.loads(json.dumps(scores))==json.loads(Path('results.json').read_text())
print(sum(h[0][0]==k for k,h in scores.items()),'of',len(scores),'at rank one')
# Scale test: 5000 distinguishable numeric keys with deterministic random vectors.
# This tests the search code only. It cannot measure exercise recognition.
fake=dict(enumerate(np.random.default_rng(49).random((5000,72),dtype=np.float32)*4))
fake[4999]=bank['power']
assert rank(fake,clips['power']['reference'])[0]==(4999,0.0)
print('5000-row lookup passed')
