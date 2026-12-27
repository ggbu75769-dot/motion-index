import json
from pathlib import Path
times={'power':(41,46),'tuck':(34,41),'press':(39,46),'lunge':(53,59),'deadlift':(69,74),'stagger':(41,46)}
out={}
for name,(a,b) in times.items():
    rows=json.loads(Path('scratch',name+'.json').read_text())
    assert b-a>=3 and len(rows)>=(b+3)*8
    out[name]=dict(seconds=[a,b],reference=rows[a*8:a*8+24],query=rows[b*8:b*8+24])
Path('clips.json').write_text(json.dumps(out,separators=(',',':')))
