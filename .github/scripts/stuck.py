"""stuck.py LOGZ...: per request the longest run of 1-token verify steps (a reply whose state broke accepts no draft again; normal replies stay under ~8)"""
import json,sys
for f in sys.argv[1:]:
    R={};seen=set()
    for l in open(f):
        if '"event":"span"' not in l or '"verify"' not in l: continue
        try: d=json.loads(l[6:])
        except ValueError: continue
        if d['sequence'] in seen: continue
        seen.add(d['sequence']); r=R.setdefault(d['request'],[0,0,0,0]); r[2]+=1
        r[0]=r[0]+1 if d['output_tokens']==1 else 0
        if r[0]>r[1]: r[1]=r[0]; r[3]=d['position']
    print(f.split('/')[-1],'longest run of 1-token steps',max([r[1] for r in R.values()] or [0]),'stuck (request, run, steps, last position):',[(q,r[1],r[2],r[3]) for q,r in R.items() if r[1]>=12])
