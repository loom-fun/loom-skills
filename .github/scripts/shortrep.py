"""shortrep.py FILE...: replies whose text is empty or short for their token count (tool calls and reasoning included)"""
import json,sys
for f in sys.argv[1:]:
    n=s=0; bad=[]; lo=9e9
    for l in open(f):
        try: r=json.loads(l)
        except ValueError: continue
        k=r.get('n') or r.get('completion_tokens')
        if not isinstance(k,int) or 'content' not in r and 'reasoning' not in r and 'message' not in r: continue
        m=r.get('message') or {}
        t=(r.get('reasoning') or m.get('reasoning_content') or '')+(r.get('content') or m.get('content') or '')+json.dumps(r.get('calls') or m.get('tool_calls') or '')
        c=len(t)-2; n+=1; lo=min(lo,c/k)
        if c<1.5*k: bad.append((r.get('name') or r.get('i'),k,c))
    if n: print(f"{'/'.join(f.split('/')[-2:])}: {n} replies, fewest chars/token {lo:.2f}, short: {bad}")
