"""probe.py URL TAG: diagnostic prompts; /logz/stream per prompt (the per-step SPAN records) into TAG/<prompt>.logz"""
import sys,json,subprocess,time,urllib.request as u
sys.path.insert(0,'.'); sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'../../skills/loom-benchmark/scripts'))
from prompt_set import ESSAY, decode_2k_prompt
from bench_common import doc
U,TAG=sys.argv[1:3]
while not json.load(u.urlopen(U+"/v1/models"))["data"]: time.sleep(1)
mid=json.load(u.urlopen(U+"/v1/models"))["data"][0]["id"]
def req(p,n):
    b={"model":mid,"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0}
    for i in range(300):
        try: return json.load(u.urlopen(u.Request(U+"/v1/chat/completions",json.dumps(b).encode(),{"content-type":"application/json"}),timeout=300))
        except Exception as e: err=e; time.sleep(1)
    raise err
req("Say hi.",8)
P=[("essay",ESSAY),("2k0",decode_2k_prompt(0,"seed p4",doc)),("2k1",decode_2k_prompt(1,"seed p4",doc)),
("code","Write a Python implementation of a red-black tree with insert, delete and search, with comments."),
("math","A train leaves at 9:00 at 80 km/h; another leaves the same station at 10:30 at 120 km/h on the same track. When and where does it catch up? Show each step, then generalise."),
("story","Write a short story about a lighthouse keeper who finds a message in a bottle."),
("json","Produce a JSON array of 12 fictional employees with name, title, department, salary, start date and skills.")]
for n,p in P:
    f=open(f"{TAG}/{n}.logz","w"); c=subprocess.Popen(["curl","-sN","-H","X-Loom-Model: "+mid,U+"/logz/stream"],stdout=f); time.sleep(.5)
    t=time.time(); r=req(p,400); dt=time.time()-t; time.sleep(1); c.kill()
    json.dump(r,open(f"{TAG}/{n}.json","w")); print(n,r["usage"],round(dt,2),flush=True)
