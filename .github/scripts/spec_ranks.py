"""probe.py URL TAG: diagnostic prompts; /logz/stream per prompt (the per-step SPAN records) into TAG/<prompt>.logz"""
import sys,json,subprocess,time,urllib.request as u
sys.path.insert(0,'.'); sys.path.insert(0,__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'../../skills/loom-benchmark/scripts'))
from prompt_set import ESSAY, decode_2k_prompt
from bench_common import doc
U,TAG=sys.argv[1:3]
while not json.load(u.urlopen(U+"/v1/models"))["data"]: time.sleep(1)
mid=json.load(u.urlopen(U+"/v1/models"))["data"][0]["id"]
def req(p,n,**kw):
    b={"model":mid,"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0,**kw}
    for i in range(300):
        try: return json.load(u.urlopen(u.Request(U+"/v1/chat/completions",json.dumps(b).encode(),{"content-type":"application/json"}),timeout=300))
        except Exception as e: err=e; time.sleep(1)
    raise err
req("Say hi.",8)
P=[("essay",ESSAY),("2k0",decode_2k_prompt(0,"seed p4",doc)),("2k1",decode_2k_prompt(1,"seed p4",doc)),
("code","Write a Python implementation of a red-black tree with insert, delete and search, with comments."),
("math","A train leaves at 9:00 at 80 km/h; another leaves the same station at 10:30 at 120 km/h on the same track. When and where does it catch up? Show each step, then generalise."),
("story","Write a short story about a lighthouse keeper who finds a message in a bottle."),
("json","Produce a JSON array of 12 fictional employees with name, title, department, salary, start date and skills."),
("ball","How long would it take for a ball dropped from a height of 10 meters to hit the ground?"),
("sql","Given tables orders(id, customer_id, total, created_at) and customers(id, name, country), write SQL for monthly revenue per country and explain it."),
("french","Explique la photosynthese a un enfant de dix ans, en francais."),
("german","Schreibe eine formelle E-Mail an einen Vermieter wegen einer defekten Heizung."),
("list","Give me 20 practical tips for reducing household energy use, one line each."),
("history","Summarise the causes and consequences of the Congress of Vienna."),
("bash","Write a bash script that backs up a directory with rsync, rotates seven daily copies and logs errors."),
("advice","I have a job interview tomorrow and I am nervous. What should I do tonight?"),
("logic","Three boxes are labelled apples, oranges and mixed; every label is wrong. You may draw one fruit from one box. How do you find the right labels?"),
("poem","Write a sonnet about winter rain in a city."),
("copy1",decode_2k_prompt(2,"seed p4",doc)),("copy2",decode_2k_prompt(3,"seed p4",doc)),
("edit","Repeat this function with the variable n renamed to count, nothing else changed:\n\ndef primes(n):\n    sieve = [True] * (n + 1)\n    sieve[0:2] = [False, False]\n    for i in range(2, int(n ** 0.5) + 1):\n        if sieve[i]:\n            for j in range(i * i, n + 1, i):\n                sieve[j] = False\n    return [i for i, p in enumerate(sieve) if p]\n"),
("s1_story","Write a short story about a lighthouse keeper who finds a message in a bottle."),
("s2_code","Write a Python implementation of a red-black tree with insert, delete and search, with comments."),
("s3_pen","Give me 20 practical tips for reducing household energy use, one line each.")]
KW={"s1_story":dict(temperature=0.8,seed=7),"s2_code":dict(temperature=0.8,top_p=0.95,seed=11),"s3_pen":dict(temperature=0.7,seed=3,repeat_penalty=1.1)}   # seeded sampling: same text expected
if sys.argv[3:4]==["long"]:   # past 8192 positions
    T9="Read this documentation, then "
    A=[("essay","Write a long, detailed essay discussing this documentation."),("story","write a short story in which its main character has to use this system for the first time."),
       ("review","list its ten weakest points and how you would rewrite each one."),("code","write a Python script that automates the most common task it describes, with comments."),
       ("faq","write a FAQ of eight questions a new user would ask, with answers."),("french","resume the main ideas in French for a manager.")]
    P=[(f"{k}{z//1000}k",f"[seed p4 {k}] "+(q if k=="essay" else T9+q)+"\n\n"+doc(z)) for z in (16000,32000) for k,q in A]
for n,p in P:
    f=open(f"{TAG}/{n}.logz","w"); c=subprocess.Popen(["curl","-sN","-H","X-Loom-Model: "+mid,U+"/logz/stream"],stdout=f); time.sleep(.5)
    t=time.time(); r=req(p,400,**KW.get(n,{})); dt=time.time()-t; time.sleep(1); c.kill()
    json.dump(r,open(f"{TAG}/{n}.json","w")); m=r["choices"][0]["message"]; x=(m.get("reasoning_content") or "")+"|||"+(m.get("content") or ""); print(n,r["usage"]["prompt_tokens"],r["usage"]["completion_tokens"],"BAD at %d"%x.index("\ufffd") if "\ufffd" in x else "clean",round(dt,2),flush=True)
