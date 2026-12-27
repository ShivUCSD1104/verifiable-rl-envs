"""SQLite wallet simulator, independent oracle and executable rewards."""
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parent
schema = 'CREATE TABLE events(merchant TEXT, wallet INTEGER, seq INTEGER, id TEXT, rev INTEGER, delta INTEGER, void INTEGER, arrived INTEGER PRIMARY KEY)'

def grade(sql,task,seeds,observe=None,fixture=None):
    passed=0; error=None
    for seed in seeds:
        rows,expected=fixture(seed,task)
        db=sqlite3.connect(':memory:')
        try:
            db.execute(schema)
            db.executemany('INSERT INTO events VALUES(?,?,?,?,?,?,?,?)',rows)
            db.execute('PRAGMA query_only=ON')
            db.execute('PRAGMA temp_store=MEMORY')
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,100000)
            db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH,16000)
            allow={sqlite3.SQLITE_READ,sqlite3.SQLITE_SELECT,sqlite3.SQLITE_RECURSIVE}
            def authorize(action,a,b,*args):
                return 0 if action in allow or (action==sqlite3.SQLITE_FUNCTION and b in
                    'abs coalesce ifnull iif min max sum count row_number rank dense_rank lag lead first_value last_value floor mod nullif round'.split()) else 1
            db.set_authorizer(authorize)
            deadline=time.monotonic()+.2
            db.set_progress_handler(lambda:time.monotonic()>deadline,1000)
            result=db.execute(sql).fetchmany(len(expected)+1)
            if observe: observe(seed,expected,result)
            passed+=sorted(result)==expected
        except (sqlite3.Error,TypeError,ValueError) as e:
            error=str(e)
        finally: db.close()
    return dict(passed=passed,total=len(seeds),reward=passed/len(seeds),error=error)

prefix="""WITH RECURSIVE ranked AS (
 SELECT *,row_number() OVER(PARTITION BY merchant,wallet,id ORDER BY rev DESC,arrived DESC) AS r
 FROM events WHERE arrived<=40
), e AS (
 SELECT *,row_number() OVER(PARTITION BY merchant,wallet ORDER BY seq,id) AS n
 FROM ranked WHERE r=1 AND void=0
), walk(m,w,n,k,day,b,x) AS (
 SELECT DISTINCT merchant,wallet,0,'',-1,0,0 FROM e
 UNION ALL
 SELECT m,w,e.n,id,seq/10,{balance},{metric}
 FROM walk JOIN e ON e.merchant=m AND e.wallet=w AND e.n=walk.n+1
) SELECT m,w,k,b,x FROM walk WHERE n>0"""

def score(sql,t,seeds=range(8),source=None):
    stats=[]; fail=[]
    def observe(seed,expected,got):
        if len(got)>len(expected) or any(len(r)!=5 for r in got): raise ValueError('excess rows or invalid width')
        def f(i):
            def keyed(rows): return Counter((*r[:3],r[i]) for r in rows)
            n=len(got)+len(expected)
            return 2*sum((keyed(got)&keyed(expected)).values())/n if n else 1
        stats.append((f(3),f(4)))
        if Counter(got)!=Counter(expected): fail.append(seed)
    g=grade(sql,t,seeds,observe,source)
    valid=g['error'] is None
    a,b=map(mean,zip(*stats)) if valid else (0,0)
    return dict(exact=g['passed'] if valid else 0,valid=valid,error=g['error'],balance=a,second=b,
                reward=.5*g['reward']+.25*(a+b) if valid else 0,fail=fail[0] if fail else None)

def reward(text,record):
    try:
        fields=json.loads(text)
        if not isinstance(fields,dict) or set(fields)!={'balance','metric'}: return 0.
        for s in fields.values():
            if not isinstance(s,str) or not re.fullmatch(r'[\w\s+*/%<>=!(),.-]+',s) or re.search(r'--|/\*|\b(select|from|union)\b',s,re.I): return 0.
        sql=prefix.format(**fields)
        def frozen(i,t):
            raw,expected=record['fixtures'][i]
            return raw,list(map(tuple,expected))
        return score(sql,0,range(len(record['fixtures'])),source=frozen)['reward']
    except (ValueError,TypeError,KeyError,RecursionError): return 0.

def clean(text):
    return re.sub(r'^```(?:json)?\s*|\s*```$','',text.strip(),flags=re.I)

def oracle(rows,cfg):
    cap,floor,limit,strict,refund=cfg
    winners={}
    for r in sorted(rows,key=lambda a:(a[4],a[7])):
        if r[7]<=40: winners[r[0],r[1],r[3]]=r
    states={}; out=[]
    for m,w,s,k,rev,d,v,a in sorted(winners.values(),key=lambda r:(r[2],r[3])):
        if v: continue
        b,x,day=states.get((m,w),(0,0,-1))
        if day!=s//10: x=0
        if d>=0:
            b+=d
            if refund:x=max(0,x-d)
        else:
            amount=min(-d,cap-x,max(0,b-floor),limit or -d)
            if strict and amount != -d:amount=0
            b-=amount;x+=amount
        states[m,w]=(b,x,s//10)
        out.append((m,w,k,b,x))
    return sorted(out)

def answer(cfg):
    cap,floor,limit,strict,refund=cfg
    x='(CASE WHEN day=seq/10 THEN x ELSE 0 END)'
    available=f'min({cap}-{x},max(0,b-{floor})'+(f',{limit}' if limit else '')+')'
    debit=f'(CASE WHEN -delta<={available} THEN -delta ELSE 0 END)' if strict else f'min(-delta,{available})'
    credit=f'max(0,{x}-delta)' if refund else x
    return json.dumps(dict(balance=f'CASE WHEN delta<0 THEN b-{debit} ELSE b+delta END',metric=f'CASE WHEN delta<0 THEN {x}+{debit} ELSE {credit} END'))

def independent(rows,cfg):
    cap,f,l,strict,restore=cfg
    versions=defaultdict(list)
    for r in rows:
        if r[7]<=40: versions[r[0],r[1],r[3]].append(r)
    live=[max(v,key=lambda r:(r[4],r[7])) for v in versions.values()]
    result=[]
    for (m,w),events in groupby(sorted((r for r in live if not r[6]),key=lambda r:(r[0],r[1],r[2],r[3])),lambda r:r[:2]):
        balance=0
        remaining={}
        for _,_,s,k,_,d,_,_ in events:
            day=s//10
            left=remaining.get(day,cap)
            before=balance
            if d>=0:
                balance+=d
                if restore:left=min(cap,left+d)
            else:
                # Find feasible payments by enumeration, independent of min formula.
                for payment in ([-d,0] if strict else range(-d,-1,-1)):
                    if not payment or (payment<=left and (not l or payment<=l) and balance-payment>=f):
                        break
                left-=payment
                balance-=payment
                assert min(before,f)<=balance<=before and 0<=payment<=-d
                assert not strict or payment in (0,-d)
            assert 0<=left<=cap
            remaining[day]=left
            result.append((m,w,k,balance,cap-left))
    return sorted(result)

def fresh(c,t):
    fs=[]
    for i in range(256):
        rng=Random(900000+t*1000+i)
        cap,f,l,strict,restore=c
        rows=[]
        for k in range(40):
            d=rng.choice([0,1,-1,-cap,-cap-1,cap,cap+1,f,f-1,f+1,-l,-l-1,rng.randint(-140,140)])
            rows.append(('audit',1,k,str(k),1,d,0,k+1))
        fs.append((rows,oracle(rows,c)))
    r=dict(fixtures=fs)
    assert reward(answer(c),r)==1
    return r

def load_tasks():
    records = json.loads((ROOT / "tasks.json").read_text())
    return {s: {r["id"]: r for r in rows} for s, rows in records.items()}


data = load_tasks()


@lru_cache(None)
def audit(s,i):
    c=data[s][i]['cfg']
    rec=fresh(c,60600+i+(100 if s=='dev' else 0))
    for credit in [0,1,5,c[0]]:
        for d in [-1,-(c[2] or c[0]),1]:
            ds=[4*c[0],-(c[2] or c[0]),credit,d,-c[0],-1]
            rows=[('extra',1,j,str(k),1,v,0,k+1) for k,(j,v) in enumerate(zip([0,1,10,11,12,20],ds))]
            assert oracle(rows,c)==independent(rows,c)
            rec['fixtures'].append((rows,independent(rows,c)))
    assert reward(answer(c),rec)==1
    return rec

