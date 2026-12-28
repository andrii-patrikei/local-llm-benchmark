import csv, math
rows=list(csv.reader(open('movement.csv')))[1:]
recs=[(r[0], int(r[1]), [float(x) for x in r[2:]]) for r in rows]
from collections import defaultdict
by=defaultdict(list)
for i,r in enumerate(recs): by[r[0]].append(i)
scaled=[[0.0]*27 for _ in recs]
for ch,idx in by.items():
    for f in range(27):
        vals=[recs[i][2][f] for i in idx]
        m=sum(vals)/len(vals)
        sd=math.sqrt(sum((v-m)**2 for v in vals)/(len(vals)-1)) if len(vals)>1 else 0
        for i in idx: scaled[i][f]=0.0 if sd==0 else (recs[i][2][f]-m)/sd
def recs_of(names):
    v=[]
    for n in names: v+=by[n]
    return v
def eval_(train,test,chosen):
    cent={}
    for id in train:
        t=recs[id][1]
        cent.setdefault(t,[0.0]*len(chosen))
        for k,f in enumerate(chosen): cent[t][k]+=scaled[id][f]
    for t in cent:
        cnt=sum(1 for id in train if recs[id][1]==t)
        cent[t]=[x/cnt for x in cent[t]]
    correct=0
    for id in test:
        best=None; bestd=None
        for t in sorted(cent):
            d=sum((scaled[id][f]-cent[t][k])**2 for k,f in enumerate(chosen))
            if bestd is None or d<bestd: bestd=d; best=t
        if best==recs[id][1]: correct+=1
    return correct
def greedy(group):
    parts=[[group[j] for j in range(len(group)) if j%8==p] for p in range(8)]
    trains=[recs_of([n for q in range(8) if q!=p for n in parts[q]]) for p in range(8)]
    tests=[recs_of(parts[p]) for p in range(8)]
    chosen=[]
    for _ in range(5):
        best=-1; bests=-1
        for f in range(27):
            if f in chosen: continue
            s=sum(eval_(trains[p],tests[p],chosen+[f]) for p in range(8))
            if s>bests: bests=s; best=f
        chosen.append(best)
    return chosen
allc=sorted(by)
fa=greedy(allc); print("all",fa)
rh=rc=0; folds=[]
for fold in range(9):
    train=[allc[i] for i in range(54) if i%9!=fold]; test=[allc[i] for i in range(54) if i%9==fold]
    ff=greedy(sorted(train)); folds.append(set(ff))
    rh+=eval_(recs_of(train),recs_of(test),ff)
    rc+=eval_(recs_of(train),recs_of(test),fa)
    print(fold, ff)
print("honest",rh,"conv",rc,"always",len(set.intersection(*folds)))
