import csv, math, json
from collections import Counter
rows=list(csv.reader(open('movement.csv')))[1:]
children=sorted({r[0] for r in rows}); idx={c:i for i,c in enumerate(children)}
def ms(vals):
    m=sum(vals)/len(vals); return m, math.sqrt(sum((v-m)**2 for v in vals)/(len(vals)-1))
def predict(train, test):
    # train: list of (task, vector)
    cents={}
    for t in sorted({t for t,_ in train}):
        vs=[v for tt,v in train if tt==t]
        cents[t]=[sum(v[j] for v in vs)/len(vs) for j in range(27)]
    out=[]
    for x in test:
        best=None; bd=None
        for t in sorted(cents):
            d=math.sqrt(sum((x[j]-cents[t][j])**2 for j in range(27)))
            if bd is None or d<bd: bd,best=d,t
        out.append(best)
    return out
rc=ro=0; pairs=Counter(); per_c={}
for fold in range(9):
    train=[r for r in rows if idx[r[0]]%9!=fold]; test=[r for r in rows if idx[r[0]]%9==fold]
    mss=[ms([float(r[2+j]) for r in train]) for j in range(27)]
    tr=[(r[1],[(float(r[2+j])-mss[j][0])/mss[j][1] for j in range(27)]) for r in train]
    te=[[(float(r[2+j])-mss[j][0])/mss[j][1] for j in range(27)] for r in test]
    pc=predict(tr, te)
    # own: scale each recording by its child's 8
    def own_vec(r):
        vals=[rr for rr in rows if rr[0]==r[0]]
        out=[]
        for j in range(27):
            m,s=ms([float(rr[2+j]) for rr in vals])
            out.append(0.0 if s==0 else (float(r[2+j])-m)/s)
        return out
    tro=[(r[1], own_vec(r)) for r in train]
    teo=[own_vec(r) for r in test]
    po=predict(tro, teo)
    for r,p in zip(test,pc):
        if p==r[1]: rc+=1
        else: pairs[tuple(sorted((int(r[1]), int(p))))]+=1
    for r,p in zip(test,po):
        if p==r[1]: ro+=1
    for r,pc_,po_ in zip(test,pc,po):
        a,b=per_c.get(r[0],(0,0)); per_c[r[0]]=(a+(pc_==r[1]), b+(po_==r[1]))
print('rc',rc,'ro',ro)
print('better',sum(1 for a,b in per_c.values() if b>a),'worse',sum(1 for a,b in per_c.values() if b<a))
print('pairs',pairs, 'best',sorted(pairs.items(),key=lambda kv:(-kv[1],kv[0]))[0])
