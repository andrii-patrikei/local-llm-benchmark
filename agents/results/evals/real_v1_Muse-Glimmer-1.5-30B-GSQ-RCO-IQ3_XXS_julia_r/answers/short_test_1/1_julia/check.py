import csv, itertools, json, math
rows=list(csv.reader(open('movement.csv')))[1:]
children=sorted(set(r[0] for r in rows))
data={}
for name in children:
    data[name]=[([float(x) for x in r[2:]], int(r[1])) for r in rows if r[0]==name]
def scale(X):
    m=len(X); p=len(X[0])
    means=[sum(x[j] for x in X)/m for j in range(p)]
    stds=[math.sqrt(sum((x[j]-means[j])**2 for x in X)/(m-1)) if m>1 else 0.0 for j in range(p)]
    return [[0.0 if stds[j]==0 else (x[j]-means[j])/stds[j] for j in range(p)] for x in X]
def proto(scaled,tasks):
    p=len(scaled[0]); sums=[[0.0]*p for _ in range(7)]; cnt=[0]*7
    for s,t in zip(scaled,tasks):
        cnt[t-1]+=1
        for j in range(p): sums[t-1][j]+=s[j]
    return [[sums[t][j]/cnt[t] if cnt[t] else 0.0 for j in range(p)] for t in range(7)]
def classify(y,pr):
    best=1; bd=None
    for t,pp in enumerate(pr,1):
        d=sum((y[j]-pp[j])**2 for j in range(len(y)))
        if bd is None or d<bd: bd=d; best=t
    return best
fold={n:i%9 for i,n in enumerate(children)}
common_correct=0
for f in range(9):
    tr=[n for n in children if fold[n]!=f]; te=[n for n in children if fold[n]==f]
    Xtr=[]; ttr=[]
    for n in tr:
        for X,t in data[n]: Xtr.append(X); ttr.append(t)
    m=len(Xtr); p=len(Xtr[0])
    means=[sum(x[j] for x in Xtr)/m for j in range(p)]
    stds=[math.sqrt(sum((x[j]-means[j])**2 for x in Xtr)/(m-1)) for j in range(p)]
    scaled=[[0.0 if stds[j]==0 else (x[j]-means[j])/stds[j] for j in range(p)] for x in Xtr]
    pr=proto(scaled,ttr)
    for n in te:
        for X,t in data[n]:
            y=[0.0 if stds[j]==0 else (X[j]-means[j])/stds[j] for j in range(p)]
            if classify(y,pr)==t: common_correct+=1
print("common", common_correct, common_correct/432)
correct={k:0 for k in range(2,9)}; total={k:0 for k in range(2,9)}
for f in range(9):
    tr=[n for n in children if fold[n]!=f]; te=[n for n in children if fold[n]==f]
    scaled=[]; tasks=[]
    for n in tr:
        scaled+=scale([X for X,t in data[n]]); tasks+=[t for X,t in data[n]]
    pr=proto(scaled,tasks)
    for n in te:
        for k in range(2,9):
            for comb in itertools.combinations(range(8),k):
                sc=scale([data[n][i][0] for i in comb])
                for pos,i in enumerate(comb):
                    total[k]+=1
                    if classify(sc[pos],pr)==data[n][i][1]: correct[k]+=1
shares=[correct[k]/total[k] for k in range(2,9)]
print(shares)
print("right3", correct[3], total[3])
print("enough", next(k for k in range(2,9) if all(shares[j-2]>common_correct/432 for j in range(k,9))))
print(json.load(open('results.json')))
