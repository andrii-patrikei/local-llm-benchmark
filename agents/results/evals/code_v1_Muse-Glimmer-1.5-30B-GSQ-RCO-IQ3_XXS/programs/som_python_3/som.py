import csv, json, math
import numpy as np

def read_iris():
    rows=[]
    with open('iris.csv', newline='') as f:
        r=csv.DictReader(f)
        for row in r:
            rows.append(([float(row['Sepal.Length']), float(row['Sepal.Width']),
                         float(row['Petal.Length']), float(row['Petal.Width']),
                         row['Species']]))
    return rows

def read_indices(path):
    vals=[]
    with open(path, newline='') as f:
        r=csv.DictReader(f)
        for row in r:
            vals.append(int(row['flower']))
    return vals

def zscore(data):
    n=len(data)
    means=[sum(data[i][j] for i in range(n))/n for j in range(4)]
    stds=[]
    for j in range(4):
        var=sum((data[i][j]-means[j])**2 for i in range(n))/n
        stds.append(math.sqrt(var))
    z=[[ (data[i][j]-means[j])/stds[j] for j in range(4)] for i in range(n)]
    return z

def train_simple(z, start, order):
    rows=[k//5 for k in range(40)]
    cols=[k%5 for k in range(40)]
    w=[[z[start[k]][j] for j in range(4)] for k in range(40)]
    for t in range(10000):
        x=z[order[t]]
        # best node
        best=0; best_d=None
        for k in range(40):
            d=0.0
            for j in range(4):
                diff=x[j]-w[k][j]; d+=diff*diff
            if best_d is None or d < best_d:
                best_d=d; best=k
        alpha=0.5 * (0.01/0.5)**(t/9999)
        sigma=3.0 * (0.5/3.0)**(t/9999)
        denom=2.0*sigma*sigma
        rb=rows[best]; cb=cols[best]
        for k in range(40):
            dr=rows[k]-rb; dc=cols[k]-cb
            d2=dr*dr+dc*dc
            factor=alpha*math.exp(-d2/denom)
            for j in range(4):
                w[k][j] += factor*(x[j]-w[k][j])
    return w

def train_fast(z, start, order):
    X=np.array(z, dtype=np.float64)
    W=np.array([X[start[k]] for k in range(40)], dtype=np.float64)
    rows=np.array([k//5 for k in range(40)], dtype=np.float64)
    cols=np.array([k%5 for k in range(40)], dtype=np.float64)
    order_arr=np.array(order, dtype=int)
    for t in range(10000):
        x=X[order_arr[t]]
        diffs=W-x  # 40x4
        dists=np.sum(diffs*diffs, axis=1)
        best=int(np.argmin(dists))  # first = lowest on tie
        alpha=0.5 * (0.01/0.5)**(t/9999)
        sigma=3.0 * (0.5/3.0)**(t/9999)
        d2=(rows-rows[best])**2 + (cols-cols[best])**2
        factors=alpha*np.exp(-d2/(2.0*sigma*sigma))  # shape 40
        W = W + factors[:, None] * (x - W)
    return W

def main():
    data=read_iris()
    z=zscore(data)
    species=[d[4] for d in data]
    start=read_indices('start.csv')
    order=read_indices('order.csv')
    assert len(start)==40 and len(order)==10000 and len(z)==150

    w_simple=train_simple(z, start, order)
    w_fast=train_fast(z, start, order)

    max_diff=0.0
    for k in range(40):
        for j in range(4):
            d=abs(w_simple[k][j]-float(w_fast[k][j]))
            if d>max_diff: max_diff=d

    # Use fast weights for metrics / outputs
    W=np.array(w_fast, dtype=np.float64)
    X=np.array(z, dtype=np.float64)
    rows=np.array([k//5 for k in range(40)])
    cols=np.array([k%5 for k in range(40)])

    best_nodes=[]
    qe_sum=0.0
    te_count=0
    for i in range(150):
        dists=np.sqrt(np.sum((W-X[i])**2, axis=1))
        order_idx=np.argsort(dists, kind='stable')  # stable preserves lower node on tie
        b=int(order_idx[0]); second=int(order_idx[1])
        best_nodes.append(b)
        qe_sum+=float(dists[b])
        if abs(int(rows[b])-int(rows[second]))>1 or abs(int(cols[b])-int(cols[second]))>1:
            te_count+=1
    qe=qe_sum/150.0
    te=te_count/150.0
    nodes_used=len(set(best_nodes))

    # purity: sum over nodes of max species count /150
    purity_num=0
    for k in range(40):
        counts={}
        for i,b in enumerate(best_nodes):
            if b==k:
                counts[species[i]]=counts.get(species[i],0)+1
        if counts:
            purity_num+=max(counts.values())
    purity=purity_num/150.0

    with open('weights.csv','w',newline='') as f:
        wcsv=csv.writer(f)
        wcsv.writerow(['node','row','col','w1','w2','w3','w4'])
        for k in range(40):
            wcsv.writerow([k, k//5, k%5] + [format(float(W[k][j]), '.17g') for j in range(4)])

    with open('nodes.csv','w',newline='') as f:
        wcsv=csv.writer(f)
        wcsv.writerow(['flower','node'])
        for i,b in enumerate(best_nodes):
            wcsv.writerow([i,b])

    with open('results.json','w') as f:
        json.dump({"qe": qe, "te": te, "nodes_used": nodes_used,
                   "purity": purity, "max_diff": max_diff}, f, indent=2)

    print(f"qe={qe} te={te} nodes_used={nodes_used} purity={purity} max_diff={max_diff}")

if __name__=='__main__':
    main()
