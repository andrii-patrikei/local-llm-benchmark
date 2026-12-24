import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def load_weights():
    W=np.zeros((40,4))
    with open('weights.csv', newline='') as f:
        for row in csv.DictReader(f):
            k=int(row['node']); W[k]=[float(row['w1']),float(row['w2']),float(row['w3']),float(row['w4'])]
    return W

def load_nodes():
    nodes=np.zeros(150, dtype=int)
    with open('nodes.csv', newline='') as f:
        for row in csv.DictReader(f):
            nodes[int(row['flower'])]=int(row['node'])
    return nodes

def load_species():
    species=[]
    with open('iris.csv', newline='') as f:
        for row in csv.DictReader(f):
            species.append(row['Species'])
    return species

def main():
    W=load_weights(); nodes=load_nodes(); species=load_species()
    rows=np.array([k//5 for k in range(40)]); cols=np.array([k%5 for k in range(40)])
    # grid 8 rows x 5 cols, grid[r,c]=node r*5+c
    Wgrid=W.reshape(8,5,4)

    # U-matrix: mean Euclidean distance to up/down/left/right neighbours
    U=np.zeros((8,5))
    for r in range(8):
        for c in range(5):
            dists=[]
            for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                rr,cc=r+dr,c+dc
                if 0<=rr<8 and 0<=cc<5:
                    dists.append(np.linalg.norm(Wgrid[r,c]-Wgrid[rr,cc]))
            U[r,c]=np.mean(dists) if dists else 0.0

    petal=np.array([[Wgrid[r,c,2] for c in range(5)] for r in range(8)])  # w3 = Petal.Length

    style={'setosa': ('o','tab:blue'), 'versicolor': ('s','tab:orange'), 'virginica': ('^','tab:green')}

    fig, axes=plt.subplots(1,3, figsize=(12,5), dpi=100)
    # leave room for legend outside scatter panel (right side of figure handled by subplots_adjust)
    fig.subplots_adjust(left=0.07, right=0.90, top=0.88, bottom=0.24, wspace=0.35)

    # 1 U-matrix
    ax=axes[0]
    im=ax.imshow(U, origin='upper', aspect='equal')
    ax.set_title('U-matrix')
    ax.set_xlabel('col'); ax.set_ylabel('row')
    ax.set_xticks(range(5)); ax.set_yticks(range(8))
    ax.set_xlim(-0.5,4.5); ax.set_ylim(7.5,-0.5)
    fig.colorbar(im, ax=ax, pad=0.12)

    # 2 scatter
    ax=axes[1]
    ax.set_title('Flowers on map')
    ax.set_xlabel('col'); ax.set_ylabel('row')
    ax.set_xticks(range(5)); ax.set_yticks(range(8))
    ax.set_xlim(-0.5,4.5); ax.set_ylim(7.5,-0.5)
    ax.grid(True, color='lightgray', linewidth=0.5)
    # deterministic distinct offsets within cell: 5x5 grid spacing 0.16
    offsets=[(dx,dy) for dy in (-0.32,-0.16,0.0,0.16,0.32) for dx in (-0.32,-0.16,0.0,0.16,0.32)]
    counters={}
    for i in range(150):
        k=int(nodes[i]); idx=counters.get(k,0); counters[k]=idx+1
        dx,dy=offsets[idx % len(offsets)]
        marker,color=style[species[i]]
        ax.scatter(cols[k]+dx, rows[k]+dy, marker=marker, color=color, s=45, edgecolors='black', linewidths=0.4, zorder=3)
    # legend outside data, in reserved right space
    handles=[]
    for sp in ['setosa','versicolor','virginica']:
        marker,color=style[sp]
        handles.append(plt.Line2D([], [], marker=marker, color=color, markerfacecolor=color,
                                  markeredgecolor='black', markersize=9, label=sp))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5,-0.18), title='Species', frameon=True, ncol=3)

    # 3 component plane
    ax=axes[2]
    im=ax.imshow(petal, origin='upper', aspect='equal')
    ax.set_title('Petal length (w3)')
    ax.set_xlabel('col'); ax.set_ylabel('row')
    ax.set_xticks(range(5)); ax.set_yticks(range(8))
    ax.set_xlim(-0.5,4.5); ax.set_ylim(7.5,-0.5)
    fig.colorbar(im, ax=ax, pad=0.12)

    fig.savefig('map.png')
    print('wrote map.png')

if __name__=='__main__':
    main()
