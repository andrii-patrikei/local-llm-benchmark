import numpy as np, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
err=pd.read_csv("errors.csv"); sp=pd.read_csv("speed.csv"); acc=pd.read_csv("accuracy.csv")
print(err.columns.tolist(), err.shape, err.groupby('bits').size().to_dict())
err['y']=err.log10_abs_err.replace(-np.inf,np.nan)
col={53:'#1f77b4',128:'#d95f02',256:'#1b9e77'}
fig=make_subplots(rows=1,cols=2,subplot_titles=("log10 |error| vs step","ns per step (log scale)"))
for b,g in err.groupby('bits'):
    fig.add_trace(go.Scatter(x=g.step,y=g.y,mode='lines',name=f"{b} bits",line=dict(color=col[b]),
        customdata=np.full(len(g),b),hovertemplate="bits=%{customdata}<br>step=%{x}<br>log10 err=%{y:.3f}<extra></extra>"),row=1,col=1)
fig.add_hline(y=-6,line_dash="dot",row=1,col=1)
fig.add_trace(go.Bar(x=[f"{b} bits" for b in sp.bits],y=sp.ns_per_step,marker_color=[col[b] for b in sp.bits],
    customdata=sp.bits,hovertemplate="bits=%{customdata}<br>%{y:.2f} ns/step<extra></extra>",showlegend=False),row=1,col=2)
fig.update_yaxes(type="log",row=1,col=2,title_text="ns/step"); fig.update_xaxes(title_text="step",row=1,col=1)
fig.update_yaxes(title_text="log10 |x - ref|",row=1,col=1)
fig.write_html("precision.html",include_plotlyjs=True)
fig2,ax=plt.subplots(1,2,figsize=(6,3.2),dpi=100)
for b,g in err.groupby('bits'): ax[0].plot(g.step,g.y,color=col[b],lw=1,label=f"{b} bits")
ax[0].axhline(-6,ls=':',c='k',lw=.8); ax[0].set_xlabel("step"); ax[0].set_ylabel("log10 |error|"); ax[0].set_title("Error vs step",fontsize=9)
ax[0].legend(fontsize=6,loc='lower right')
bars=ax[1].bar([str(b) for b in sp.bits],sp.ns_per_step,color=[col[b] for b in sp.bits]); ax[1].set_yscale('log')
for r,v in zip(bars,sp.ns_per_step): ax[1].text(r.get_x()+r.get_width()/2,v*1.1,f"{v:.1f}",ha='center',fontsize=7)
ax[1].set_ylim(1,400); ax[1].set_xlabel("bits"); ax[1].set_ylabel("ns/step"); ax[1].set_title("Speed",fontsize=9)
fig2.tight_layout(); fig2.savefig("precision.png"); print(acc)
