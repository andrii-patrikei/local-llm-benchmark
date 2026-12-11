import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, plotly.graph_objects as go
from plotly.subplots import make_subplots
e=pd.read_csv("errors.csv"); s=pd.read_csv("speed.csv")
print(e.shape, s.shape, "y column:", "log10_abs_err", "bar column:", "ns_per_step")
fig=make_subplots(1,2,subplot_titles=("log10 |error| vs step","ns per step"))
for b,g in e.groupby("bits"):
    fig.add_trace(go.Scatter(x=g.step,y=g.log10_abs_err,name=f"{b} bits",customdata=np.full(len(g),b),
      hovertemplate="bits=%{customdata}<br>step=%{x}<br>log10|err|=%{y:.2f}<extra></extra>"),1,1)
fig.add_trace(go.Bar(x=[f"{b} bits" for b in s.bits],y=s.ns_per_step,name="ns/step",
  hovertemplate="%{x}: %{y:.2f} ns/step<extra></extra>"),1,2)
fig.update_yaxes(type="log",row=1,col=2); fig.update_xaxes(title="step",row=1,col=1)
fig.write_html("precision.html",include_plotlyjs=True)
f,ax=plt.subplots(1,2,figsize=(6,3.1),dpi=100)
for b,g in e.groupby("bits"): ax[0].plot(g.step,g.log10_abs_err,label=f"{b} bits",lw=1)
ax[0].axhline(-6,color="gray",ls=":",lw=0.8); ax[0].set(xlabel="step",ylabel="log10 |error|",title="Error vs step")
ax[0].legend(fontsize=7,loc="upper left",bbox_to_anchor=(0,-0.32),ncol=3)
ax[1].bar([str(b) for b in s.bits],s.ns_per_step,color=["C0","C1","C2"]); ax[1].set_yscale("log")
ax[1].set(xlabel="bits",ylabel="ns / step",title="Speed")
f.tight_layout(); f.savefig("precision.png"); print("saved")
