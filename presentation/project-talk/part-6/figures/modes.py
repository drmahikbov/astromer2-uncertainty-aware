"""Compute the 1D and 2D posterior panels for the same test observation as modes3d.py."""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3]/"data/datasets/noisy_sine_forecasting/h7_std1_v20_n8192/sigma_009.npz"
with np.load(DATA) as w:
    obs = w["observations"][1823, :30, 0]
t = .1 * np.arange(len(obs))
freq = np.linspace(0, 3, 12001)
S = np.sin(2*np.pi*freq[:, None]*t)
y_dot_s = S @ obs
s_squared = (S*S).sum(axis=1)


def log_density(a):
    # Independent truncated-normal frequency and (for 2D) uniform amplitude.
    return (a*y_dot_s-.5*a*a*s_squared)/(18/19) - .5*(freq-1.5)**2


p = np.exp(log_density(1.))
p /= (p.sum() - (p[0]+p[-1])/2) * (freq[1]-freq[0])
peaks = np.flatnonzero((p[1:-1]>p[:-2]) & (p[1:-1]>p[2:])) + 1
modes = np.sort(peaks[np.argsort(p[peaks])[-3:]])
payload = dict(observed=obs.round(7).tolist(), density=p[::16].round(7).tolist(),
               peaks=[[float(freq[i]),float(p[i])] for i in modes])
(HERE/"modes.json").write_text(json.dumps(payload,indent=2)+"\n")

amplitudes = np.linspace(0, 2, 501)
logpdf = log_density(amplitudes[:,None])[:,::8]
relative = np.exp(logpdf-logpdf.max())
ink = "#123b58"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                     "mathtext.fontset":"stix","text.color":ink,"axes.labelcolor":ink,
                     "axes.edgecolor":"#95aaba","xtick.color":ink,"ytick.color":ink})
fig=plt.figure(figsize=(816/72,268/72), dpi=72)
ax=fig.add_axes([.085,.223,.763,.741])
cmap=LinearSegmentedColormap.from_list("mass",['#f7fafb','#d0ede8','#74caba','#188e89','#045868','#112f49'])
im=ax.imshow(relative,origin="lower",extent=(0,3,0,2),interpolation="bilinear",aspect="auto",
             vmin=0,vmax=1,cmap=cmap)
ax.contour(freq[::8],amplitudes,relative,levels=[.3,.6,.9],colors=['#2a8685','white','white'],
           linewidths=[1.15,1.15,1.15])
ax.axhline(1.,color="#b64d12",linewidth=1.6,linestyle=(0,(5,4)))
ax.text(.06,1.057,"Fixed amplitude",color="#a34112",fontsize=15,va="bottom")
ax.set(xlim=(0,3),ylim=(0,2))
ax.set_xticks(np.arange(0,3.01,.5),['0','0.5','1','1.5','2','2.5','3'])
ax.set_yticks(np.arange(0,2.01,.5),['0','0.5','1','1.5','2'])
ax.set_xlabel('Frequency $f$ (Hz)',fontsize=18)
ax.set_ylabel('Amplitude $A$',fontsize=18)
ax.tick_params(labelsize=16,length=4,pad=5)
cb = fig.colorbar(im,cax=fig.add_axes([.874,.223,.022,.741]))
cb.set_ticks([0,.25,.5,.75,1],labels=['0','0.25','0.5','0.75','1'])
cb.ax.tick_params(labelsize=15,length=3)
cb.set_label('Relative density',fontsize=17,labelpad=7)
fig.savefig(HERE/'modes2d.png',dpi=216)
plt.close(fig)
