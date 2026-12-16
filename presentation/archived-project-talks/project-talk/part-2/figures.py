"""Regenerate the numerical plots for the ASTROMER section with numpy and matplotlib.
Run from this directory. The validation comparison is a separate Notebook 11 output.
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

folder=Path('public/figures/astromer')
folder.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'part2','font.family':['Inter','sans-serif'],'font.size':12,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'axes.edgecolor':'#98afbe',
 'xtick.color':'#415e72','ytick.color':'#415e72','axes.labelcolor':'#18384c','lines.solid_capstyle':'round'})
ink,teal,warm,grid='#123b58','#007776','#b74817','#d8e2e8'
def finish(fig, name):
    fig.savefig(folder/(name+'.svg'),transparent=True,metadata={'Date':None})
    plt.close(fig)
def setup(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.yaxis.grid(True,color=grid,lw=.7)
layers=['Initial']+['Block '+str(n) for n in range(1,7)]
t,y,sigma=np.loadtxt('data/curve.csv',skiprows=1,delimiter=',').T
fig,ax=plt.subplots(figsize=(9,2.43))
fig.subplots_adjust(left=.081,right=.981,bottom=.245,top=.91)
setup(ax)
ax.set_xlim(-1,101)
ax.set_ylim(-3.15,3.2)
ax.set_xticks(np.arange(0,101,10))
ax.set_yticks([-2,0,2])
ax.set_xlabel('Time',labelpad=3)
ax.set_ylabel('Magnitude',labelpad=5)
ax.scatter(t,y,c=teal,s=14,edgecolors='none')
i=99
ax.scatter(t[i],y[i],s=72,c=warm,edgecolors='white',linewidths=1.2,zorder=4)
ax.annotate('Point 100',xy=(t[i],y[i]),xytext=(t[i]+3.7,3.34),color=warm,
            fontsize=12,weight='bold',ha='left',va='center',annotation_clip=False,
            arrowprops={'arrowstyle':'-','lw':1.2,'color':warm,'shrinkA':3,'shrinkB':6})
finish(fig,'light-curve')
# Show the first eight coordinates in their saved order. The pooling step uses all 256.
H=np.loadtxt('data/pooled.csv',delimiter=',',skiprows=1)[:,:8]
fig,ax=plt.subplots(figsize=(9,2.62))
fig.subplots_adjust(left=.115,right=.985,bottom=.15,top=.87)
col=LinearSegmentedColormap.from_list('values',[warm,'#f9fbfc',teal])
assert np.max(np.abs(H))<=1.6
ax.pcolormesh(np.arange(9),np.arange(8),H,cmap=col,vmin=-1.6,vmax=1.6,
              edgecolor='white',linewidth=1.8,rasterized=False)
ax.set_ylim(7,0)
ax.tick_params(length=0,pad=5)
ax.set_xticks(np.arange(8)+.5,labels=[str(i) for i in range(1,9)])
ax.xaxis.tick_top()
ax.set_yticks(np.arange(7)+.5,labels=layers)
for spine in ax.spines.values():spine.set_visible(False)
for (j,k),v in np.ndenumerate(H):
    ax.text(k+.5,j+.5,format(v,'.2f').replace('-', '−') if abs(v)>=.005 else '0.00',
            ha='center',va='center',fontsize=11,color='white' if abs(v)>1.01 else ink)
fig.text(.55,.025,'Feature number',ha='center',color=ink,fontsize=11)
finish(fig,'pooled-features')
w=np.loadtxt('data/weights.csv',delimiter=',',skiprows=1)[:,1]
fig,ax=plt.subplots(figsize=(9,2.42))
fig.subplots_adjust(left=.082,right=.985,bottom=.176,top=.95)
setup(ax)
ax.set_ylim(0,.28)
ax.set_xlim(-.54,6.54)
ax.set_yticks([0,.10,.20])
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.,decimals=0))
ax.set_xticks(np.arange(7),labels=layers)
ax.spines['left'].set_visible(False)
colors=[teal if i in (3,4) else '#7995aa' for i in range(7)]
ax.bar(np.arange(7),w,color=colors,width=.67)
for i,v in enumerate(w):
    ax.text(i,v+.009,f'{v:.2%}',ha='center',va='bottom',fontsize=11.75,
        fontweight='bold' if i in (3,4) else 'normal',color=teal if i in (3,4) else ink,
            bbox=dict(facecolor='white',edgecolor='none',pad=.25))
finish(fig,'weights')
# A teaching example, deliberately independent of the fitted model.
fig,ax=plt.subplots(figsize=(3.75,3.05))
fig.subplots_adjust(left=.17,right=.97,bottom=.195,top=.97)
setup(ax)
ax.xaxis.grid(True,color=grid,lw=.75)
ax.set_aspect('equal')
ax.set_xlim(-2.15,2.15)
ax.set_ylim(-1.75,1.75)
ax.set_xticks([-2,-1,0,1,2])
ax.set_yticks([-1,0,1])
ax.set_xlabel('Sine coefficient a',labelpad=3)
ax.set_ylabel('Cosine coefficient c',labelpad=5)
U=np.linspace(0,2*np.pi,256)
mu=np.array([.12,.06])
L=np.array([[.76,0],[.36,.43]])
for prob in [.90,.50]:
    xy=mu[:,None]+np.sqrt(-2*np.log(1-prob))*L@np.stack([np.cos(U),np.sin(U)])
    ax.fill(*xy,color=teal,alpha=.09 if prob==.9 else .2,lw=0)
    ax.plot(*xy,color=teal,lw=1.7)
ax.scatter(*mu,s=28,color=ink,zorder=4)
ax.annotate('Mean',xy=mu,xytext=(-1.53,1.10),ha='left',fontsize=12,color=ink,
            arrowprops={'arrowstyle':'-','color':ink,'shrinkB':5})
ax.annotate('90%',xy=(.51,-.65),xytext=(1.06,-1.12),ha='left',fontsize=11,color=teal,
            arrowprops={'arrowstyle':'-','color':teal,'shrinkB':2})
ax.annotate('50%',xy=(.91,.29),xytext=(1.53,-.02),ha='left',fontsize=11,color=ink,
            arrowprops={'arrowstyle':'-','color':ink,'shrinkB':2})
finish(fig,'gaussian')
