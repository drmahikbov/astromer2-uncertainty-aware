"""Render a level set of the noisy-sine posterior. Requires NumPy, SciPy, Matplotlib.

Run from the original research repository. All three parameters vary together.
The shaded footprints project the level set onto the frequency–phase plane.
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import label
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT / "data/datasets/noisy_sine_forecasting/h7_std1_v20_n8192/sigma_009.npz"
with np.load(DATA) as dataset:
    obs = dataset["observations"][1823, :30, 0]
t = np.arange(len(obs)) * .1
variance = 18 / 19
level = .30

# Model A sin(2π f t + φ). The independent prior on frequency is a truncated
# N(1.5, 1), on amplitude U[0,2], and on phase U[-π,π), in radians.
# Evaluate log posterior up to an additive constant. Factor the sinusoid
# into Fourier coefficients to avoid a 30-dimensional temporary per pixel.
grid = np.linspace(0, 3, 6001)
omega = 2*np.pi*grid[:, None]*t
cs = [CubicSpline(grid, v) for v in (np.sin(omega) @ obs, np.cos(omega) @ obs,
                                      np.cos(2*omega).sum(1), np.sin(2*omega).sum(1))]


def coefficients(f, p):
    cross = cs[0](f)*np.cos(p) + cs[1](f)*np.sin(p)
    norm = .5*(len(obs) - cs[2](f)*np.cos(2*p) + cs[3](f)*np.sin(2*p))
    return cross, norm


def density(f, p, a):
    cross, norm = coefficients(f, p)
    return (a*cross - .5*a*a*norm)/variance - .5*(f - 1.5)**2


# Profile out amplitude analytically. Check the entire domain before
# cropping the display to the box containing the selected level set.
f = np.linspace(0, 3, 1801)[:, None]
p = np.linspace(-np.pi, np.pi, 721)
cross, norm = coefficients(f, p)
a = np.clip(cross / np.maximum(norm, 1e-12), 0, 2)
profile = density(f, p, a)
ij = np.unravel_index(profile.argmax(), profile.shape)
peak = minimize(lambda pt: -density(*pt), [f[ij[0], 0], p[ij[1]], a[ij]],
                bounds=[(0,3), (-np.pi,np.pi), (0,2)], tol=1e-11)
cut = -peak.fun + np.log(level)
regions, count = label(profile >= cut)
assert count == 4
for k in range(1,count+1):
    mask = regions == k
    ii, jj = np.where(mask)
    assert 1 < f[ii].min() and f[ii].max() < 2.75
    assert np.abs(p[jj]).max() < np.pi
    assert np.max(a[mask]) < 1 and np.max(density(f[ii,0],p[jj],1)) < cut
    i, j = np.unravel_index(np.where(mask,profile,-np.inf).argmax(), profile.shape)
    result = minimize(lambda pt: -density(*pt), [f[i,0], p[j], a[i,j]],
                      bounds=[(0,3), (-np.pi,np.pi), (0,2)], tol=1e-11)
    print("f, phase, A:", result.x.round(5), "relative height:", round(np.exp(-result.fun+peak.fun),4))

# Orthographic projection in slide pixels. The vertical axis is amplitude.
W, H = 530, 340
base = np.array([128.,286.])
X, Y, Z = np.array([376.,-21.]), np.array([-56.,-92.]), np.array([0.,-162.])


def xy(f, p, a=0):
    return base + (f-1)/1.75*X + (p+np.pi)/(2*np.pi)*Y + a*Z


def coordinates(u, v, r):
    # Parameterise the camera ray by phase fraction r (front to back).
    x = (u-base[0]-r*Y[0])/X[0]
    a = (v-base[1]-x*X[1]-r*Y[1])/Z[1]
    return 1+1.75*x, (2*r-1)*np.pi, a


def surface(scale):
    # At each pixel column and depth sample, the level set in amplitude
    # is a quadratic. Compute the two boundaries before rasterising.
    U = (np.arange(W*scale)+.5)/scale
    V = (np.arange(H*scale)+.5)/scale
    d = np.linspace(0,1,900)
    F, P, _ = coordinates(U, 0, d[:,None])
    b, c = coefficients(F, P)
    disc = b*b - 2*c*variance*(cut + .5*(F-1.5)**2)
    half = np.sqrt(np.maximum(0,disc))/c
    centre = base[1]+X[1]*(F-1)/1.75+Y[1]*d[:,None]+Z[1]*b/c
    valid = (b>0)&(disc>0)&(F>=1)&(F<=2.75)
    lo = np.where(valid,centre+Z[1]*half,H)
    hi = np.where(valid,centre-Z[1]*half,-1)
    first = np.full((len(V),len(U)),-1,dtype=int)
    for j in np.where(valid.any(0))[0]:
        ii = np.where(valid[:,j])[0]
        vv = np.where((V>=lo[ii,j].min()) & (V<=hi[ii,j].max()))[0]
        hit = (V[vv,None] >= lo[ii,j]) & (V[vv,None] <= hi[ii,j])
        first[vv,j] = np.where(hit.any(1),ii[hit.argmax(1)],-1)
    i,j = np.where(first>=0)
    front = d[first[i,j]-1]
    back = d[first[i,j]]
    for _ in range(12):
        mid = (front+back)/2
        inside = density(*coordinates(U[j], V[i], mid)) >= cut
        back[inside], front[~inside] = mid[inside], mid[~inside]
    f0,p0,a0 = coordinates(U[j],V[i],back)
    # Gradient in projected spatial coordinates, correcting for the unequal
    # axis scales. Light from the upper left, with a soft highlight.
    b, c = coefficients(f0,p0)
    e = 1e-5
    gf = (density(f0+e,p0,a0)-density(f0-e,p0,a0))/(2*e)
    gp = (density(f0,p0+e,a0)-density(f0,p0-e,a0))/(2*e)
    ga = (b - a0*c)/variance
    # Infer the orthogonal camera basis from projected axis lengths.
    oz = np.sqrt(-np.dot(X,Z)*np.dot(Y,Z)/np.dot(X,Y))
    proj = np.array([[*X, -np.dot(X,Z)/oz], [*Y, -np.dot(Y,Z)/oz], [*Z, oz]])
    normals = -np.array([gf*1.75,gp*(2*np.pi),ga]).T @ np.linalg.inv(proj.T)
    normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    light = np.array([-.40,-.52,.75])
    diffuse = np.clip(normals@light,0,1)
    halfway = light+[0,0,1]
    spec = np.clip(normals@(halfway/np.linalg.norm(halfway)),0,1)**18
    rim = (1-np.clip(normals[:,2],0,1))**3
    rgb = np.array(to_rgb("#074457")) + diffuse[:,None]**.85*np.array([.04,.39,.31])
    rgb += (.26*spec+.08*rim)[:,None]
    # Sparse meridians and parallels trace the curved surface.
    contours = np.minimum(np.abs(np.sin(np.pi*a0*8)),np.abs(np.sin(np.pi*f0*24)))
    rgb += .12*np.clip(1-6*contours,0,1)[:,None]
    image = np.zeros((len(V),len(U),4),dtype=np.uint8)
    image[i,j,:3] = np.clip(rgb*255,0,255)
    image[i,j,3] = 255
    return image


def plot(scale=4):
    ink, line, grid = '#123b58','#7192a2','#d4e2e7'
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                         'mathtext.fontset':'stix', 'text.color':ink})
    fig = plt.figure(figsize=(W/72,H/72),dpi=scale*72)
    ax = fig.add_axes([0,0,1,1], xlim=(0,W),ylim=(H,0))
    ax.axis('off')
    left, right = 1, 2.75
    near, far = -np.pi,np.pi
    def edge(start,end,front=False):
        ax.plot(*np.stack([xy(*start),xy(*end)]).T, lw=1.05 if front else .76,
                c=line if front else grid, solid_capstyle='round',zorder=2)
    def text(pos,value,size=15,rot=0,ha='center'):
        ax.text(*pos,value,fontsize=size,ha=ha,va='center',rotation=rot)
    floor = [xy(left,near),xy(right,near),xy(right,far),xy(left,far)]
    ax.add_patch(Polygon(floor,fc='#f1f7f8',ec='none'))
    for fx in [1,1.5,2,2.5,2.75]:
        edge((fx,near),(fx,far),fx==1)
        edge((fx,far),(fx,far,1),fx==1)
        if fx<right:
            text(xy(fx,near)+[6 if fx==1 else 1,14],f'{fx:g}')
    for amp in [0,.5,1]:
        edge((left,far,amp),(right,far,amp))
        edge((left,near,amp),(left,far,amp),amp==0)
        text(xy(left,far,amp)+[-9,-5 if amp==0 else 0],f'{amp:g}',ha='right')
    for ph,ph_label in zip([near,0,far],[r'$-\pi$','0',r'$\pi$']):
        edge((left,ph),(right,ph),ph==near)
        edge((left,ph),(left,ph,1))
        offset = {-np.pi:[-19,5],0:[-12,7],np.pi:[-8,14]}[ph]
        text(xy(left,ph)+offset,ph_label,16)
    # Orthogonal projection of the superlevel region, preserving topology.
    U = base[0]+(f-1)/1.75*X[0]+(p+np.pi)/(2*np.pi)*Y[0]
    V = base[1]+(f-1)/1.75*X[1]+(p+np.pi)/(2*np.pi)*Y[1]
    ax.contourf(U,V,profile,[cut,-peak.fun+1e-6],colors=['#007773'],alpha=.16,zorder=3)
    ax.contour(U,V,profile,[cut],colors=['#569d9d'],linewidths=.7,zorder=3)
    text([19,92],r'Amplitude $A$',17,90)
    text([318,315],r'Frequency $f$ (Hz)',17,3.2)
    text([61,264],r'Phase $\varphi$ (rad)',17,-58.7)
    ax.imshow(surface(scale),extent=(0,W,H,0),origin='upper',interpolation='none',zorder=4)
    fig.savefig(HERE/'modes3d.png',dpi=scale*72)
    plt.close(fig)


if __name__=='__main__':
    plot()
