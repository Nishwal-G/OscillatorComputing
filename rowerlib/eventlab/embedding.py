"""PCA and diffusion coordinates; fit even repeats, project odd repeats."""
import json,csv
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

def diffusion_fit(x):
    d=cdist(x,x,'sqeuclidean');positive=d[d>0]
    if not len(positive):raise ValueError('Identical training samples')
    eps=float(np.median(positive));k=np.exp(-d/eps);q=k.sum(1)
    ka=k/q[:,None]/q[None,:];degree=ka.sum(1)
    symmetric=ka/np.sqrt(degree[:,None]*degree[None,:])
    values,vectors=np.linalg.eigh(symmetric);idx=np.argsort(values)[::-1][1:4]
    lam=values[idx];psi=vectors[:,idx]/np.sqrt(degree[:,None])
    return eps,q,lam,psi

def diffusion_project(x,landmarks,eps,q,psi):
    # Nyström at diffusion time one: P(new,landmarks) psi = lambda psi(new).
    k=np.exp(-cdist(x,landmarks,'sqeuclidean')/eps)/q[None,:]
    total=k.sum(1)
    if np.any(total<=0):raise ValueError('Projection outside numerical kernel support')
    return (k/total[:,None])@psi

def embed(a):
    out=Path(a.out);manifest=json.loads((out/'plan.json').read_text());xs=[];meta=[];fit_allowed=[]
    if a.landmarks<5 or a.samples_per_run<3:raise ValueError('Use at least 5 landmarks and 3 samples/run')
    for job in manifest['jobs']:
        if not job.endswith('_cycles'):continue
        folder=out/'runs'/job
        if not (folder/'complete.json').exists():continue
        task=json.loads((out/'tasks'/(job+'.json')).read_text());z=np.load(folder/'event_phases.npz')
        lag=z['phase']-z['clock'][:,None];good=np.flatnonzero(np.all(np.isfinite(lag),axis=1))
        if not len(good):continue
        idx=good[np.linspace(0,len(good)-1,min(a.samples_per_run,len(good))).astype(int)]
        features=np.concatenate([np.cos(lag[idx]),np.sin(lag[idx])],axis=1);xs.extend(features)
        for t in z['time'][idx]:
            meta.append((job,task['cell'],task['repeat'],float(t),task['repeat']%2==0))
            fit_allowed.append(a.fit=='all' or any(block['stop']-task['protocol']['cycles']['window']<=t<block['stop'] for block in task['blocks']))
    x=np.array(xs);train=np.array([m[-1] for m in meta],dtype=bool)
    if not len(x) or not train.any() or train.all():raise ValueError('Need completed even and odd cycle repeats')
    rng=np.random.default_rng(a.seed);choices=np.flatnonzero(train & np.array(fit_allowed,dtype=bool))
    if len(choices)<5:raise ValueError('Too few basis samples; increase samples-per-run or use --fit all')
    idx=rng.choice(choices,min(a.landmarks,len(choices)),replace=False);land=x[idx]
    centre=land.mean(0);_,singular,vt=np.linalg.svd(land-centre,full_matrices=False);pca=(x-centre)@vt[:3].T
    eps,q,lam,psi=diffusion_fit(land);coords=diffusion_project(x,land,eps,q,psi)
    dest=out/'embedding';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'basis.npz',landmarks=land,landmark_indices=idx,pca_centre=centre,pca_axes=vt[:3],epsilon=eps,q=q,eigenvalues=lam,eigenfunctions=psi)
    with (dest/'coordinates.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['job','cell','repeat','time','training_repeat','PC1','PC2','PC3','DC1','DC2','DC3'])
        for m,p,d in zip(meta,pca,coords):w.writerow([*m,*p,*d])
    (dest/'settings.json').write_text(json.dumps({'features':'cos/sin of all bead phase lags to input clock','fit':a.fit+'; random landmarks from even repeats only','held_out':'odd repeats','kernel':'exp(-squared_distance/epsilon), alpha=1, diffusion time=1','epsilon':eps,'eigenvalues':lam.tolist(),'pca_variance_fraction':(singular**2/(singular**2).sum()).tolist(),'seed':a.seed,'landmarks':len(land),'note':'Exploratory trajectory coordinates, not evidence of attractors or a reduced governing model.'},indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    cells=np.array([int(m[1].split('_')[1]) for m in meta])
    for row,(label,y) in enumerate([('PCA',pca),('Diffusion',coords)]):
        for col,mask in enumerate([train,~train]):
            ax=axes[row,col];sc=ax.scatter(y[mask,0],y[mask,1],c=cells[mask],s=4,cmap='viridis');ax.set(title=label+(' training repeats' if col==0 else ' held-out repeats'),xlabel='Coordinate 1',ylabel='Coordinate 2');fig.colorbar(sc,ax=ax,label='Cell')
    fig.tight_layout();fig.savefig(dest/'embedding.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,label,y in zip(axes,['PCA','Diffusion'],[pca,coords]):
        for job in list(dict.fromkeys(m[0] for m in meta))[:3]:
            mask=np.array([m[0]==job for m in meta]);ax.plot(y[mask,0],y[mask,1],lw=.7,label=job)
            first=np.flatnonzero(mask)[0];ax.scatter(y[first,0],y[first,1],marker='s',s=20)
        ax.set(title=label+' trajectories (squares = start)',xlabel='Coordinate 1',ylabel='Coordinate 2');ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(dest/'trajectories.png',dpi=160);plt.close(fig);print(dest)
