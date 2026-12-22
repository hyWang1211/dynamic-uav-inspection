"""Cluster complete local-standard-time wind days using Euclidean K-medoids.
Dependencies: numpy pandas matplotlib. No sklearn-extra required.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_days(path, offset):
    df = pd.read_csv(path)
    ts = pd.to_datetime(df['timestamp_utc'], utc=True, errors='coerce')
    df = df.assign(time=ts + pd.Timedelta(hours=offset)).dropna(subset=['time'])
    for c in ['u_east_m_s', 'v_north_m_s']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.drop_duplicates('time', keep='first').sort_values('time')
    df = df[df.time.dt.minute.mod(5).eq(0) & df.time.dt.second.eq(0) & df.time.dt.microsecond.eq(0)]
    df['date'] = df.time.dt.strftime('%Y-%m-%d')
    df['slot'] = (df.time.dt.hour * 60 + df.time.dt.minute) // 5
    u = df.pivot(index='date', columns='slot', values='u_east_m_s').reindex(columns=range(288))
    v = df.pivot(index='date', columns='slot', values='v_north_m_s').reindex(columns=range(288))
    a = np.stack([u.to_numpy(), v.to_numpy()], axis=-1)
    valid = np.isfinite(a).all(axis=(1,2))
    print(f'Complete days: {valid.sum()}; excluded days: {(~valid).sum()}')
    return u.index.to_numpy()[valid], a[valid]


def distances(a):
    x = a.reshape(len(a), -1)
    q = np.sum(x*x, axis=1)
    d = np.sqrt(np.maximum(q[:,None]+q[None,:]-2*x@x.T, 0) / a.shape[1])
    np.fill_diagonal(d, 0)
    return d


def assign(d, med):
    labels = d[:, med].argmin(axis=1)
    labels[med] = np.arange(len(med))  # retain each medoid in its own cluster even on ties
    return labels


def kmedoids(d, k, seed=42, restarts=20, max_iter=100):
    rng = np.random.default_rng(seed)
    n = len(d)
    best = None
    for _ in range(restarts):
        med = [int(rng.integers(n))]
        while len(med)<k:
            w = d[:,med].min(axis=1)**2
            w[med] = 0
            remaining = np.setdiff1d(np.arange(n), med)
            med.append(int(rng.choice(n,p=w/w.sum())) if w.sum()>0 else int(rng.choice(remaining)))
        med = np.array(med)
        # PAM swap optimization: minimize sum of distances to nearest medoid.
        for _ in range(max_iter):
            dm = d[:, med]
            owner = dm.argmin(axis=1)
            first = dm.min(axis=1)
            second = np.partition(dm, 1, axis=1)[:,1] if k>1 else np.full(n,np.inf)
            candidates = np.setdiff1d(np.arange(n), med)
            old = first.sum()
            improvement = 0.0
            swap = None
            for j in range(k):
                baseline = np.where(owner==j, second, first)
                costs = np.minimum(baseline[:,None], d[:,candidates]).sum(axis=0)
                if len(costs):
                    b = costs.argmin()
                    if old-costs[b] > improvement+1e-10:
                        improvement = old-costs[b]; swap=(j,candidates[b])
            if swap is None: break
            med[swap[0]] = swap[1]
        score = d[:,med].min(axis=1).sum()
        if best is None or score < best[0]: best=(score,med.copy())
    if best is None:
        raise ValueError("At least one K-medoids restart is required.")
    score, med = best
    labels = assign(d,med)
    order = np.argsort(-np.bincount(labels,minlength=k),kind='stable')
    med = med[order]
    return med, assign(d,med), score


def silhouette(d, labels):
    vals=[]
    groups=np.unique(labels)
    if len(groups)<2 or len(groups)==len(d): return float('nan')
    for i,g in enumerate(labels):
        own=np.flatnonzero(labels==g)
        if len(own)==1: vals.append(0.); continue
        a=d[i,own].sum()/(len(own)-1)
        b=min(d[i,labels==h].mean() for h in groups if h!=g)
        vals.append((b-a)/max(a,b) if max(a,b)>0 else 0.)
    return float(np.mean(vals))


def direction(a):
    speed=np.linalg.norm(a,axis=-1)
    deg=np.degrees(np.arctan2(-a[...,0],-a[...,1]))%360
    return np.where(speed>1e-6,deg,np.nan)


def statistics(a):
    speed=np.linalg.norm(a,axis=-1)
    theta=np.deg2rad(direction(a))
    valid=np.isfinite(theta); count=valid.sum(axis=0)
    c=np.divide(np.nansum(np.cos(theta),axis=0),count,out=np.full(288,np.nan),where=count>0)
    s=np.divide(np.nansum(np.sin(theta),axis=0),count,out=np.full(288,np.nan),where=count>0)
    circ=np.where(count>=2,1-np.clip(np.hypot(c,s),0,1),np.nan)
    var=np.var(a,axis=0,ddof=1) if len(a)>1 else np.full((288,2),np.nan)
    sv=np.var(speed,axis=0,ddof=1) if len(a)>1 else np.full(288,np.nan)
    return pd.DataFrame({'slot':np.arange(288),'time':[f'{i//12:02d}:{i%12*5:02d}' for i in range(288)],'n_days':len(a),'mean_speed':speed.mean(axis=0),'mean_u':a[:,:,0].mean(axis=0),'mean_v':a[:,:,1].mean(axis=0),'speed_variance':sv,'u_variance':var[:,0],'v_variance':var[:,1],'direction_n_days':count,'direction_circular_variance':circ,'vector_variance':var.sum(axis=1),'vector_std':np.sqrt(var.sum(axis=1))})


def plot_profiles(out,a,med,labels,dates):
    t=np.arange(288)/12
    fig,axs=plt.subplots(len(med),4,figsize=(18,2.6*len(med)),squeeze=False,sharex=True)
    for j,m in enumerate(med):
        members=a[labels==j]
        for day in members:
            for ax,y in zip(axs[j],[np.linalg.norm(day,axis=1),direction(day),day[:,0],day[:,1]]):
                ax.scatter(t,y,s=1,alpha=.13,color='gray')
        day=a[m]
        for h,(ax,y) in enumerate(zip(axs[j],[np.linalg.norm(day,axis=1),direction(day),day[:,0],day[:,1]])):
            if h==1: ax.scatter(t,y,s=7,color='tab:blue'); ax.set_ylim(0,360); ax.set_yticks([0,90,180,270,360])
            else: ax.plot(t,y,color='tab:blue',lw=1.5)
            ax.grid(alpha=.2); ax.set_xlim(0,24)
        axs[j,0].set_ylabel(f'C{j+1} | n={len(members)}\n{dates[m]}')
    for ax,title in zip(axs[0],['Speed (m/s)','Direction from (deg)','East u (m/s)','North v (m/s)']): ax.set_title(title)
    for ax in axs[-1]: ax.set_xlabel('Local standard hour')
    fig.tight_layout(); fig.savefig(out/'01_cluster_profiles.png',dpi=160); plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='roscoe_data/wind_5min.csv'); p.add_argument('--output',default='wind_clusters'); p.add_argument('--k',type=int,default=6); p.add_argument('--utc-offset',type=float,default=-6); p.add_argument('--seed',type=int,default=42); p.add_argument('--restarts',type=int,default=10); p.add_argument('--compare-k',action='store_true'); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    dates,a=load_days(args.input,args.utc_offset)
    if not 1<=args.k<=len(a) or args.restarts<1: p.error('Require 1 <= k <= number of complete days and positive restarts')
    d=distances(a); med,labels,cost=kmedoids(d,args.k,args.seed,args.restarts)
    if args.compare_k:
        rows=[]
        for k in range(2,min(12,len(a)-1)+1):
            mm,ll,cc=kmedoids(d,k,args.seed,args.restarts)
            rows.append({'k':k,'mean_distance':cc/len(a),'silhouette':silhouette(d,ll)})
        pd.DataFrame(rows).to_csv(out/'k_comparison.csv',index=False)
    pd.DataFrame({'date':dates,'cluster':labels+1,'medoid_date':dates[med[labels]],'distance_to_medoid_m_s':d[np.arange(len(a)),med[labels]]}).to_csv(out/'daily_labels.csv',index=False)
    annual=statistics(a); annual.to_csv(out/'annual_statistics.csv',index=False)
    summaries=[]; all_stats=[]; profiles=[]
    for j,m in enumerate(med):
        members=a[labels==j]; st=statistics(members); st.insert(0,'cluster',j+1); all_stats.append(st)
        day=a[m]; dist=d[labels==j,m]
        profiles.append(pd.DataFrame({'cluster':j+1,'medoid_date':dates[m],'time':st.time,'wind_speed_m_s':np.linalg.norm(day,axis=1),'wind_direction_from_deg':direction(day),'u_east_m_s':day[:,0],'v_north_m_s':day[:,1]}))
        summaries.append({'cluster':j+1,'n_days':len(members),'probability':len(members)/len(a),'medoid_date':dates[m],'mean_distance_to_medoid_m_s':dist.mean(),'rmse_to_medoid_m_s':np.sqrt(np.mean(dist**2)),**{f'mean_{c}':st[c].mean() for c in ['speed_variance','u_variance','v_variance','direction_circular_variance','vector_variance','vector_std']}})
    summary=pd.DataFrame(summaries); summary.to_csv(out/'cluster_summary.csv',index=False)
    pd.concat(profiles).to_csv(out/'typical_profiles.csv',index=False); pd.concat(all_stats).to_csv(out/'cluster_slot_statistics.csv',index=False)
    plot_profiles(out,a,med,labels,dates)
    t=np.arange(288)/12
    for cols,name,ylabel in [(['speed_variance'],'02_speed_variance','Speed variance (m/s)^2'),(['u_variance','v_variance'],'03_component_variance','Component variance (m/s)^2'),(['direction_circular_variance'],'04_direction_variance','Circular variance'),(['vector_variance'],'05_vector_variance','Vector variance (m/s)^2'),(['vector_std'],'06_vector_std','Vector dispersion (m/s)')]:
        fig,axs=plt.subplots(len(cols),1,figsize=(11,4*len(cols)),squeeze=False,sharex=True)
        for ax,col in zip(axs[:,0],cols):
            for j,st in enumerate(all_stats): ax.plot(t,st[col],label=f'C{j+1} (n={len(a[labels==j])})')
            ax.plot(t,annual[col],'k--',label='Annual'); ax.set_ylabel(ylabel); ax.set_title(col); ax.grid(alpha=.25); ax.legend(ncol=3); ax.set_xlim(0,24)
            if col=='direction_circular_variance': ax.set_ylim(0,1)
        axs[-1,0].set_xlabel('Local standard hour'); fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=160); plt.close(fig)
    # Exact in-sample SSE decomposition using cluster means, not medoids.
    total=np.sum((a-a.mean(axis=0))**2)
    within=sum(np.sum((a[labels==j]-a[labels==j].mean(axis=0))**2) for j in range(args.k))
    print(summary.to_string(index=False)); print(f'Silhouette: {silhouette(d,labels):.4f}'); print(f'In-sample variance reduction (cluster means): {1-within/total:.2%}' if total>0 else 'Variance reduction undefined (zero total variance)'); print(f'Output: {out.resolve()}')

if __name__=='__main__': main()
