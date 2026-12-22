"""Compare across-day wind variability by meteorological season."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEASONS = ['Spring', 'Summer', 'Autumn', 'Winter']
MONTH_SEASON = {m: SEASONS[i] for i, months in enumerate([(3,4,5),(6,7,8),(9,10,11),(12,1,2)]) for m in months}

def statistics(daily):
    g = daily.groupby('slot')
    s = pd.DataFrame({'n_days': g.size()})
    for col in ['speed','u','v']:
        s[col+'_mean'] = g[col].mean()
        s[col+'_variance'] = g[col].var(ddof=1)
        s[col+'_std'] = g[col].std(ddof=1)
    s['vector_variance'] = s.u_variance + s.v_variance
    s['vector_std'] = np.sqrt(s.vector_variance)
    c, q = g.cos_theta.mean(), g.sin_theta.mean()
    r = np.hypot(c,q).clip(0,1)
    s['direction_n_days'] = g.sin_theta.count()
    s['direction_circular_variance'] = (1-r).where(s.direction_n_days >= 2)
    s['direction_mean_deg'] = (np.degrees(np.arctan2(q,c)) % 360).where(r > 1e-12)
    time_labels = np.asarray([f'{m//60:02d}:{m%60:02d}' for m in s.index])
    s.insert(0, 'time', time_labels)
    return s

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='roscoe_data/wind_5min.csv')
    p.add_argument('--output',default='seasonal_wind_analysis')
    p.add_argument('--interval',type=int,default=5)
    p.add_argument('--utc-offset',type=int,default=-6)
    a = p.parse_args()
    if a.interval < 5 or a.interval % 5 or 1440 % a.interval:
        p.error('--interval must be a multiple of 5 and divide 1440')
    out = Path(a.output); out.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(a.input)
    cols = ['wind_speed_m_s','wind_direction_from_deg','u_east_m_s','v_north_m_s']
    df['time'] = pd.to_datetime(df.timestamp_utc,utc=True,errors='coerce')
    df[cols] = df[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    df = df.dropna(subset=['time']+cols)
    df = df.loc[df['wind_speed_m_s'] >= 0].sort_values('time').drop_duplicates('time').copy()
    df['time'] += pd.Timedelta(hours=a.utc_offset)
    df['date'] = df.time.dt.normalize()
    minute = df.time.dt.hour*60 + df.time.dt.minute
    df['slot'] = minute//a.interval*a.interval
    aligned = (minute % 5 == 0) & (df.time.dt.second == 0) & (df.time.dt.microsecond == 0) & (df.time.dt.nanosecond == 0)
    df = df.loc[aligned].copy()
    counts = df.groupby('date').size()
    valid = counts.index[counts.to_numpy() == 288]
    df = df.loc[df['date'].isin(valid.tolist())]
    if len(valid)<2: raise ValueError('At least two complete days required.')
    daily = df.groupby(['date','slot'])[['wind_speed_m_s','u_east_m_s','v_north_m_s']].mean().reset_index()
    daily = daily.rename(columns=dict(zip([cols[0],cols[2],cols[3]],['speed','u','v'])))
    theta = np.arctan2(-daily.u,-daily.v)
    active = np.hypot(daily.u,daily.v)>1e-6
    daily['sin_theta'] = np.sin(theta).where(active)
    daily['cos_theta'] = np.cos(theta).where(active)
    daily['season'] = daily.date.dt.month.map(MONTH_SEASON)
    results = {'Annual':statistics(daily)}
    summary=[]
    for season in SEASONS:
        part = daily[daily.season==season]
        n = part.date.nunique()
        print(f'{season}: {n} complete days')
        if n<2:
            print('  Skipped: fewer than two days'); continue
        results[season]=statistics(part)
    metrics=['speed_variance','u_variance','v_variance','direction_circular_variance','vector_variance','vector_std']
    combined=[]
    for name,s in results.items():
        s.to_csv(out/f'{name.lower()}_statistics.csv',index=False)
        s.sort_values('vector_variance').to_csv(out/f'{name.lower()}_ranked.csv',index=False)
        combined.append(s.assign(season=name))
        row={'season':name,'n_days':int(s.n_days.max())}
        for metric in metrics:
            row[metric+'_mean']=s[metric].mean()
            row[metric+'_min']=s[metric].min()
            row[metric+'_max']=s[metric].max()
        row['best_vector_time']=s.loc[s.vector_variance.idxmin(),'time']
        summary.append(row)
    pd.concat(combined,ignore_index=True).to_csv(out/'all_season_statistics.csv',index=False)
    summary=pd.DataFrame(summary)
    annual=summary.loc[summary.season=='Annual','vector_variance_mean'].iloc[0]
    summary['vector_variance_reduction_pct']=100*(1-summary.vector_variance_mean/annual) if annual>0 else np.nan
    summary.to_csv(out/'season_summary.csv',index=False)
    def plot(filename, specs):
        fig, axes=plt.subplots(len(specs),1,figsize=(11,4.5*len(specs)),squeeze=False,sharex=True)
        for ax,(col,title,ylabel,ylim) in zip(axes[:,0],specs):
            for name in SEASONS+['Annual']:
                if name not in results: continue
                s=results[name]
                kw={'color':'black','linestyle':'--','linewidth':1.4} if name=='Annual' else {'linewidth':1.6}
                ax.plot(s.index.to_numpy()/60,s[col],label=name,**kw)
            ax.set(title=title,ylabel=ylabel,xlim=(0,24)); ax.set_xticks(np.arange(0,25,2)); ax.grid(alpha=.25); ax.legend(ncol=3)
            if ylim: ax.set_ylim(*ylim)
        axes[-1,0].set_xlabel(f'Local standard time (UTC{a.utc_offset:+d})')
        fig.tight_layout(); fig.savefig(out/filename,dpi=200); plt.close(fig)
    unit='Variance (m/s)^2'
    plot('01_speed_variance.png',[('speed_variance','Wind speed variance by season',unit,None)])
    plot('02_component_variance.png',[('u_variance','East component variance',unit,None),('v_variance','North component variance',unit,None)])
    plot('03_direction_variance.png',[('direction_circular_variance','Wind direction circular variance by season','Circular variance',(0,1))])
    plot('04_vector_variance.png',[('vector_variance','Wind vector variance by season',unit,None)])
    plot('05_vector_std.png',[('vector_std','Wind vector dispersion by season','Vector dispersion (m/s)',None)])
    print(f'Complete days: {len(valid)}; excluded observed dates: {len(counts)-len(valid)}')
    print(summary[['season','n_days','direction_circular_variance_mean','vector_variance_mean','vector_std_mean','vector_variance_reduction_pct']].to_string(index=False))
    print(f'Output: {out.resolve()}')

if __name__=='__main__': main()
