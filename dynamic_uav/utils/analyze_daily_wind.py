import argparse
from pathlib import Path
from typing import cast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description='Analyze daily wind profiles across dates.')
    parser.add_argument('--input', default='roscoe_data/wind_5min.csv')
    parser.add_argument('--output', default='wind_analysis')
    parser.add_argument('--interval', type=int, default=5, help='Minutes per time bin; multiple of 5 dividing 1440')
    parser.add_argument('--timezone', choices=['local', 'utc'], default='local', help='local = fixed UTC-6 (Roscoe standard time)')
    args = parser.parse_args()
    if args.interval < 5 or args.interval % 5 or 1440 % args.interval:
        parser.error('--interval must be a multiple of 5 dividing 1440')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    ts = pd.to_datetime(df['timestamp_utc'], utc=True, errors='raise')
    if ts.duplicated().any():
        raise ValueError('Duplicate timestamps found')
    if ((ts.dt.minute % 5 != 0) | (ts.dt.second != 0) | (ts.dt.microsecond != 0)).any():
        raise ValueError('Timestamps are not aligned to 5-minute intervals')
    if args.timezone == 'local':
        ts = ts - pd.Timedelta(hours=6)
    df['date'] = ts.dt.date
    df['slot'] = (ts.dt.hour * 60 + ts.dt.minute) // args.interval
    cols = [c for c in ['wind_speed_m_s', 'u_east_m_s', 'v_north_m_s'] if c in df.columns]
    if 'wind_speed_m_s' not in cols:
        raise ValueError('Missing wind_speed_m_s')
    for c in cols:
        numeric_column = cast(pd.Series, pd.to_numeric(df[c], errors='coerce'))
        df[c] = numeric_column.replace([np.inf, -np.inf], np.nan)
    nslots = 1440 // args.interval
    labels = [f'{i*args.interval//60:02d}:{i*args.interval%60:02d}' for i in range(nslots)]
    dates = pd.Series(pd.date_range(min(df['date']), max(df['date']), freq='D')).dt.date
    g = df.groupby(['date', 'slot'])[cols]
    means = g.mean().where(g.count() == args.interval // 5)
    stats = pd.DataFrame({'time': labels})
    matrices: dict[str, pd.DataFrame] = {}
    for c in cols:
        column = cast(pd.Series, means[c])
        mat = column.unstack().reindex(index=dates, columns=range(nslots))
        matrices[c] = mat
        stats[c+'_count'] = mat.count(axis=0).to_numpy()
        stats[c+'_mean'] = np.asarray(mat.mean(axis=0))
        stats[c+'_variance'] = np.asarray(mat.var(axis=0, ddof=1))
        stats[c+'_std'] = np.asarray(mat.std(axis=0, ddof=1))
    mat = matrices['wind_speed_m_s']
    mat.set_axis(labels, axis=1).to_csv(out/'daily_wind_matrix.csv', index_label='date')
    complete = mat.dropna()
    nonconstant = complete.loc[complete.std(axis=1, ddof=0)>0]
    z = nonconstant.sub(nonconstant.mean(axis=1), axis=0).div(nonconstant.std(axis=1, ddof=0), axis=0)
    stats['normalized_mean'] = z.mean().to_numpy()
    stats['normalized_variance'] = z.var(ddof=1).to_numpy()
    stats['normalized_std'] = z.std(ddof=1).to_numpy()
    stats.to_csv(out/'time_slot_statistics.csv', index=False)
    daily = pd.DataFrame({'valid_slots':mat.count(axis=1),'mean':mat.mean(axis=1),'variance':mat.var(axis=1,ddof=1),'std':mat.std(axis=1,ddof=1)})
    daily.to_csv(out/'daily_statistics.csv', index_label='date')
    corr = z.T.corr()
    corr.to_csv(out/'daily_correlation.csv', index_label='date')
    vals = corr.to_numpy()[np.triu_indices(len(corr),1)]
    avg = float(np.mean(vals)) if len(vals) else float('nan')
    x = np.arange(nslots)*args.interval/60
    def plot(name, ylabel, draw):
        fig, ax = plt.subplots(figsize=(12,5))
        draw(ax)
        ax.set(xlabel='Time of day ('+('UTC-6' if args.timezone=='local' else 'UTC')+')', ylabel=ylabel, xlim=(0,24), xticks=np.arange(0,25,2))
        ax.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(out/name,dpi=180); plt.close(fig)
    mu = np.asarray(mat.mean(axis=0))
    sd = np.asarray(mat.std(axis=0, ddof=1))
    def profiles(ax):
        ax.plot(x, mat.to_numpy().T, alpha=.045, color='gray', linewidth=.6)
        ax.plot(x,mu,label='Mean',color='tab:blue',linewidth=2)
        ax.fill_between(x,mu-sd,mu+sd,alpha=.2,label='Mean +/- 1 SD'); ax.legend()
    plot('01_daily_profiles.png','Wind speed (m/s)',profiles)
    plot('02_variance.png','Across-day variance (m/s)^2',lambda ax:ax.plot(x,mat.var(ddof=1)))
    def normalized(ax):
        ax.plot(x,z.to_numpy().T,alpha=.04,color='gray',linewidth=.6)
        ax.plot(x,z.mean(),color='tab:blue',linewidth=2,label='Mean standardized profile'); ax.legend()
    plot('03_normalized_profiles.png','Standardized wind speed',normalized)
    if len(corr):
        fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm',aspect='auto'); fig.colorbar(im,ax=ax,label='Pearson r'); ax.set(xlabel='Day index',ylabel='Day index',title='Daily profile correlation'); fig.tight_layout(); fig.savefig(out/'04_daily_correlation.png',dpi=180); plt.close(fig)
    print(f'Input records: {len(df)}; calendar days: {len(mat)}; complete days: {len(complete)}; usable correlation days: {len(z)}')
    print(f'Mean pairwise daily Pearson correlation: {avg:.4f}')
    print(f'Output: {out.resolve()}')

if __name__ == '__main__':
    main()
