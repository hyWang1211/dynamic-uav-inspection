import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='roscoe_data/wind_5min.csv')
    parser.add_argument('--output', default='wind_variance_analysis')
    parser.add_argument('--interval', type=int, default=5)
    parser.add_argument('--utc-offset', type=int, default=-6)
    args = parser.parse_args()
    if args.interval < 5 or args.interval % 5 or 1440 % args.interval:
        parser.error('--interval must be a multiple of 5 and divide 1440')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    df['time'] = pd.to_datetime(df['timestamp_utc'], utc=True, errors='coerce')
    cols = ['wind_speed_m_s', 'wind_direction_from_deg',
            'u_east_m_s', 'v_north_m_s']
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=['time'] + cols)
    df = df.loc[df['wind_speed_m_s'] >= 0].copy()
    df = df.sort_values('time').drop_duplicates('time')
    df['time'] = df['time'] + pd.Timedelta(hours=args.utc_offset)
    df['date'] = df['time'].dt.date
    minute = df['time'].dt.hour * 60 + df['time'].dt.minute
    df['slot'] = minute // args.interval * args.interval
    # Only complete days: exclude partial days and days with missing observations.
    aligned = (minute % 5 == 0) & (df['time'].dt.second == 0) & (df['time'].dt.microsecond == 0)
    df = df.loc[aligned].copy()
    counts = df.groupby('date').size()
    valid_days = counts.index[counts.to_numpy() == 288]
    df = df.loc[df['date'].isin(valid_days.tolist())].copy()
    if len(valid_days) < 2:
        raise ValueError('At least two complete days of 5-minute data are required.')

    # For intervals longer than 5 min, average within each day first.
    daily = df.groupby(['date', 'slot'])[['wind_speed_m_s', 'u_east_m_s', 'v_north_m_s']].mean().reset_index()
    daily = daily.rename(columns={'wind_speed_m_s': 'speed', 'u_east_m_s': 'u', 'v_north_m_s': 'v'})
    # Direction of the mean wind vector, excluding calm/near-zero vectors.
    east = daily['u'].to_numpy()
    north = daily['v'].to_numpy()
    magnitude = np.hypot(east, north)
    theta = np.arctan2(-east, -north)
    daily['sin_theta'] = np.where(magnitude > 1e-6, np.sin(theta), np.nan)
    daily['cos_theta'] = np.where(magnitude > 1e-6, np.cos(theta), np.nan)

    g = daily.groupby('slot')
    stats = pd.DataFrame(index=g.size().index)
    stats['n_days'] = g.size()
    for col in ['speed', 'u', 'v']:
        stats[f'{col}_mean'] = g[col].mean()
        stats[f'{col}_variance'] = g[col].var(ddof=1)
        stats[f'{col}_std'] = g[col].std(ddof=1)
    stats['vector_variance'] = stats['u_variance'] + stats['v_variance']
    stats['vector_std'] = np.sqrt(stats['vector_variance'])
    s, c = g['sin_theta'].mean().to_numpy(), g['cos_theta'].mean().to_numpy()
    R = np.hypot(s, c).clip(0, 1)
    stats['direction_n_days'] = g['sin_theta'].count()
    valid_direction = stats['direction_n_days'].to_numpy() >= 2
    stats['direction_circular_variance'] = np.where(valid_direction, 1 - R, np.nan)
    stats['direction_mean_deg'] = np.where(R > 1e-12, np.degrees(np.arctan2(s, c)) % 360, np.nan)
    time_labels = np.asarray([f'{m//60:02d}:{m%60:02d}' for m in stats.index])
    stats.insert(0, 'time', time_labels)
    stats.to_csv(out / 'time_slot_statistics.csv', index=False)
    stats.sort_values('vector_variance').to_csv(out / 'ranked_by_vector_variance.csv', index=False)

    x = stats.index.to_numpy() / 60
    def plot(filename, series, ylabel, title, ylim=None):
        fig, ax = plt.subplots(figsize=(11, 4.5))
        for col, label in series:
            ax.plot(x, stats[col], label=label, linewidth=1.6)
        ax.set(xlabel=f'Local standard time (UTC{args.utc_offset:+d})', ylabel=ylabel, title=title, xlim=(0, 24))
        ax.set_xticks(np.arange(0, 25, 2))
        ax.grid(alpha=.25)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if len(series) > 1:
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / filename, dpi=200)
        plt.close(fig)

    plot('01_speed_variance.png', [('speed_variance', 'Speed')], 'Variance (m/s)^2', 'Wind speed variance across days')
    plot('02_component_variance.png', [('u_variance', 'East (u)'), ('v_variance', 'North (v)')], 'Variance (m/s)^2', 'Wind component variance across days')
    plot('03_direction_variance.png', [('direction_circular_variance', 'Direction')], 'Circular variance', 'Wind direction variance across days', (0, 1))
    plot('04_vector_variance.png', [('vector_variance', 'Vector')], 'Variance (m/s)^2', 'Wind vector variance across days')
    plot('05_vector_std.png', [('vector_std', 'Vector')], 'Vector dispersion (m/s)', 'Wind vector standard deviation across days')
    print(f'Complete days: {len(valid_days)}; excluded observed dates: {len(counts)-len(valid_days)}')
    print(f'Time slots per day: {len(stats)}')
    print('10 most stable time slots by vector variance:')
    print(stats.nsmallest(10, 'vector_variance')[['time', 'speed_mean', 'vector_variance', 'vector_std', 'direction_circular_variance']].to_string(index=False))
    print(f'Output: {out.resolve()}')


if __name__ == '__main__':
    main()
