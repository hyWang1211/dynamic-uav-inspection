"""Download real turbine locations and modeled ambient wind; no synthetic fallback."""
import argparse, os, json, io, re
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='roscoe_data'); p.add_argument('--year',type=int,default=2013,choices=range(2007,2015)); p.add_argument('--height',type=int,default=100,choices=[10,40,60,80,100,120,140,160,200]); p.add_argument('--email',default=os.getenv('NREL_EMAIL')); p.add_argument('--api-key',default=os.getenv('NREL_API_KEY','DEMO_KEY')); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    print(f'Output folder: {out.resolve()}', flush=True)
    s=requests.Session(); s.mount('https://',HTTPAdapter(max_retries=Retry(total=1,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
    url='https://energy.usgs.gov/api/uswtdb/v1/turbines'
    params={'eia_id':'eq.56593','select':'case_id,p_name,p_year,p_tnum,t_hh,t_cap,xlong,ylat','order':'case_id.asc','limit':1000}
    print('[1/3] Requesting USGS turbine coordinates...', flush=True)
    r=s.get(url,params=params,timeout=(10,30)); print(f'USGS HTTP {r.status_code}',flush=True); r.raise_for_status(); rows=r.json()
    df=pd.DataFrame(rows).rename(columns={'xlong':'longitude','ylat':'latitude','t_hh':'hub_height_m','t_cap':'capacity_kw'})
    df=df.dropna(subset=['longitude','latitude']).drop_duplicates('case_id'); df=df[df.p_year<=a.year]
    if len(df)<50: raise ValueError(f'Only {len(df)} valid turbines; check project records and commissioning year')
    df.to_csv(out/'turbines.csv',index=False); print(f'Saved {len(df)} turbine coordinates',flush=True)
    lon,lat=df.longitude.mean(),df.latitude.mean()
    if not a.email: p.error('Coordinates saved. Set NREL_EMAIL or pass --email for wind download.')
    url2='https://developer.nlr.gov/api/wind-toolkit/v2/wind/wtk-download.csv'
    q={'api_key':a.api_key,'email':a.email,'wkt':f'POINT({lon:.8f} {lat:.8f})','names':a.year,'interval':5,'utc':'true','leap_day':'true','attributes':f'windspeed_{a.height}m,winddirection_{a.height}m'}
    print(f'[2/3] Requesting wind data for {a.year}, center ({lon:.5f}, {lat:.5f})...',flush=True)
    r=s.get(url2,params=q,timeout=(10,120),stream=True)
    print(f'Wind API HTTP {r.status_code}',flush=True)
    if not r.ok: raise RuntimeError(f'Wind API HTTP {r.status_code}: {r.text[:500]}')
    chunks=[]; size=0
    for chunk in r.iter_content(chunk_size=65536):
        if chunk:
            chunks.append(chunk); size+=len(chunk)
            print(f'\rDownloaded {size/1048576:.2f} MiB',end='',flush=True)
    print('\n[3/3] Validating and saving data...',flush=True)
    raw=b''.join(chunks).decode('utf-8-sig'); lines=raw.splitlines(); idx=next((i for i,l in enumerate(lines) if l.lstrip('\ufeff').startswith('Year,Month,Day,Hour,Minute')),None)
    if idx is None: raise RuntimeError('Wind API did not return expected CSV: '+raw[:500])
    (out/'wind_raw.csv').write_text(raw,encoding='utf-8')
    w=pd.read_csv(io.StringIO('\n'.join(lines[idx:])))
    w.columns=w.columns.str.strip(); speed=next(c for c in w if c.lower().startswith('wind speed')); direction=next(c for c in w if c.lower().startswith('wind direction'))
    time_columns = ['Year', 'Month', 'Day', 'Hour', 'Minute']
    time_frame = w[time_columns].set_axis(pd.Index(name.lower() for name in time_columns), axis="columns")
    ts = pd.to_datetime(time_frame, utc=True)
    w=pd.DataFrame({'timestamp_utc':ts,'wind_speed_m_s':pd.to_numeric(w[speed]),'wind_direction_from_deg':pd.to_numeric(w[direction])}).sort_values('timestamp_utc')
    expected=pd.date_range(f'{a.year}-01-01',f'{a.year+1}-01-01',freq='5min',inclusive='left',tz='UTC')
    if not pd.DatetimeIndex(w.timestamp_utc).equals(expected): raise ValueError('Unexpected time coverage, duplicate or missing timestamps; inspect wind_raw.csv')
    if not np.isfinite(w[['wind_speed_m_s','wind_direction_from_deg']]).all().all() or (w.wind_speed_m_s<0).any() or not w.wind_direction_from_deg.between(0,360).all(): raise ValueError('Invalid wind observations')
    theta=np.deg2rad(w.wind_direction_from_deg); w['u_east_m_s']=-w.wind_speed_m_s*np.sin(theta); w['v_north_m_s']=-w.wind_speed_m_s*np.cos(theta)
    w.to_csv(out/'wind_5min.csv',index=False)
    (out/'metadata.json').write_text(json.dumps({'project':'Roscoe phase I','eia_id':56593,'turbine_count':len(df),'requested_center_lon_lat':[lon,lat],'height_agl_m':a.height,'year':a.year,'interval_minutes':5,'wind_rows':len(w),'wind_type':'WRF modeled ambient wind, nearest grid point, not direct observations','wind_raw_metadata':lines[:idx],'coordinate_source':'https://energy.usgs.gov/uswtdb/','wind_source':'https://developer.nlr.gov/docs/wind/wind-toolkit/wtk-download/'},indent=2),encoding='utf-8')
    print(f'Saved {len(w)} wind records to {out}')
if __name__=='__main__': main()
