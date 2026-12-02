"""Real-time substitutes for the reanalysis columns used in training.

Three model inputs come from reanalysis products that are published several days late,
so they are not available when an online forecast is issued:

    Boundary Layer Height  <- ERA5 (Google Earth Engine)       ~5 days late
    Soil Moisture          <- ERA5-Land (Open-Meteo archive)   ~5 days late
    Wind Speed 10m         <- NASA POWER                       a few days late

Models are trained on these columns. In operation (and in the "operational" Test
evaluation, ``forecasting.WindowData(..., operational=True)``) they are replaced by:

    Boundary Layer Height  <- Open-Meteo forecast BLH, linearly calibrated to ERA5 on Validation
    Wind Speed 10m         <- Open-Meteo forecast 10 m wind, linearly calibrated on Validation
    Soil Moisture          <- the latest ERA5-Land value that would be published (120 h old)

This script downloads the Open-Meteo forecast series from the Historical Forecast API
(model ``best_match``, values stitched from the latest runs = what was available at the time).
BLH is archived there only from 09/2024, which covers Validation (for calibration) and Test.

It also writes the *future covariates* (``openmeteo_future_covariates.csv``): forecast weather
and the CAMS PM2.5 forecast. At issue time t the model may use their values for t+1 .. t+24,
because a real forecast for those hours already exists at t. Caveat: for past dates Open-Meteo
returns the series stitched from the latest runs (shortest lead time), which is somewhat more
accurate than a genuine 24 h-ahead forecast, so results with these inputs are slightly optimistic.

Usage:  py -3.11 src/fetch_operational_met.py
"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'external' / 'operational' / 'openmeteo_forecast_hourly.csv'
OUT_FUTURE = ROOT / 'data' / 'external' / 'operational' / 'openmeteo_future_covariates.csv'
LAT, LON = 21.0285, 105.8542
FUTURE_WEATHER = ['temperature_2m', 'relative_humidity_2m', 'precipitation', 'wind_speed_10m',
                  'cloud_cover', 'pressure_msl']


def future_covariates(start, end):
    w = requests.get('https://historical-forecast-api.open-meteo.com/v1/forecast', timeout=300, params={
        'latitude': LAT, 'longitude': LON, 'models': 'best_match', 'timezone': 'Asia/Ho_Chi_Minh',
        'wind_speed_unit': 'ms', 'start_date': start, 'end_date': end, 'hourly': ','.join(FUTURE_WEATHER)})
    w.raise_for_status()
    a = requests.get('https://air-quality-api.open-meteo.com/v1/air-quality', timeout=300, params={
        'latitude': LAT, 'longitude': LON, 'domains': 'cams_global', 'timezone': 'Asia/Ho_Chi_Minh',
        'start_date': start, 'end_date': end, 'hourly': 'pm2_5'})
    a.raise_for_status()
    df = pd.DataFrame(w.json()['hourly']).rename(columns={'time': 'time_local'})
    df['time_local'] = pd.to_datetime(df['time_local'])
    cams = pd.Series(a.json()['hourly']['pm2_5'], index=pd.to_datetime(a.json()['hourly']['time']))
    df['cams_pm25'] = cams.reindex(df['time_local']).to_numpy()
    df.to_csv(OUT_FUTURE, index=False)
    print(f'{OUT_FUTURE}: {len(df)} giờ | thời tiết thiếu {int(df[FUTURE_WEATHER].isna().sum().sum())} '
          f'| CAMS thiếu {df.cams_pm25.isna().sum()} (có từ {cams.first_valid_index()})')


def main(start='2022-01-13', end='2026-08-31'):
    r = requests.get('https://historical-forecast-api.open-meteo.com/v1/forecast', timeout=300, params={
        'latitude': LAT, 'longitude': LON, 'models': 'best_match', 'timezone': 'Asia/Ho_Chi_Minh',
        'wind_speed_unit': 'ms', 'start_date': start, 'end_date': end,
        'hourly': 'boundary_layer_height,wind_speed_10m'})
    r.raise_for_status()
    h = r.json()['hourly']
    df = pd.DataFrame({'time_local': pd.to_datetime(h['time']),
                       'blh_forecast': h['boundary_layer_height'],
                       'wind10_forecast': h['wind_speed_10m']})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f'{OUT}: {len(df)} giờ | BLH thiếu {df.blh_forecast.isna().sum()} '
          f'(có từ {df.blh_forecast.first_valid_index() and df.time_local[df.blh_forecast.first_valid_index()]}) '
          f'| gió thiếu {df.wind10_forecast.isna().sum()}')
    future_covariates(start, end)


if __name__ == '__main__':
    main()
