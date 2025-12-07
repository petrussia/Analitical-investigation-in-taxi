"""
analysis_code.py

This script reproduces the exploratory analysis and visualization performed in
our previous conversation. It reads the March 2025 taxi order dataset,
derives conversion and timing metrics, tests for statistical significance of
key drops, labels orders by geographical zone and special events, and
produces summary charts.

Usage:
    python analysis_code.py

Before running, make sure `taxi_orders.csv` is in the current working
directory or update the `DATA_PATH` variable below to point at your CSV file.
The script will save PNG charts in the same directory.
"""

import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from datetime import datetime

# Path to the CSV file. Modify this if your file lives elsewhere.
DATA_PATH = 'taxi_orders.csv'

def within_radius(lat: pd.Series, lon: pd.Series, center: tuple, radius: float) -> pd.Series:
    """Return a boolean Series indicating whether each point lies within
    `radius` degrees of `center` (latitude, longitude). This function uses
    simple Euclidean distance on degrees, which is sufficient for the small
    radii in this task."""
    return np.sqrt((lat - center[0]) ** 2 + (lon - center[1]) ** 2) <= radius

def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute conversion flags and timing metrics for each order."""
    # Timing differences in seconds
    df['dst_sec'] = (df['offer_dttm'] - df['order_dttm']).dt.total_seconds()
    df['at_sec'] = (df['assign_dttm'] - df['offer_dttm']).dt.total_seconds()
    df['eta_sec'] = (df['arrive_dttm'] - df['assign_dttm']).dt.total_seconds()
    df['tt_sec'] = (df['trip_dttm'] - df['arrive_dttm']).dt.total_seconds()
    df['o2t_sec'] = (df['trip_dttm'] - df['order_dttm']).dt.total_seconds()
    # Conversion flags: 1 if event exists, 0 otherwise
    for stage in ['order', 'offer', 'assign', 'arrive', 'trip']:
        df[f'has_{stage}'] = df[f'{stage}_dttm'].notna().astype(int)
    return df

def classify_zones(df: pd.DataFrame) -> pd.DataFrame:
    """Assign each order to a geographical zone and special event."""
    # Define zone centres and radii
    VKO_CENTER = (55.5915, 37.2613)
    SVO_CENTER = (55.9726, 37.4146)
    DME_CENTER = (55.4143, 37.9005)
    ZONE_RADIUS_AER = 0.025
    ZEL_CENTER = (55.9825, 37.1814)
    ZONE_RADIUS_ZEL = 0.045
    VDNH_CENTER = (55.8251, 37.6387)
    GORKY_CENTER = (55.7280, 37.5987)
    SPECIAL_RADIUS = 0.015
    lat = df['lat']
    lon = df['long']
    in_airport = (
        within_radius(lat, lon, VKO_CENTER, ZONE_RADIUS_AER) | within_radius(lat, lon, SVO_CENTER, ZONE_RADIUS_AER) | within_radius(lat, lon, DME_CENTER, ZONE_RADIUS_AER)
    )
    in_zelen = within_radius(lat, lon, ZEL_CENTER, ZONE_RADIUS_ZEL)
    df['zone'] = np.where(in_zelen, 'zelenograd', np.where(in_airport, 'airports', 'regular'))
    # Special events: VDNH on 22 Mar 2025 afternoon, Gorky Park on 30 Mar 2025 afternoon
    df['special_event'] = 'none'
    event_date_vdnh = pd.to_datetime('2025-03-22').date()
    event_date_gorky = pd.to_datetime('2025-03-30').date()
    is_vdnh = (
        (df['order_dttm'].dt.date == event_date_vdnh) & (df['order_dttm'].dt.hour >= 12) & within_radius(lat, lon, VDNH_CENTER, SPECIAL_RADIUS)
    )
    is_gorky = (
        (df['order_dttm'].dt.date == event_date_gorky) & (df['order_dttm'].dt.hour >= 12) & within_radius(lat, lon, GORKY_CENTER, SPECIAL_RADIUS)
    )
    df.loc[is_vdnh, 'special_event'] = 'vdnh_event'
    df.loc[is_gorky, 'special_event'] = 'gorky_event'
    return df

def aggregate_by_zone_day(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate conversion rates and time metrics by zone and date."""
    df['order_date'] = df['order_dttm'].dt.date
    def summarise(group):
        orders = group['has_order'].sum()
        offers = group['has_offer'].sum()
        assigns = group['has_assign'].sum()
        arrives = group['has_arrive'].sum()
        trips = group['has_trip'].sum()
        return pd.Series({
            'conv_order2trip': trips / orders if orders else np.nan,
            'conv_order2offer': offers / orders if orders else np.nan,
            'conv_offer2assign': assigns / offers if offers else np.nan,
            'conv_assign2arrive': arrives / assigns if assigns else np.nan,
            'conv_arrive2trip': trips / arrives if arrives else np.nan,
            'avg_dst_min': group['dst_sec'].mean() / 60,
            'avg_at_min': group['at_sec'].mean() / 60,
            'avg_eta_min': group['eta_sec'].mean() / 60,
        })
    summary = (
        df.groupby(['zone', 'order_date']).apply(summarise).reset_index().sort_values('order_date')
    )
    summary['order_date'] = pd.to_datetime(summary['order_date'])
    return summary

def plot_zone_metrics(summary: pd.DataFrame) -> None:
    """Create and save time series plots for each conversion and timing metric by zone."""
    colors = {'airports': 'blue', 'zelenograd': 'green', 'regular': 'orange'}
    conversion_metrics = [
        'conv_order2trip',
        'conv_order2offer',
        'conv_offer2assign',
        'conv_assign2arrive',
        'conv_arrive2trip',
    ]
    time_metrics = {
        'avg_dst_min': 'DST (min)',
        'avg_at_min': 'Assign Time (min)',
        'avg_eta_min': 'ETA (min)',
    }
    for metric in conversion_metrics:
        plt.figure(figsize=(10, 5))
        for zone, zone_df in summary.groupby('zone'):
            plt.plot(
                zone_df['order_date'], zone_df[metric], marker='o', label=zone, color=colors.get(zone)
            )
        plt.title(f'{metric} by date and zone')
        plt.xlabel('Date')
        plt.ylabel('Conversion rate')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        fname = f'{metric}_by_zone_daily.png'
        plt.savefig(fname)
        plt.close()
        print(f'Saved {fname}')
    for col, title in time_metrics.items():
        plt.figure(figsize=(10, 5))
        for zone, zone_df in summary.groupby('zone'):
            plt.plot(
                zone_df['order_date'], zone_df[col], marker='o', label=zone, color=colors.get(zone)
            )
        plt.title(f'{title} by date and zone')
        plt.xlabel('Date')
        plt.ylabel('Minutes')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        fname = f'{col}_by_zone_daily.png'
        plt.savefig(fname)
        plt.close()
        print(f'Saved {fname}')

def perform_significance_tests(df: pd.DataFrame) -> None:
    """Evaluate statistical significance of several metric drops. Prints p-values and mean differences."""
    success = df['trip_dttm'].notna().astype(int)
    # Ad-hoc: 8 March
    date_ad_hoc = pd.to_datetime('2025-03-08').date()
    mask_ad_hoc = df['order_dttm'].dt.date == date_ad_hoc
    mask_not_ad_hoc = ~mask_ad_hoc
    a = success[mask_ad_hoc]
    b = success[mask_not_ad_hoc]
    stat, p = stats.ttest_ind(a, b, equal_var=False)
    print('Ad-hoc drop (8 March):')
    print(f'  mean conv 8 Mar = {a.mean():.3f}, other days = {b.mean():.3f}')
    print(f'  difference = {a.mean() - b.mean():.3f}, p-value = {p:.3e}\n')
    # Seasonal: early morning (hours 1–5)
    early_hours = set(range(1, 6))
    mask_early = df['order_dttm'].dt.hour.isin(early_hours)
    mask_not_early = ~mask_early
    a = success[mask_early]
    b = success[mask_not_early]
    stat, p = stats.ttest_ind(a, b, equal_var=False)
    print('Seasonal drop (01:00–05:59):')
    print(f'  mean conv early = {a.mean():.3f}, other hours = {b.mean():.3f}')
    print(f'  difference = {a.mean() - b.mean():.3f}, p-value = {p:.3e}\n')
    # Event drops: VDNH and Gorky Park
    mask_vdnh = df['special_event'] == 'vdnh_event'
    mask_gorky = df['special_event'] == 'gorky_event'
    mask_none = df['special_event'] == 'none'
    if mask_vdnh.any():
        a = success[mask_vdnh]
        b = success[mask_none]
        stat, p = stats.ttest_ind(a, b, equal_var=False)
        print('VDNH event drop:')
        print(f'  mean conv VDNH = {a.mean():.3f}, none events = {b.mean():.3f}')
        print(f'  difference = {a.mean() - b.mean():.3f}, p-value = {p:.3e}\n')
    if mask_gorky.any():
        a = success[mask_gorky]
        b = success[mask_none]
        stat, p = stats.ttest_ind(a, b, equal_var=False)
        print('Gorky Park event drop:')
        print(f'  mean conv Gorky = {a.mean():.3f}, none events = {b.mean():.3f}')
        print(f'  difference = {a.mean() - b.mean():.3f}, p-value = {p:.3e}\n')

def main() -> None:
    # Load dataset
    print(f'Reading data from {DATA_PATH}…')
    df = pd.read_csv(
        DATA_PATH,
        parse_dates=[
            'order_dttm',
            'offer_dttm',
            'assign_dttm',
            'arrive_dttm',
            'trip_dttm',
        ],
    )
    df = compute_metrics(df)
    df = classify_zones(df)
    # Aggregate and plot metrics
    summary = aggregate_by_zone_day(df)
    plot_zone_metrics(summary)
    # Perform statistical tests
    perform_significance_tests(df)
    print('\nAnalysis complete.')

if __name__ == '__main__':
    main()
