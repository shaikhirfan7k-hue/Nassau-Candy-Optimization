from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pgeocode

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUTPUTS = ROOT / 'outputs'
OUTPUTS.mkdir(parents=True, exist_ok=True)

source = DATA / 'factory_mapped_nassau.csv'
factory_file = DATA / 'factory_locations.csv'
if not source.exists() or not factory_file.exists():
    raise FileNotFoundError('Missing factory_mapped_nassau.csv or factory_locations.csv. Run factory_mapping.py first.')

orders = pd.read_csv(source, dtype={'Postal Code': 'string'})
factories = pd.read_csv(factory_file)

required = [
    'Country/Region', 'Postal Code', 'Factory', 'Factory Latitude',
    'Factory Longitude', 'Row ID'
]
missing = [c for c in required if c not in orders.columns]
if missing:
    raise ValueError(f'Missing required dataset columns: {missing}')


def standardize_postal(country, raw):
    if pd.isna(raw):
        return None
    code = str(raw).strip().upper().replace(' ', '')
    if country == 'United States':
        code = code.split('-')[0]
        return code.zfill(5) if code.isdigit() and len(code) <= 5 else None
    if country == 'Canada':
        return code[:3] if len(code) >= 3 else None
    return None


orders['Lookup Postal Code'] = [
    standardize_postal(c, z)
    for c, z in zip(orders['Country/Region'], orders['Postal Code'])
]

# One direct lookup for each UNIQUE postal code. Do not pair a list of input
# postal codes with a returned table by row order: row order can be ambiguous.
lookup = {}
locators = {'United States': pgeocode.Nominatim('us'),
            'Canada': pgeocode.Nominatim('ca')}
for country, locator in locators.items():
    codes = sorted(set(orders.loc[
        (orders['Country/Region'] == country) &
        orders['Lookup Postal Code'].notna(), 'Lookup Postal Code'
    ].tolist()))
    print(f'Checking {len(codes)} unique postal codes for {country}...')
    for code in codes:
        try:
            result = locator.query_postal_code(code)
            if isinstance(result, pd.DataFrame):
                result = result.iloc[0]
            lat = pd.to_numeric(result['latitude'], errors='coerce')
            lon = pd.to_numeric(result['longitude'], errors='coerce')
            if pd.notna(lat) and pd.notna(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
                lookup[(country, code)] = (float(lat), float(lon))
        except Exception as exc:
            print(f'  Warning: no coordinates for {country} {code}: {exc}')

keys = list(zip(orders['Country/Region'], orders['Lookup Postal Code']))
orders['Destination Latitude'] = [lookup[k][0] if k in lookup else np.nan for k in keys]
orders['Destination Longitude'] = [lookup[k][1] if k in lookup else np.nan for k in keys]

# Save an audit table so you can inspect the coordinates in Excel/VS Code.
audit_rows = [
    {'Country/Region': country, 'Postal Code': code,
     'Latitude': lat, 'Longitude': lon}
    for (country, code), (lat, lon) in sorted(lookup.items())
]
pd.DataFrame(audit_rows).to_csv(OUTPUTS / 'postal_coordinate_audit.csv', index=False)

# Compare with a previously calculated file, if one exists. This is a check,
# not proof of error: it may reflect changes in the postal-code dataset.
old_file = DATA / 'shipping_distances.csv'
if old_file.exists():
    old = pd.read_csv(old_file, usecols=['Row ID', 'Destination Latitude', 'Destination Longitude'])
    new = orders[['Row ID', 'Destination Latitude', 'Destination Longitude']].merge(
        old, on='Row ID', how='left', suffixes=('_new', '_old'), validate='one_to_one'
    )
    changed = (
        (new['Destination Latitude_new'] - new['Destination Latitude_old']).abs() > 0.01
    ) | (
        (new['Destination Longitude_new'] - new['Destination Longitude_old']).abs() > 0.01
    )
    print(f'Rows with noticeably different coordinates from previous run: {int(changed.sum())}')


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2-lat1) / 2) ** 2 +
         np.cos(lat1) * np.cos(lat2) * np.sin((lon2-lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


for col in ['Factory Latitude', 'Factory Longitude']:
    orders[col] = pd.to_numeric(orders[col], errors='coerce')
orders['Current Straight-Line Distance (km)'] = haversine_km(
    orders['Factory Latitude'], orders['Factory Longitude'],
    orders['Destination Latitude'], orders['Destination Longitude']
)

options = {}
for row in factories.itertuples(index=False):
    options[row.Factory] = haversine_km(
        float(row.Latitude), float(row.Longitude),
        orders['Destination Latitude'], orders['Destination Longitude']
    )
comparison = pd.DataFrame(options, index=orders.index)
valid = orders[['Destination Latitude', 'Destination Longitude']].notna().all(axis=1)
orders['Closest Factory (Distance Only)'] = pd.NA
orders.loc[valid, 'Closest Factory (Distance Only)'] = comparison.loc[valid].idxmin(axis=1)
orders['Closest Distance (km)'] = comparison.min(axis=1)
orders['Possible Straight-Line Saving (km)'] = (
    orders['Current Straight-Line Distance (km)'] - orders['Closest Distance (km)']
).clip(lower=0)
orders.to_csv(old_file, index=False)

summary = orders.loc[valid].groupby('Factory', as_index=False).agg(
    Order_Lines=('Row ID', 'size'),
    Average_Straight_Line_Distance_km=('Current Straight-Line Distance (km)', 'mean'),
    Total_Potential_Straight_Line_Saving_km=('Possible Straight-Line Saving (km)', 'sum'),
)
summary.to_csv(OUTPUTS / 'distance_summary.csv', index=False)
plt.figure(figsize=(10, 5))
summary = summary.sort_values('Average_Straight_Line_Distance_km')
plt.barh(summary['Factory'], summary['Average_Straight_Line_Distance_km'])
plt.title('Average Factory-to-Destination Straight-Line Distance')
plt.xlabel('Approximate kilometres (not road distance)')
plt.tight_layout()
plt.savefig(OUTPUTS / 'distance_by_factory.png', dpi=150)
plt.close()

# Display easy-to-recognize examples to help manually validate the results.
for country, code in [('United States', '77095'), ('United States', '60540'),
                      ('United States', '94109')]:
    if (country, code) in lookup:
        lat, lon = lookup[(country, code)]
        print(f'Sample ZIP {code}: latitude {lat:.4f}, longitude {lon:.4f}')

print('\nCoordinate verification and distance recalculation completed!')
print(f'Total order lines: {len(orders)}')
print(f'Destinations resolved: {int(valid.sum())}')
print(f'Destinations unresolved: {int((~valid).sum())}')
print('Saved: data/shipping_distances.csv')
print('Saved: outputs/postal_coordinate_audit.csv')
print('Saved: outputs/distance_summary.csv')
print('Saved: outputs/distance_by_factory.png')
print('NEXT: run python route_clustering.py again to update clustering.')
print('Note: Distances are straight-line estimates, not lead-time or cost predictions.')
