"""Boston Marathon results into one tidy row per runner: what we know at 20 km, and whether they crashed later."""
import io, pathlib, urllib.request, zipfile
import numpy as np
import pandas as pd

RAW = pathlib.Path(__file__).parent / 'data'
URL = 'https://www.kaggle.com/api/v1/datasets/download/rojour/boston-results'
MARKS = ['5K', '10K', '15K', '20K', '25K', '30K', '35K', '40K', 'Official Time']
KM = np.array([5, 5, 5, 5, 5, 5, 5, 5, 2.195])

KNOWN_AT_20K = ['leg2', 'leg3', 'leg4', 'speed20', 'age', 'male']


def download():
    if not (RAW / 'marathon_results_2017.csv').exists():
        RAW.mkdir(exist_ok=True)
        req = urllib.request.Request(URL, headers={'User-Agent': 'predict-the-wall'})
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req, timeout=120).read())).extractall(RAW)


def load():
    download()
    races = pd.concat([pd.read_csv(RAW / f'marathon_results_{y}.csv', dtype=str).assign(year=y) for y in (2015, 2016, 2017)], ignore_index=True)

    clock = races[MARKS].apply(lambda c: pd.to_timedelta(c, errors='coerce').dt.total_seconds()).to_numpy()
    leg_secs = np.diff(clock, axis=1, prepend=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        speed = 1000 * KM / leg_secs
    good = np.isfinite(clock).all(axis=1) & (leg_secs > 0).all(axis=1) & (speed < 6.5).all(axis=1)

    # a crash: 20% below your own best speed so far
    crashed = speed / np.maximum.accumulate(speed, axis=1) - 1 <= -0.20

    out = pd.DataFrame({
        'year': races.year,
        'leg2': speed[:, 1] / speed[:, 0],            # each leg's speed against the runner's own first 5 km
        'leg3': speed[:, 2] / speed[:, 0],
        'leg4': speed[:, 3] / speed[:, 0],
        'speed20': 20_000 / clock[:, 3],              # average speed to 20 km, metres per second
        'age': pd.to_numeric(races.Age),
        'male': (races['M/F'] == 'M').astype(int),
        'crash': crashed[:, 4:].any(axis=1).astype(int),
        'person': pd.util.hash_pandas_object(races.Name.str.lower() + races['M/F'], index=False),   # only to spot repeat runners
    })
    still_going = ~crashed[:, :4].any(axis=1)         # anyone who crashed before 20 km is not a prediction
    return out[good & still_going].reset_index(drop=True)
