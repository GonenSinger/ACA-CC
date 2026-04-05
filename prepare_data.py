"""
Download and preprocess the five datasets used in the paper.

Outputs X_train.csv, y_train.csv, X_test.csv, y_test.csv under data/<name>/.
Split: 90.9% train / 9.1% test (stratified), random_state=42.

UCI datasets are downloaded automatically. Kaggle datasets (Hotel Booking,
Smoking) require manual download -- the script prints instructions.

Usage
-----
  python prepare_data.py
  python prepare_data.py --dataset bankMarketing
  python prepare_data.py --dataset booking   # prints Kaggle instructions
"""

import argparse
import io
import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


RAW  = os.path.join(os.path.dirname(__file__), 'data', '_raw')
DATA = os.path.join(os.path.dirname(__file__), 'data')
TEST_SIZE    = 0.091
RANDOM_STATE = 42

DATASETS = ['bankMarketing', 'booking', 'smoking', 'uci_credit', 'online_shoppers']


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save_split(name, X, y):
    """Stratified train/test split, save to CSV."""
    out = os.path.join(DATA, name)
    os.makedirs(out, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    X_train.to_csv(os.path.join(out, 'X_train.csv'), index=False)
    y_train.to_csv(os.path.join(out, 'y_train.csv'), index=False)
    X_test.to_csv(os.path.join(out,  'X_test.csv'),  index=False)
    y_test.to_csv(os.path.join(out,  'y_test.csv'),  index=False)

    pos_rate = y.mean()
    print(f"[{name}] total={len(X)} | train={len(X_train)} | test={len(X_test)} "
          f"| positive_rate={pos_rate:.3f} | features={X.shape[1]}")


def encode_categoricals(df):
    """Label-encode all object columns in place."""
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def download_and_extract(url, dest_dir, desc=""):
    """Download a ZIP from url and extract to dest_dir."""
    os.makedirs(dest_dir, exist_ok=True)
    print(f"  Downloading {desc or url} ...")
    response = urllib.request.urlopen(url)
    data = response.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(dest_dir)
    print(f"  Extracted to {dest_dir}")


# ---------------------------------------------------------------------------
# 1. Bank Marketing
#    Source: UCI ML Repository
#    Target: 'y' (yes=1, no=0)
#    Expected: 41,188 rows, 20 features, 11.2% positive
# ---------------------------------------------------------------------------
def prepare_bank_marketing():
    raw_dir = os.path.join(RAW, 'bankMarketing')
    csv_path = os.path.join(raw_dir, 'bank-additional', 'bank-additional-full.csv')

    if not os.path.exists(csv_path):
        url = 'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip'
        download_and_extract(url, raw_dir, "Bank Marketing")

    # The ZIP may contain a nested zip (bank-additional.zip)
    nested_zip = os.path.join(raw_dir, 'bank-additional.zip')
    if os.path.exists(nested_zip) and not os.path.exists(csv_path):
        with zipfile.ZipFile(nested_zip) as zf:
            zf.extractall(raw_dir)

    if not os.path.exists(csv_path):
        # Try alternative paths
        for candidate in [
            os.path.join(raw_dir, 'bank-additional-full.csv'),
            os.path.join(raw_dir, 'bank2', 'bank-additional-full.csv'),
        ]:
            if os.path.exists(candidate):
                csv_path = candidate
                break

    if not os.path.exists(csv_path):
        print(f"[bankMarketing] ERROR: Could not find bank-additional-full.csv in {raw_dir}")
        print(f"  Please check the extracted files and adjust the path.")
        return

    df = pd.read_csv(csv_path, sep=';')

    y = (df['y'] == 'yes').astype(int)
    X = df.drop(columns=['y'])
    X = encode_categoricals(X)

    save_split('bankMarketing', X, y)


# ---------------------------------------------------------------------------
# 2. Hotel Booking (Kaggle)
#    Source: youssefaboelwafa/hotel-booking-cancellation-prediction
#    Target: 'booking status' (Canceled=1, Not_Canceled=0)
#    Expected: 36,285 rows, 15 features, 32.7% positive
# ---------------------------------------------------------------------------
def prepare_booking():
    raw_dir = os.path.join(RAW, 'booking')
    csv_path = os.path.join(raw_dir, 'booking.csv')

    if not os.path.exists(csv_path):
        print(f"\n[booking] This is a Kaggle dataset and cannot be auto-downloaded.")
        print(f"  Please download manually:")
        print(f"    1. Go to: https://www.kaggle.com/datasets/youssefaboelwafa/hotel-booking-cancellation-prediction")
        print(f"    2. Download the dataset")
        print(f"    3. Place booking.csv in: {raw_dir}")
        print(f"    4. Run this script again.\n")
        os.makedirs(raw_dir, exist_ok=True)
        return

    df = pd.read_csv(csv_path)

    y = (df['booking status'] == 'Canceled').astype(int)
    X = df.drop(columns=['booking status', 'Booking_ID', 'date of reservation'])
    X = encode_categoricals(X)

    save_split('booking', X, y)


# ---------------------------------------------------------------------------
# 3. Smoking (Kaggle)
#    Source: kukuroo3/body-signal-of-smoking
#    Target: 'smoking' (1=smoker, 0=non-smoker)
#    Expected: 55,692 rows, 26 features, 36.7% positive
# ---------------------------------------------------------------------------
def prepare_smoking():
    raw_dir = os.path.join(RAW, 'smoking')
    csv_path = os.path.join(raw_dir, 'smoking.csv')

    if not os.path.exists(csv_path):
        print(f"\n[smoking] This is a Kaggle dataset and cannot be auto-downloaded.")
        print(f"  Please download manually:")
        print(f"    1. Go to: https://www.kaggle.com/datasets/kukuroo3/body-signal-of-smoking")
        print(f"    2. Download the dataset")
        print(f"    3. Place smoking.csv in: {raw_dir}")
        print(f"    4. Run this script again.\n")
        os.makedirs(raw_dir, exist_ok=True)
        return

    df = pd.read_csv(csv_path)

    y = df['smoking'].astype(int)
    X = df.drop(columns=['smoking', 'ID'])
    X = encode_categoricals(X)

    save_split('smoking', X, y)


# ---------------------------------------------------------------------------
# 4. UCI Default of Credit Card Clients
#    Source: UCI ML Repository
#    Target: 'default.payment.next.month' (1=default, 0=no default)
#    Expected: 30,000 rows, 23 features, 22.1% positive
# ---------------------------------------------------------------------------
def prepare_uci_credit():
    raw_dir = os.path.join(RAW, 'uci_credit')
    csv_path = os.path.join(raw_dir, 'default of credit card clients.xls')

    if not os.path.exists(csv_path):
        url = 'https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip'
        download_and_extract(url, raw_dir, "Credit Card Default")

    # The UCI dataset comes as .xls format
    xls_candidates = [
        os.path.join(raw_dir, 'default of credit card clients.xls'),
        os.path.join(raw_dir, 'default of credit card clients.xlsx'),
    ]

    # Also check for a pre-converted CSV
    csv_candidates = [
        os.path.join(raw_dir, 'UCI_Credit_Card.csv'),
        os.path.join(raw_dir, 'default of credit card clients.csv'),
    ]

    df = None
    for path in csv_candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            break

    if df is None:
        for path in xls_candidates:
            if os.path.exists(path):
                df = pd.read_excel(path, header=1)
                break

    if df is None:
        print(f"[uci_credit] ERROR: Could not find data file in {raw_dir}")
        print(f"  Expected one of: {xls_candidates + csv_candidates}")
        return

    # Standardize column names
    target_col = None
    for col in df.columns:
        if 'default' in col.lower():
            target_col = col
            break

    if target_col is None:
        print(f"[uci_credit] ERROR: Could not find target column. Columns: {list(df.columns)}")
        return

    y = df[target_col].astype(int)

    # Drop ID column and target
    drop_cols = [target_col]
    for col in df.columns:
        if col.upper() == 'ID':
            drop_cols.append(col)
    X = df.drop(columns=drop_cols)

    X = encode_categoricals(X)

    save_split('uci_credit', X, y)


# ---------------------------------------------------------------------------
# 5. Online Shoppers Purchasing Intention
#    Source: UCI ML Repository
#    Target: 'Revenue' (True=purchase, False=no purchase)
#    Expected: 12,330 rows, 17 features, ~15.5% positive
# ---------------------------------------------------------------------------
def prepare_online_shoppers():
    raw_dir = os.path.join(RAW, 'online_shoppers')
    csv_path = os.path.join(raw_dir, 'online_shoppers_intention.csv')

    if not os.path.exists(csv_path):
        url = 'https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention.zip'
        download_and_extract(url, raw_dir, "Online Shoppers")

    # Check for the CSV (may be inside a subdirectory after extraction)
    if not os.path.exists(csv_path):
        for root, dirs, files in os.walk(raw_dir):
            for f in files:
                if f.lower() == 'online_shoppers_intention.csv':
                    csv_path = os.path.join(root, f)
                    break

    if not os.path.exists(csv_path):
        print(f"[online_shoppers] ERROR: Could not find online_shoppers_intention.csv in {raw_dir}")
        return

    df = pd.read_csv(csv_path)

    y = df['Revenue'].astype(int)
    X = df.drop(columns=['Revenue'])

    X = encode_categoricals(X)
    X = X.fillna(X.median())

    save_split('online_shoppers', X, y)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
PREPARE_FNS = {
    'bankMarketing': prepare_bank_marketing,
    'booking': prepare_booking,
    'smoking': prepare_smoking,
    'uci_credit': prepare_uci_credit,
    'online_shoppers': prepare_online_shoppers,
}


def main():
    parser = argparse.ArgumentParser(description='Download and preprocess datasets')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=DATASETS,
                        help='Prepare a single dataset (default: all)')
    args = parser.parse_args()

    if args.dataset:
        targets = [args.dataset]
    else:
        targets = DATASETS

    print("Preparing datasets...\n")

    for name in targets:
        PREPARE_FNS[name]()

    print("\nDone. Files saved under data/<dataset>/")


if __name__ == '__main__':
    main()
