"""Downloads the ULB credit card fraud dataset (Kaggle: mlg-ulb/creditcardfraud).
Run: python data/fetch_data.py
If the mirror is down, download creditcard.csv from Kaggle and place it in data/."""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
dest = Path(__file__).parent / "creditcard.csv"
if not dest.exists():
    print("Downloading ~150 MB ...")
    urllib.request.urlretrieve(URL, dest)
print("OK:", dest, dest.stat().st_size // 1_000_000, "MB")
