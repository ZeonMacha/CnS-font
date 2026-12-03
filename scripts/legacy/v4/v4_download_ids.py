#!/usr/bin/env python3
"""Download cjkvi-ids.txt to the remote machine."""
import urllib.request
import sys
from pathlib import Path

url = "https://raw.githubusercontent.com/cjkvi/cjkvi-ids/master/ids.txt"
out_path = str(Path(__file__).resolve().parents[3] / "inputs" / "data_v2" / "ids.txt")

print(f"Downloading {url} -> {out_path}...")
try:
    urllib.request.urlretrieve(url, out_path)
    print("Done.")
except Exception as e:
    print(f"Error: {e}", file=sys.stderr)
    sys.exit(1)
