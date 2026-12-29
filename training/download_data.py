"""Download Churn_Modelling.csv into data/ and verify its checksum."""
import hashlib
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/sharmaroshan/"
    "Churn-Modelling-Dataset/master/Churn_Modelling.csv"
)
SHA256 = "3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0"
TARGET = Path(__file__).resolve().parent.parent / "data" / "Churn_Modelling.csv"


def main():
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print(f"Already downloaded: {TARGET}")
        return
    with urllib.request.urlopen(URL, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("Checksum mismatch: the file at the source has changed.")
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_bytes(content)
    print(f"Saved {TARGET}")


if __name__ == "__main__":
    main()
