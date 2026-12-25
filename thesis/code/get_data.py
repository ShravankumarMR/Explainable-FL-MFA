"""Downloads the CMU keystroke benchmark (Killourhy and Maxion, 2009) to thesis/data/cmu.csv."""
import os
import urllib.request

URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cmu.csv")

if __name__ == "__main__":
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    if not os.path.exists(DEST):
        urllib.request.urlretrieve(URL, DEST)
    print("data file:", os.path.abspath(DEST), os.path.getsize(DEST), "bytes")
