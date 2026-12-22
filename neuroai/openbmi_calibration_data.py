"""Previously unscored OpenBMI session-two online runs, separate v3.2 cache.

These are new recordings of known participants; no independent-subject claim.
"""
from pathlib import Path
import argparse
from . import openbmi_online_data as online

AUDIT=tuple(range(25,41))
TEST=tuple(range(41,49))
PEOPLE=AUDIT+TEST
CACHE=Path("data/openbmi_v32_online")

def acquire(cache=CACHE,workers=12):
    online.acquire(cache,workers,PEOPLE)

def load(cache,p,expected=None):
    return online.load(cache,p,expected,PEOPLE)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=CACHE)
    p.add_argument("--workers",type=int,default=12)
    a=p.parse_args();acquire(a.cache,a.workers)

if __name__=="__main__":main()
