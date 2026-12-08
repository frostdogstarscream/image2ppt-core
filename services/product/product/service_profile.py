"""Business API client. Windows profiles contain generated service tokens only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import httpx


def save_profile(path, profile):
    import win32crypt
    allowed={'url','business_token','office_token','task','tunnel_pid','worker_pid'}
    if set(profile)-allowed:raise ValueError('runtime profiles only store generated service access configuration')
    blob=json.dumps(profile).encode('utf8')
    encrypted=win32crypt.CryptProtectData(blob,'Image2PPT service access',None,None,None,0)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(encrypted)


def load_profile(path):
    import win32crypt
    data=win32crypt.CryptUnprotectData(Path(path).read_bytes(),None,None,None,0)[1]
    return json.loads(data.decode('utf8'))
