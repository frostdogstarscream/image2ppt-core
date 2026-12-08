import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import httpx

from product.contracts import intersection
from product.materialize import digest


def test_office_bridge_unpack_streams_from_path_and_bytes(tmp_path):
    """Streaming Office packet unpack supports both Path inputs and in-memory bytes."""
    from product.office_queue import pack, unpack

    src = tmp_path / 'src'
    (src / 'sub').mkdir(parents=True)
    (src / 'a.txt').write_text('alpha', 'utf8')
    (src / 'sub' / 'b.bin').write_bytes(b'\x00\x01\x02\x03' * 512)
    zpath = tmp_path / 'packet.zip'
    pack(src, zpath)

    out_path = tmp_path / 'out_from_path'
    unpack(zpath, out_path)
    out_bytes = tmp_path / 'out_from_bytes'
    unpack(zpath.read_bytes(), out_bytes)

    assert (out_path / 'a.txt').read_text('utf8') == 'alpha'
    assert (out_path / 'sub' / 'b.bin').read_bytes() == (src / 'sub' / 'b.bin').read_bytes()
    assert (out_bytes / 'a.txt').read_text('utf8') == 'alpha'
    assert (out_bytes / 'sub' / 'b.bin').read_bytes() == (src / 'sub' / 'b.bin').read_bytes()
