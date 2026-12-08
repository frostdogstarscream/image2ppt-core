import json
from .materialize import write
"""Model protocol primitives shared by current and historical clients."""
import base64
from pathlib import Path
class PipelineError(RuntimeError):
    pass

def image_part(path):
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' +
        base64.b64encode(Path(path).read_bytes()).decode('ascii')}}


def save_reply(file,data,key):
    encoded=json.dumps(data,ensure_ascii=False)
    if key and key in encoded:raise PipelineError('credential_echo_rejected')
    if len(encoded)>4_000_000:raise ValueError('model response too large')
    write(file,data)


def parse_reply(data):
    if data['finish_reason'] not in ('stop',None):raise ValueError('model response truncated; original receipt retained')
    try:return json.loads(data['content'].strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip())
    except (ValueError,RecursionError):raise ValueError('model response is not JSON; original receipt retained') from None
