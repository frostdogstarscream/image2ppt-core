"""Model protocol primitives shared by current and historical clients."""
import base64
from pathlib import Path
class PipelineError(RuntimeError):
    pass

def image_part(path):
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' +
        base64.b64encode(Path(path).read_bytes()).decode('ascii')}}
