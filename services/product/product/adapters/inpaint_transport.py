"""Multipart HTTP transport for the existing Big LaMa service."""
import numpy as np
from PIL import Image


def remote_inpaint(image: np.ndarray, mask: np.ndarray, url: str, timeout: int = 180) -> np.ndarray:
    """Ask a Big-LaMa style service to repair a region. Raises on any failure."""
    import io
    import urllib.request
    import uuid

    def encode(array, mode):
        buffer = io.BytesIO()
        Image.fromarray(array, mode if mode else None).save(buffer, format="PNG")
        return buffer.getvalue()

    image_bytes = encode(image, "RGB")
    mask_bytes = encode((mask.astype(np.uint8) * 255), "L")
    boundary = uuid.uuid4().hex
    body = b""
    for name, payload in (("image", image_bytes), ("mask", mask_bytes)):
        body += b"--" + boundary.encode() + b"\r\n"
        body += f'Content-Disposition: form-data; name="{name}"; filename="{name}.png"\r\n'.encode()
        body += b"Content-Type: image/png\r\n\r\n" + payload + b"\r\n"
    body += b"--" + boundary.encode() + b"--\r\n"
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                 "Content-Length": str(len(body))},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return np.array(Image.open(io.BytesIO(response.read())).convert("RGB"))
