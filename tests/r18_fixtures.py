import base64
import gzip
from io import BytesIO
import json

from PIL import Image


def image_bytes(size=(256, 256), kind="PNG"):
    output = BytesIO()
    Image.new("RGB", size, "#521321").save(output, format=kind)
    return output.getvalue()


def poi_bytes(points):
    payload = gzip.compress(json.dumps({"points": points}).encode(), mtime=0)
    return b'const data="' + base64.b64encode(payload) + b'";'


POINT = {"id": "poi-0123456789", "categoryLabel": "宝箱", "displayName": "测试点位",
         "markerType": "normal", "map": {"lng": 10, "lat": 20}}
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"/>'
