import io
import cv2
import numpy as np
from flask import Flask, request, send_file

from scanner import scan_image

app = Flask(__name__)

FORM = """
<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<h2>Dox Scanner</h2>
<form method="post" enctype="multipart/form-data">
    <input type="file" name="photo" accept="image/*" capture="environment">
    <button>Scan</button>
</form>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return FORM
    
    data = np.frombuffer(request.files["photo"].read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return "<p>That file is not an image.</p>" + FORM
    
    result = scan_image(image)
    if result is None:
        return "<p>No page found. Try a plain, dark background.</p>" + FORM
    
    ok, png = cv2.imencode(".png", result)
    return send_file(io.BytesIO(png.tobytes()), mimetype="image/png")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
    
    
