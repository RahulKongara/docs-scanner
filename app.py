import base64
import cv2
import numpy as np
from flask import Flask, request, render_template

from scanner import scan_image

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")
    
    file = request.files.get("photo")
    if not file or file.filename == "":
        return render_template("index.html", error="Choose a photo first.")
    
    data = np.frombuffer(file.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return render_template("index.html", error="That file is not an image.")
    
    result = scan_image(image)
    
    if result is None:
        return render_template(
            "index.html",
            error = "No page found. Use a plain, dark background with all four corners in view.",
        )
    
    ok, png = cv2.imencode(".png", result)
    scan = base64.b64encode(png.tobytes()).decode("ascii")
    return render_template("index.html", scan=scan)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
    
    
