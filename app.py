import os
import hashlib
import numpy as np
import qrcode
from PIL import Image, ImageFilter
from flask import Flask, render_template_string, request
from tensorflow.keras.models import load_model

# --- Flask setup ---
app = Flask(__name__)
os.makedirs("static/generated", exist_ok=True)
os.makedirs("static/uploads", exist_ok=True)

# --- Load AI model ---
generator = load_model("final_qr_generator.h5")

# --- Convert link into numeric vector ---
def link_to_vector(link, vector_size=100):
    hash_digest = hashlib.sha256(link.encode()).hexdigest()
    byte_vals = [int(hash_digest[i:i+2], 16) for i in range(0, len(hash_digest), 2)]
    while len(byte_vals) < vector_size:
        byte_vals.extend(byte_vals)
    byte_vals = byte_vals[:vector_size]
    vector = np.array(byte_vals) / 127.5 - 1
    return vector.reshape(1, vector_size)

# --- FRONTEND HTML ---
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AI QR Generator | Tech Empire</title>
  <style>
    body {
      font-family: 'Poppins', sans-serif;
      background: linear-gradient(135deg, #3b82f6, #1e3a8a);
      color: white;
      text-align: center;
      padding: 40px;
    }
    .container {
      background: rgba(255,255,255,0.1);
      padding: 30px;
      border-radius: 20px;
      display: inline-block;
      box-shadow: 0 0 20px rgba(0,0,0,0.3);
    }
    input[type=text], input[type=file] {
      width: 80%;
      padding: 10px;
      margin: 10px;
      border-radius: 8px;
      border: none;
    }
    button {
      padding: 10px 20px;
      border: none;
      border-radius: 8px;
      background-color: #10b981;
      color: white;
      cursor: pointer;
      transition: 0.3s;
    }
    button:hover { background-color: #059669; }
    img {
      margin-top: 20px;
      border-radius: 10px;
      border: 4px solid white;
      width: 250px;
    }
    .download-btn {
      display: inline-block;
      background-color: #2563eb;
      color: white;
      padding: 10px 20px;
      border-radius: 10px;
      margin-top: 15px;
      text-decoration: none;
    }
    .download-btn:hover { background-color: #1e40af; }
  </style>
</head>
<body>
  <h1>🤖 Tech Empire AI QR Generator</h1>
  <div class="container">
    <form method="POST" action="/" enctype="multipart/form-data">
      <input type="text" name="link" placeholder="Enter your link..." required><br>
      <label>Add Logo (optional):</label><br>
      <input type="file" name="logo" accept="image/*"><br>
      <button type="submit">Generate QR</button>
    </form>

    {% if qr_path %}
    <div>
      <h3>✅ QR Generated Successfully</h3>
      <img src="{{ qr_path }}" alt="AI QR">
      <br>
      <!-- 🧩 Auto-refresh after download -->
      <a href="{{ qr_path }}" download="AI_QR_TechEmpire.png" 
         class="download-btn"
         onclick="setTimeout(() => { window.location.href='/' }, 1500)">
         Download QR
      </a>
    </div>
    {% endif %}
  </div>
</body>
</html>
"""

# --- Backend logic ---
@app.route("/", methods=["GET", "POST"])
def generate_qr():
    if request.method == "POST":
        link = request.form.get("link")
        logo_file = request.files.get("logo")

        # Step 1: Generate base QR
        qr = qrcode.QRCode(
            version=2,
            error_correction=qrcode.constants.ERROR_CORRECT_H,
            box_size=10,
            border=4
        )
        qr.add_data(link)
        qr.make(fit=True)
        qr_img = qr.make_image(fill_color="black", back_color="white").convert("L")

        # Step 2: AI texture
        vector = link_to_vector(link)
        ai_texture = generator.predict(vector)[0]
        ai_texture = ((ai_texture + 1) * 127.5).astype(np.uint8).reshape(64, 64)
        ai_img = Image.fromarray(ai_texture, "L").resize(qr_img.size)
        final_qr = Image.blend(qr_img, ai_img, alpha=0.25).filter(ImageFilter.SMOOTH_MORE)

        # Step 3: Add logo
        if logo_file and logo_file.filename != "":
            logo_path = os.path.join("static/uploads", logo_file.filename)
            logo_file.save(logo_path)
            logo = Image.open(logo_path).convert("RGBA")
            logo_size = final_qr.size[0] // 5
            logo = logo.resize((logo_size, logo_size))
            pos = ((final_qr.size[0]-logo_size)//2, (final_qr.size[1]-logo_size)//2)
            final_qr = final_qr.convert("RGBA")
            final_qr.paste(logo, pos, mask=logo)

        # Step 4: Save output
        qr_output = f"static/generated/ai_qr_{hash(link)}.png"
        final_qr.save(qr_output)

        return render_template_string(HTML_PAGE, qr_path=qr_output)

    return render_template_string(HTML_PAGE)

if __name__ == "__main__":
    app.run(debug=True)
