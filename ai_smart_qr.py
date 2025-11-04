import qrcode
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
import numpy as np
from tensorflow.keras.models import load_model
import hashlib

# Load AI generator
generator = load_model("final_qr_generator.h5")

def link_to_vector(link, vector_size=100):
    hash_digest = hashlib.sha256(link.encode()).hexdigest()
    byte_vals = [int(hash_digest[i:i+2], 16) for i in range(0, len(hash_digest), 2)]
    while len(byte_vals) < vector_size:
        byte_vals.extend(byte_vals)
    byte_vals = byte_vals[:vector_size]
    vector = np.array(byte_vals) / 127.5 - 1
    return vector.reshape(1, vector_size)

# Get link from user
user_link = input("🔗 Enter your link: ")

# Generate real scannable QR
qr = qrcode.QRCode(
    version=2,
    error_correction=qrcode.constants.ERROR_CORRECT_H,
    box_size=10,
    border=4,
)
qr.add_data(user_link)
qr.make(fit=True)
qr_img = qr.make_image(fill_color="black", back_color="white").convert("L")

# AI enhancement
link_vector = link_to_vector(user_link)
ai_texture = generator.predict(link_vector)[0]
ai_texture = ((ai_texture + 1) * 127.5).astype(np.uint8).reshape(64, 64)
ai_img = Image.fromarray(ai_texture, 'L').resize(qr_img.size)

# Merge QR with AI texture
blended = Image.blend(qr_img, ai_img, alpha=0.3)
blended = blended.filter(ImageFilter.SMOOTH_MORE)

# Save and show
blended.save("ai_smart_qr.png")
print(f"✅ Smart AI QR generated as ai_smart_qr.png for {user_link}")
