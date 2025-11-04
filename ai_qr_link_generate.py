import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import hashlib

# === Step 1: Load your trained generator model ===
generator = load_model("final_qr_generator.h5")

# === Step 2: Function to convert any link → numeric vector ===
def link_to_vector(link, vector_size=100):
    # Hash the link to a unique fixed-length string
    hash_digest = hashlib.sha256(link.encode()).hexdigest()
    
    # Convert hash into integers (0–255)
    byte_vals = [int(hash_digest[i:i+2], 16) for i in range(0, len(hash_digest), 2)]
    
    # Repeat or trim to match vector_size (100)
    while len(byte_vals) < vector_size:
        byte_vals.extend(byte_vals)
    byte_vals = byte_vals[:vector_size]

    # Normalize to (-1, 1)
    vector = np.array(byte_vals) / 127.5 - 1
    return vector.reshape(1, vector_size)

# === Step 3: Input link from user ===
user_link = input("🔗 Enter your link: ")

# === Step 4: Convert link to vector ===
link_vector = link_to_vector(user_link)

# === Step 5: Generate AI-based QR-like image ===
gen_img = generator.predict(link_vector)[0]

# === Step 6: Convert output (-1,1) → (0,255) grayscale ===
gen_img = ((gen_img + 1) * 127.5).astype(np.uint8).reshape(64, 64)

# === Step 7: Save and show the image ===
output_name = "ai_qr_link.png"
Image.fromarray(gen_img, 'L').save(output_name)
print(f"✅ QR-like image generated and saved as {output_name} for link: {user_link}")
