import os
import numpy as np
from PIL import Image
from tensorflow.keras import layers, models, optimizers

# === Dataset Path ===
DATASET_DIR = "data"
IMG_SIZE = 64

# === Load Dataset ===
def load_images():
    images = []
    for folder in ["benign", "malicious"]:
        path = os.path.join(DATASET_DIR, folder)
        for file in os.listdir(path):
            if file.endswith(".png"):
                img = Image.open(os.path.join(path, file)).convert("L").resize((IMG_SIZE, IMG_SIZE))
                img_array = np.array(img) / 127.5 - 1.0  # normalize -1 to 1
                images.append(img_array)
    return np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1)

print("📂 Loading images...")
X_train = load_images()
print("✅ Dataset loaded:", X_train.shape)

# === Build Generator ===
def build_generator():
    model = models.Sequential([
        layers.Dense(8*8*256, input_dim=100),
        layers.Reshape((8, 8, 256)),
        layers.Conv2DTranspose(128, (4,4), strides=(2,2), padding='same', activation='relu'),
        layers.Conv2DTranspose(64, (4,4), strides=(2,2), padding='same', activation='relu'),
        layers.Conv2DTranspose(1, (4,4), strides=(2,2), padding='same', activation='tanh')
    ])
    return model

# === Build Discriminator ===
def build_discriminator():
    model = models.Sequential([
        layers.Conv2D(64, (3,3), strides=(2,2), padding='same', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        layers.LeakyReLU(0.2),
        layers.Conv2D(128, (3,3), strides=(2,2), padding='same'),
        layers.LeakyReLU(0.2),
        layers.Flatten(),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

# === Combine Models ===
generator = build_generator()
discriminator = build_discriminator()
discriminator.compile(loss='binary_crossentropy', optimizer=optimizers.Adam(0.0002, 0.5))

z = layers.Input(shape=(100,))
img = generator(z)
discriminator.trainable = False
valid = discriminator(img)
combined = models.Model(z, valid)
combined.compile(loss='binary_crossentropy', optimizer=optimizers.Adam(0.0002, 0.5))

# === Training Loop ===
EPOCHS = 3000
BATCH_SIZE = 32

for epoch in range(EPOCHS):
    idx = np.random.randint(0, X_train.shape[0], BATCH_SIZE)
    real_imgs = X_train[idx]
    noise = np.random.normal(0, 1, (BATCH_SIZE, 100))
    gen_imgs = generator.predict(noise)

    d_loss_real = discriminator.train_on_batch(real_imgs, np.ones((BATCH_SIZE, 1)))
    d_loss_fake = discriminator.train_on_batch(gen_imgs, np.zeros((BATCH_SIZE, 1)))
    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

    noise = np.random.normal(0, 1, (BATCH_SIZE, 100))
    g_loss = combined.train_on_batch(noise, np.ones((BATCH_SIZE, 1)))

    if epoch % 500 == 0:
        print(f"Epoch {epoch} | D loss: {d_loss:.4f}, G loss: {g_loss:.4f}")
        generator.save(f"qr_generator_epoch{epoch}.h5")

print("✅ Training completed!")
generator.save("final_qr_generator.h5")
