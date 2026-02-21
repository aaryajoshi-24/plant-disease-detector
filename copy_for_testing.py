import os, shutil, random

# Source folders (from your dataset)
healthy_src = "dataset/valid/Healthy"
diseased_src = "dataset/valid/Diseased"

# Destination folder (your TestingImage folder)
dest_folder = "TestingImage"
os.makedirs(dest_folder, exist_ok=True)

# Copy 100 random healthy images
healthy_imgs = random.sample(os.listdir(healthy_src), 100)
for img in healthy_imgs:
    shutil.copy(os.path.join(healthy_src, img), dest_folder)

# Copy 100 random diseased images
diseased_imgs = random.sample(os.listdir(diseased_src), 100)
for img in diseased_imgs:
    shutil.copy(os.path.join(diseased_src, img), dest_folder)

print("✅ Copied 100 Healthy and 100 Diseased images successfully!")
print(f"All files are now in: {dest_folder}")
