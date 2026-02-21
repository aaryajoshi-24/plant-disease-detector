import os, shutil   # For handling folders and copying files

# Paths of original dataset
base_train = "dataset/Tomato/train"
base_val = "dataset/Tomato/val"

# Destination folders for organized data
dest_train_healthy  = "dataset/train/Healthy"
dest_train_diseased = "dataset/train/Diseased"
dest_val_healthy    = "dataset/valid/Healthy"
dest_val_diseased   = "dataset/valid/Diseased"

# Create destination folders if not present
os.makedirs(dest_train_healthy, exist_ok=True)
os.makedirs(dest_train_diseased, exist_ok=True)
os.makedirs(dest_val_healthy, exist_ok=True)
os.makedirs(dest_val_diseased, exist_ok=True)

# Function to copy all images from source to destination
def move_images(src_folder, dest_folder):
    for file in os.listdir(src_folder):
        shutil.copy(os.path.join(src_folder, file), dest_folder)

# Copy training images
move_images(os.path.join(base_train, "Tomato___Healthy"), dest_train_healthy)
move_images(os.path.join(base_train, "Tomato___Early_blight"), dest_train_diseased)
move_images(os.path.join(base_train, "Tomato___Late_blight"), dest_train_diseased)

# Copy validation images
move_images(os.path.join(base_val, "Tomato___Healthy"), dest_val_healthy)
move_images(os.path.join(base_val, "Tomato___Early_blight"), dest_val_diseased)
move_images(os.path.join(base_val, "Tomato___Late_blight"), dest_val_diseased)

print("✅ Dataset organized into Healthy & Diseased!")  # Success message
