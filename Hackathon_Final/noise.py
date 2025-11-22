import os
import cv2
import numpy as np

input_folder = "images/TRAIN"
output_folder = "/home/imadk/Downloads/Hackathon/dataset_noise/TRAIN"
os.makedirs(output_folder, exist_ok=True)

def darken_and_flatten(image, brightness_factor, contrast_factor):
    """
    Darken and reduce contrast of the image.
    brightness_factor: (0–1), lower = darker
    contrast_factor: (0–1), lower = flatter contrast
    """
    img = image.astype(np.float32) / 255.0

    # Apply contrast: pull values toward midgray (0.5)
    img = (img - 0.5) * contrast_factor + 0.5

    # Apply brightness: scale overall intensity
    img = img * brightness_factor

    # Clip and rescale back to uint8
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)

# Walk through all subfolders
for root, _, files in os.walk(input_folder):
    for filename in files:
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            # Randomly choose brightness and contrast for variety
            brightness = np.random.uniform(0.05, 0.1)   # 0.2 = dark, 0.7 = mild
            contrast   = np.random.uniform(0.3, 0.3)   # 0.4 = flat, 0.9 = normal
            img_path = os.path.join(root, filename)
            image = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if image is None:
                continue

            dark_image = darken_and_flatten(image, brightness, contrast)

            # Preserve subfolder structure
            relative_path = os.path.relpath(root, input_folder)
            output_subfolder = os.path.join(output_folder, relative_path)
            os.makedirs(output_subfolder, exist_ok=True)

            output_path = os.path.join(output_subfolder, filename)
            cv2.imwrite(output_path, dark_image)

            print(f"Saved {filename} (brightness={brightness:.2f}, contrast={contrast:.2f})")
