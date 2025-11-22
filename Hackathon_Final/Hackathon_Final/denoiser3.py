import os
import cv2
import numpy as np

# ====== Input root folder (with subfolders) ======
input_root = r"/home/imadk/Downloads/Hackathon/dataset_noise/TRAIN"

# ====== Denoising settings ======
# Adjust these if needed — higher = smoother, lower = sharper
H_LUMA = 10        # Strength for luminance (intensity) noise
H_COLOR = 10       # Strength for color noise
TEMPLATE_WINDOW = 7
SEARCH_WINDOW = 21

def denoise_image(image):
    """
    Denoise a color image while preserving edges.
    Combines Non-Local Means and optional Bilateral filtering.
    """
    denoised = cv2.fastNlMeansDenoisingColored(
        image, None,
        h=H_LUMA, hColor=H_COLOR,
        templateWindowSize=TEMPLATE_WINDOW,
        searchWindowSize=SEARCH_WINDOW
    )
    # Optional: smooth slight blotches without killing edges
    denoised = cv2.bilateralFilter(denoised, d=5, sigmaColor=50, sigmaSpace=50)
    return denoised

# ====== Process all images recursively ======
for root, _, files in os.walk(input_root):
    for filename in files:
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(root, filename)
            image = cv2.imread(path)
            if image is None:
                print(f"⚠️ Skipped unreadable file: {path}")
                continue

            denoised = denoise_image(image)
            cv2.imwrite(path, denoised)  # Overwrite original
            print(f"✅ Denoised: {path}")

print("\n🎉 All images (including subfolders) have been denoised and replaced in:")
print(input_root)
