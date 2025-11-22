import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

# ===== Dataset =====
class ImageFolderDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.files = []
        for root, _, filenames in os.walk(folder):
            for f in filenames:
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.files.append(os.path.join(root, f))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

# ===== Model =====
class ZeroDCE(nn.Module):
    def __init__(self, num_iterations=8):
        super(ZeroDCE, self).__init__()
        self.num_iterations = num_iterations
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(32, num_iterations * 3, 3, padding=1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        feat = F.relu(self.conv1(x))
        feat = F.relu(self.conv2(feat))
        feat = F.relu(self.conv3(feat))
        curves = torch.tanh(self.conv4(feat))

        B, _, H, W = curves.shape
        curves = curves.reshape(B, self.num_iterations, 3, H, W)

        enhanced = x
        for i in range(self.num_iterations):
            alpha = curves[:, i, :, :, :]
            enhanced = enhanced + alpha * (enhanced - enhanced**2)
        return enhanced, curves

# ===== Losses =====
def spatial_consistency_loss(input_img, enhanced_img):
    grad_input_x = input_img[:, :, :, :-1] - input_img[:, :, :, 1:]
    grad_enh_x   = enhanced_img[:, :, :, :-1] - enhanced_img[:, :, :, 1:]
    grad_input_y = input_img[:, :, :-1, :] - input_img[:, :, 1:, :]
    grad_enh_y   = enhanced_img[:, :, :-1, :] - enhanced_img[:, :, 1:, :]
    return torch.mean(torch.abs(grad_input_x - grad_enh_x)) + \
           torch.mean(torch.abs(grad_input_y - grad_enh_y))

def exposure_loss(enhanced_img, target_mean=0.6):
    mean_val = torch.mean(enhanced_img, dim=(1,2,3))
    return torch.mean((mean_val - target_mean) ** 2)

def color_constancy_loss(img):
    r, g, b = img[:,0,:,:], img[:,1,:,:], img[:,2,:,:]
    return torch.mean(torch.abs(r-g)) + torch.mean(torch.abs(r-b)) + torch.mean(torch.abs(g-b))

def illumination_smoothness_loss(curves):
    loss_w = torch.mean(torch.abs(curves[:,:,:,:, :-1] - curves[:,:,:,:, 1:]))
    loss_h = torch.mean(torch.abs(curves[:,:,:,:-1, :] - curves[:,:,: ,1:, :]))
    return loss_w + loss_h

# ===== Data setup =====
device = "cuda" if torch.cuda.is_available() else "cpu"
test_dir = r"/home/imadk/Downloads/Hackathon/dataset_noise/TEST"
train_dir = r"/home/imadk/Downloads/Hackathon/dataset_noise/TRAIN"

transform = transforms.Compose([transforms.ToTensor()])
dataset = ImageFolderDataset(train_dir, transform=transform)
dataloader = DataLoader(dataset, batch_size=min(12, len(dataset)), shuffle=True)

# ===== Model & optimizer =====
model = ZeroDCE(num_iterations=8).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# ===== Load existing weights if available =====
weights_path = "model_weights2.pth"
if os.path.exists(weights_path):
    model.load_state_dict(torch.load(weights_path, map_location=device))
    print(f"🔁 Loaded pretrained weights from {weights_path}")
else:
    print("⚠️ No existing weights found. Starting training from scratch.")

# ===== Directory for saving training results =====
training_output_dir = "/home/imadk/Downloads/Hackathon/model_training"
os.makedirs(training_output_dir, exist_ok=True)

# ===== Training loop =====
num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    total_loss = 0.0

    for batch_idx, images in enumerate(dataloader):
        images = images.to(device)

        enhanced, curves = model(images)
        loss_s = spatial_consistency_loss(images, enhanced)
        loss_e = exposure_loss(enhanced)
        loss_c = color_constancy_loss(enhanced)
        loss_i = illumination_smoothness_loss(curves)

        # Combined loss with paper weights
        loss = 10.0* loss_s + loss_e + loss_c + 200*loss_i

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.4f}")

    # ===== Save enhanced training images for visualization =====
    model.eval()
    with torch.no_grad():
        batch_saved = False
        for batch_idx, images in enumerate(dataloader):
            images = images.to(device)
            enhanced, _ = model(images)
            enhanced = torch.clamp(enhanced, 0, 1)

            os.makedirs(training_output_dir, exist_ok=True)
            for i, img_tensor in enumerate(enhanced):
                filename = f"epoch_{epoch+1:03d}_train_enhanced_batch{batch_idx:02d}_{i:02d}.jpeg"
                full_path = os.path.join(training_output_dir, filename)
                save_image(img_tensor, full_path)
            print(f"🖼️ Saved {len(enhanced)} enhanced training images to {training_output_dir} (epoch {epoch+1})")
            batch_saved = True
            break  # only save first batch
        if not batch_saved:
            print("⚠️ No training images saved this epoch (check dataloader).")

    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0:
        torch.save(model.state_dict(), "model_weights2.pth")
        print("💾 Saved checkpoint -> model_weights2.pth")

# ===== Final save =====
torch.save(model.state_dict(), "model_weights.pth")
print("✅ Final model saved as model_weights.pth")

# ===== Inference =====
test_dataset = ImageFolderDataset(test_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=min(10, len(test_dataset)), shuffle=False)

save_path = "/home/imadk/Downloads/Hackathon/enhance_result"
os.makedirs(save_path, exist_ok=True)

model.eval()
with torch.no_grad():
    for idx, images in enumerate(test_loader):
        # compute start and end indices for this batch
        start_idx = idx * test_loader.batch_size
        end_idx = min(start_idx + test_loader.batch_size, len(test_dataset))
        batch_filenames = test_dataset.files[start_idx:end_idx]

        images = images.to(device)
        enhanced, _ = model(images)
        enhanced = torch.clamp(enhanced, 0, 1)

        for i, img_tensor in enumerate(enhanced):
            # get the original filename (without directory)
            orig_filename = os.path.basename(batch_filenames[i])
            output_path = os.path.join(save_path, orig_filename)
            save_image(img_tensor, output_path)

        print(f"Saved batch {idx+1} / {len(test_loader)}")
