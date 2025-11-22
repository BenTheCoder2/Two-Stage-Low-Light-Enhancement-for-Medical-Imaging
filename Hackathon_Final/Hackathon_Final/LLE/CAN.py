from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torchvision.models import vgg16, VGG16_Weights
import os


# ==============================================================
#  Model Components
# ==============================================================

class CoarseNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(CoarseNet, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, out_channels, 3, stride=1, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ContextualAttention(nn.Module):
    def __init__(self, ksize=3, stride=1, fuse=True):
        super(ContextualAttention, self).__init__()
        self.ksize = ksize
        self.stride = stride
        self.fuse = fuse

    def forward(self, f, mask):
        B, C, H, W = f.size()
        f = F.interpolate(f, size=(32, 32), mode="bilinear", align_corners=False)
        mask = F.interpolate(mask, size=(32, 32), mode="nearest")

        f_flat = f.view(B, C, -1)
        attention = torch.bmm(f_flat.transpose(1, 2), f_flat)
        attention = F.softmax(attention, dim=-1)
        out = torch.bmm(f_flat, attention.transpose(1, 2)).view(B, C, 32, 32)

        mask = mask.expand_as(f)
        out = mask * f + (1 - mask) * out
        return F.interpolate(out, size=(256, 256), mode="bilinear", align_corners=False)


class CANRefinement(nn.Module):
    def __init__(self, in_channels=3):
        super(CANRefinement, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, 3, padding=1)
        self.relu = nn.ReLU()
        self.attention = ContextualAttention()
        self.conv2 = nn.Conv2d(64, in_channels, 3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mask, iterations=1):
        out = x
        for _ in range(iterations):
            feat = self.relu(self.conv1(out))
            out = self.attention(feat, mask)
            out = self.sigmoid(self.conv2(out))
        return out


class ContextualAttentionNetwork(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(ContextualAttentionNetwork, self).__init__()
        self.coarse = CoarseNet(in_channels, out_channels)
        self.refine = CANRefinement(out_channels)

    def forward(self, x, mask):
        coarse_out = self.coarse(x)
        refined_out = self.refine(coarse_out, mask)
        # Skip connection for faster convergence
        return torch.clamp(coarse_out + refined_out, 0, 1)


# ==============================================================
#  Loss Functions
# ==============================================================

l1_loss = nn.L1Loss()

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.vgg_layers = nn.Sequential(*list(vgg)[:16]).eval()
        for p in self.vgg_layers.parameters():
            p.requires_grad = False
    def forward(self, x, y):
        return l1_loss(self.vgg_layers(x), self.vgg_layers(y))


# ==============================================================
#  Dataset
# ==============================================================

class PairedFolderDataset(Dataset):
    def __init__(self, input_dir, target_dir, transform=None):
        self.input_dir = input_dir
        self.target_dir = target_dir
        self.transform = transform

        input_files = set(os.listdir(input_dir))
        target_files = set(os.listdir(target_dir))
        common_files = sorted(list(input_files.intersection(target_files)))

        if not common_files:
            raise ValueError("No matching filenames found between input_dir and target_dir.")
        self.filenames = [f for f in common_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"Loaded {len(self.filenames)} paired images.")

    def __len__(self): return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        x = Image.open(os.path.join(self.input_dir, fname)).convert("RGB")
        y = Image.open(os.path.join(self.target_dir, fname)).convert("RGB")
        if self.transform:
            x, y = self.transform(x), self.transform(y)
        C, H, W = x.shape
        mask = torch.ones(1, H, W)
        # Randomized mask region
        top = torch.randint(0, H // 2, (1,)).item()
        left = torch.randint(0, W // 2, (1,)).item()
        mask[:, top:top + H // 2, left:left + W // 2] = 0
        return x, y, mask


# ==============================================================
#  Training Config
# ==============================================================

batch_size = 4
lr = 3e-4
epochs = 100  # continue training past 50
use_perceptual = True

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor()
])

dataset = PairedFolderDataset(
    "/home/imadk/Downloads/Hackathon/enhance_result",
    "/home/imadk/Downloads/Hackathon/images/TEST",
    transform
)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

can = ContextualAttentionNetwork().to(device)
optimizer = optim.Adam(can.parameters(), lr=lr)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
percep_loss = PerceptualLoss().to(device)


# ==============================================================
#  Checkpoint Resume Logic
# ==============================================================

save_dir = "/home/imadk/Downloads/Hackathon/checkpoint1"
output_dir = "/home/imadk/Downloads/Hackathon/outputs"
os.makedirs(save_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

checkpoint_path = os.path.join(save_dir, "can_epoch_050.pth")
if os.path.exists(checkpoint_path):
    print(f"🔄 Loading checkpoint from {checkpoint_path} ...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    can.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    print(f"✅ Resumed from epoch {start_epoch} (loss={checkpoint['loss']:.4f})")
else:
    print("⚠️ No checkpoint found — starting from scratch.")
    start_epoch = 0


# ==============================================================
#  Training Loop
# ==============================================================



for epoch in range(start_epoch, epochs):
    can.train()
    total_loss = 0.0

    for i, (x, y, mask) in enumerate(loader):
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        optimizer.zero_grad()
        out = can(x, mask)
        loss_recon = l1_loss(out, y)
        loss_percep = percep_loss(out, y) if use_perceptual else 0
        loss = loss_recon + 0.05 * loss_percep
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if i % 20 == 0:
            print(f"Batch {i}/{len(loader)} - Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/{epochs} - Avg Loss: {avg_loss:.4f}")
    scheduler.step()

    # Save checkpoint every 5 epochs
    if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
        ckpt = os.path.join(save_dir, f"can_epoch_{epoch+1:03d}_resume.pth")
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': can.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss
        }, ckpt)
        print(f"💾 Saved checkpoint -> {ckpt}")

    # Save sample outputs
    can.eval()
    with torch.no_grad():
        x, y, mask = next(iter(loader))
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        out = can(x, mask)
        out = torch.clamp(out, 0, 1)
        out_dir = os.path.join(output_dir, f"epoch_{epoch+1:03d}")
        os.makedirs(out_dir, exist_ok=True)
        for i in range(min(len(out), 8)):
            save_image(torch.cat([x[i], out[i], y[i]], dim=2),
                       os.path.join(out_dir, f"compare_{i+1:02d}.png"))
        print(f"🖼️ Saved sample outputs -> {out_dir}")
