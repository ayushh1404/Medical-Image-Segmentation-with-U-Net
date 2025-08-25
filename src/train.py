# src/train.py
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MedicalImageDataset
from transforms import get_transforms
from model import UNet2D
from losses import BCEDiceLoss


def train_fn(model, dataloader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0.0

    loop = tqdm(dataloader, leave=False)
    for images, masks in loop:
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    return epoch_loss / len(dataloader)


def valid_fn(model, dataloader, criterion, device):
    model.eval()
    epoch_loss = 0.0

    with torch.no_grad():
        loop = tqdm(dataloader, leave=False)
        for images, masks in loop:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)
            epoch_loss += loss.item()
            loop.set_postfix(val_loss=loss.item())

    return epoch_loss / len(dataloader)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    train_tf, val_tf = get_transforms()
    train_ds = MedicalImageDataset("data/images", "data/masks", transform=train_tf)
    val_ds = MedicalImageDataset("data/images", "data/masks", transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    # Model
    model = UNet2D(in_ch=1, out_ch=1).to(device)

    # Loss + Optimizer
    criterion = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Training loop
    epochs = 20
    for epoch in range(epochs):
        train_loss = train_fn(model, train_loader, optimizer, criterion, device)
        val_loss = valid_fn(model, val_loader, criterion, device)

        print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    torch.save(model.state_dict(), "unet_model.pth")


if __name__ == "__main__":
    main()
