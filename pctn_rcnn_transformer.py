import argparse
import math
import os
import random
from dataclasses import dataclass

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm
from torchvision import transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SpectrogramRegressionDataset(Dataset):
    def __init__(self, csv_path: str, image_dir: str, transform=None):
        self.df = pd.read_csv(csv_path, encoding="utf-8")
        if "file_name" not in self.df.columns or "pctn" not in self.df.columns:
            raise ValueError("CSV 必须包含 file_name 和 pctn 两列")
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_name = str(row["file_name"])
        target = float(row["pctn"])
        image_path = os.path.join(self.image_dir, file_name)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"找不到图像文件: {image_path}")

        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        target_tensor = torch.tensor([target], dtype=torch.float32)
        return image, target_tensor


class ResidualDownsampleBlock(nn.Module):
    """
    每个 block 执行:
    - 主分支: 两层卷积 + BN + ReLU, 并使用 stride=2 完成下采样
    - 残差分支: 1x1 卷积匹配尺寸与通道
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.main(x)
        identity = self.shortcut(x)
        out = out + identity
        out = self.relu(out)
        return out


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class CNNTransformerRegressor(nn.Module):
    def __init__(self, d_model: int = 512, nhead: int = 8, num_encoder_layers: int = 2, ff_dim: int = 1024):
        super().__init__()
        # 224x224x3 -> 224x224x64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # 5 个 block 后输出 7x7x512
        self.blocks = nn.Sequential(
            ResidualDownsampleBlock(64, 64),    # 224 -> 112
            ResidualDownsampleBlock(64, 128),   # 112 -> 56
            ResidualDownsampleBlock(128, 256),  # 56  -> 28
            ResidualDownsampleBlock(256, 512),  # 28  -> 14
            ResidualDownsampleBlock(512, 512),  # 14  -> 7
        )

        # 7x7x512 -> 7x512 (沿宽度聚合)
        self.pool_to_sequence = nn.AdaptiveAvgPool2d((7, 1))
        self.input_proj = nn.Linear(512, d_model)
        self.pos_enc = PositionalEncoding(d_model=d_model, max_len=32)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        self.reg_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)  # [B, 512, 7, 7]
        x = self.pool_to_sequence(x)  # [B, 512, 7, 1]
        x = x.squeeze(-1).transpose(1, 2)  # [B, 7, 512]
        x = self.input_proj(x)  # [B, 7, d_model]
        x = self.pos_enc(x)
        x = self.encoder(x)  # [B, 7, d_model]
        x = x.mean(dim=1)  # 全局序列池化 [B, d_model]
        x = self.reg_head(x)  # [B, 1]
        return x


@dataclass
class TrainConfig:
    csv_path: str
    image_dir: str
    save_path: str
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    seed: int
    num_workers: int


def train_one_epoch(model, loader, criterion, optimizer, device, epoch: int, total_epochs: int):
    model.train()
    running_loss = 0.0
    progress_bar = tqdm(loader, desc=f"Train Epoch {epoch}/{total_epochs}", leave=False)
    for batch_idx, (images, targets) in enumerate(progress_bar, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        preds = model(images)
        loss = criterion(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        progress_bar.set_postfix(loss=f"{loss.item():.6f}")
        print(f"Epoch [{epoch}/{total_epochs}] Batch [{batch_idx}/{len(loader)}] Loss: {loss.item():.6f}")
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    mae_sum = 0.0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        preds = model(images)
        loss = criterion(preds, targets)
        running_loss += loss.item() * images.size(0)
        mae_sum += torch.abs(preds - targets).sum().item()
    mse = running_loss / len(loader.dataset)
    mae = mae_sum / len(loader.dataset)
    return mse, mae


def main(cfg: TrainConfig):
    set_seed(cfg.seed)
    if not torch.cuda.is_available():
        raise EnvironmentError("未检测到可用 GPU(CUDA)。请在 ast_test 环境中确认 CUDA 与 PyTorch GPU 版本可用。")
    device = torch.device("cuda")
    print(f"Using device: {device}")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    dataset = SpectrogramRegressionDataset(
        csv_path=cfg.csv_path,
        image_dir=cfg.image_dir,
        transform=transform,
    )

    dataset_len = len(dataset)
    train_len = int(dataset_len * 0.8)
    val_len = int(dataset_len * 0.1)
    test_len = dataset_len - train_len - val_len
    train_set, val_set, test_set = random_split(
        dataset,
        [train_len, val_len, test_len],
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    use_pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=use_pin_memory,
    )

    model = CNNTransformerRegressor().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    best_val_mse = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        train_mse = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, cfg.epochs)
        val_mse, val_mae = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch [{epoch}/{cfg.epochs}] "
            f"Train MSE: {train_mse:.6f} | Val MSE: {val_mse:.6f} | Val MAE: {val_mae:.6f}"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_mse": best_val_mse,
                    "config": cfg.__dict__,
                },
                cfg.save_path,
            )
            print(f"Saved best model to: {cfg.save_path}")

    test_mse, test_mae = evaluate(model, test_loader, criterion, device)
    print(f"Test Result | MSE: {test_mse:.6f} | MAE: {test_mae:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN + Transformer 图像回归训练脚本")
    parser.add_argument("--csv_path", type=str, default="data_260420_png.csv")
    parser.add_argument("--image_dir", type=str, default="train_spec")
    parser.add_argument("--save_path", type=str, default="pctn_rcnn_transformer.pth")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    config = TrainConfig(
        csv_path=args.csv_path,
        image_dir=args.image_dir,
        save_path=args.save_path,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    main(config)
