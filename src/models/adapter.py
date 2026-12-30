"""Bước 3 - Nhánh 1: DINOv2 (đóng băng) + Adapter -> Logit Map 1 kênh 256x256.

Ảnh 518x518 -> DINOv2 ViT-B/14 -> đặc trưng 37x37x768.
LƯU Ý: 256x256 KHÔNG phải đầu ra tự nhiên của DINOv2, mà do Adapter
nội suy (bilinear) 37 -> 74 -> 148 -> 256, xen kẽ các lớp conv.

head_type="adapter": dùng 4 tầng đặc trưng (block 3, 6, 9, 12).
head_type="linear" : linear probe trên tầng cuối, làm mốc sàn để so sánh.

Chạy kiểm tra (từ thư mục gốc repo):  python -m src.models.adapter
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LAYERS = [2, 5, 8, 11]  # chỉ số từ 0, tức block 3, 6, 9, 12
EMBED_DIM = 768


def load_dinov2(name="dinov2_vitb14"):
    return torch.hub.load("facebookresearch/dinov2", name)


def conv_block(c_in, c_out, k):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
        nn.GroupNorm(8, c_out),
        nn.GELU(),
    )


class AdapterHead(nn.Module):
    def __init__(self, logit_size=256):
        super().__init__()
        self.logit_size = logit_size
        # conv 1x1 = MLP theo từng vị trí: lọc và nén kênh
        self.proj = nn.ModuleList(conv_block(EMBED_DIM, 128, 1) for _ in LAYERS)
        self.fuse = conv_block(128 * len(LAYERS), 256, 1)
        self.up1 = conv_block(256, 128, 3)
        self.up2 = conv_block(128, 64, 3)
        self.out = nn.Conv2d(64, 1, 1)
        nn.init.constant_(self.out.bias, -2.0)  # polyp chiếm ít diện tích: bắt đầu từ xác suất ~12% cho ổn định

    @staticmethod
    def _resize(x, size):
        return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)

    def forward(self, feats):
        x = torch.cat([p(f) for p, f in zip(self.proj, feats)], dim=1)
        x = self.fuse(x)                               # 37x37
        x = self.up1(self._resize(x, 74))
        x = self.up2(self._resize(x, 148))
        x = self._resize(x, self.logit_size)
        return self.out(x)


class LinearHead(nn.Module):
    def __init__(self, logit_size=256):
        super().__init__()
        self.logit_size = logit_size
        self.out = nn.Conv2d(EMBED_DIM, 1, 1)
        nn.init.constant_(self.out.bias, -2.0)

    def forward(self, feats):
        return AdapterHead._resize(self.out(feats[-1]), self.logit_size)


class DinoAdapter(nn.Module):
    """Chỉ self.head được train. Khi lưu checkpoint: model.head.state_dict()."""

    def __init__(self, head_type="adapter", logit_size=256,
                 backbone_name="dinov2_vitb14", backbone=None):
        super().__init__()
        if head_type not in ("adapter", "linear"):
            raise ValueError(f"head_type không hợp lệ: {head_type}")
        self.backbone = backbone if backbone is not None else load_dinov2(backbone_name)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.head = (AdapterHead if head_type == "adapter" else LinearHead)(logit_size)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # DINOv2 luôn ở chế độ eval
        return self

    def forward(self, x):
        """x: [B, 3, 518, 518] đã chuẩn hóa ImageNet -> logit [B, 1, 256, 256]."""
        if x.shape[-1] % 14 or x.shape[-2] % 14:
            raise ValueError(f"Cạnh ảnh phải chia hết cho 14, nhận {tuple(x.shape)}")
        with torch.no_grad():
            feats = self.backbone.get_intermediate_layers(x, n=LAYERS, reshape=True, norm=True)
        return self.head(feats)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for head_type in ("adapter", "linear"):
        model = DinoAdapter(head_type).to(device).train()
        x = torch.randn(2, 3, 518, 518, device=device)
        with torch.autocast(device, enabled=device == "cuda", dtype=torch.float16):
            y = model(x)
        y.float().mean().backward()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert y.shape == (2, 1, 256, 256), y.shape
        assert not model.backbone.training
        assert all(p.grad is None for p in model.backbone.parameters())
        assert all(p.grad is not None for p in model.head.parameters())
        print(f"[{head_type}] output {tuple(y.shape)} | tham số train: {n_train:,} | OK")
    if device == "cuda":
        print(f"VRAM đỉnh: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
