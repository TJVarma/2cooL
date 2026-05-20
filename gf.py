import torch, torchvision, torchaudio
print("torch:", torch.__version__, "| CUDA avail:", torch.cuda.is_available(), "| CUDA runtime:", getattr(torch.version, "cuda", None))
print("torchvision:", torchvision.__version__, "| torchaudio:", torchaudio.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))