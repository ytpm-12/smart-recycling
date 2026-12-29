import platform
import sys
from importlib.metadata import version, PackageNotFoundError

print("OS:", platform.platform())
print("Python:", sys.version)
for p in ["torch", "torchvision", "ultralytics", "opencv-python", "streamlit", "streamlit-webrtc"]:
    try:
        print(p, version(p))
    except PackageNotFoundError:
        print(p, "NOT INSTALLED")
try:
    import torch
    print("CUDA available:", torch.cuda.is_available())
    print("PyTorch CUDA build:", torch.version.cuda)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(i, props.name, f"{props.total_memory / 2**30:.1f} GiB VRAM")
        print("CUDA tensor smoke test:", torch.ones(1, device="cuda").item())
except Exception as exc:
    print("PyTorch/CUDA check failed:", exc)
