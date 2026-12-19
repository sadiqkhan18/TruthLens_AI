import time
import torch
from torchvision.models import efficientnet_b0

print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

model = efficientnet_b0(weights=None).eval()   # weights don't affect speed
model.classifier = torch.nn.Identity()

batch = 16
x = torch.randn(batch, 3, 224, 224)

for threads in (4, 6, 8, 12):
    torch.set_num_threads(threads)
    with torch.inference_mode():
        model(x)                                # warm-up
        start = time.perf_counter()
        for _ in range(3):
            model(x)
        elapsed = time.perf_counter() - start
    print(f"threads={threads:2d}: {3 * batch / elapsed:.1f} images/sec")