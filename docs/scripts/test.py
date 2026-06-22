import os
import torch

# Forces PyTorch to only see the second GPU
# print(os.environ.keys())
print(torch.cuda.is_available())
