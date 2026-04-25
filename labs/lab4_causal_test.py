import torch
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.layers import gMLPBlock

def check_causality():
    B, N, D = 1, 20, 64
    model = gMLPBlock(N, D, D*4).eval()
    
    x1 = torch.randn(B, N, D)
    x2 = x1.clone()
    x2[:, 10:, :] += 5.0 # Alterăm doar viitorul (tokenii 10-19)
    
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
    
    # Diferența în trecut (tokenii 0-9) trebuie să fie zero
    diff = torch.abs(y1[:, :10, :] - y2[:, :10, :]).max().item()
    print(f"Max diff in past: {diff:.2e}")
    print("Causal test passed!" if diff < 1e-6 else "Causal leak detected!")

if __name__ == "__main__":
    check_causality()