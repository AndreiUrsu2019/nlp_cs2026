import torch
import time
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.layers import CausalSelfAttention

def test_attention():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    B, D = 4, 256
    model = CausalSelfAttention(d_model=D, n_heads=8).to(device)

    print(f"{'T (Seq)':>8} | {'Time (ms)':>12} | {'Causal Check'}")
    print("-" * 40)

    for T in [128, 512, 1024, 2048]:
        x = torch.randn(B, T, D, device=device)
        
        # Test Cauzalitate la prima rulare
        if T == 128:
            x2 = x.clone()
            x2[:, 10:, :] += 10.0
            with torch.no_grad():
                out1 = model(x)
                out2 = model(x2)
            causal_pass = torch.abs(out1[:, :10, :] - out2[:, :10, :]).max() < 1e-6
        
        # Benchmark
        start = time.perf_counter()
        for _ in range(20): _ = model(x)
        if device == "mps": torch.mps.synchronize()
        avg_time = (time.perf_counter() - start) / 20 * 1000

        res_check = "✅" if causal_pass else "❌"
        print(f"{T:8d} | {avg_time:12.2f} | {res_check}")

if __name__ == "__main__":
    test_attention()