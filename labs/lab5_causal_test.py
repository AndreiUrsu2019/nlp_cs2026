import torch
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.layers import MambaLiteBlock

def test_mamba_causality():
    B, T, D = 1, 10, 32
    model = MambaLiteBlock(d_model=D).eval()

    # 1. Două intrări identice până la tokenul 5
    x1 = torch.randn(B, T, D)
    x2 = x1.clone()
    # Modificăm drastic viitorul (de la tokenul 5 încolo)
    x2[:, 5:, :] += 20.0 

    with torch.no_grad():
        out1 = model(x1)
        out2 = model(x2)

    diff = torch.abs(out1[:, :5, :] - out2[:, :5, :]).max().item()
    
    print(f"Diferența maximă în tokenurile 0-4: {diff:.2e}")
    
    if diff < 1e-7:
        print("Test Cauzalitate Mamba: PASSED!")
        print("Modelul nu vede în viitor. Starea h_t depinde doar de trecut.")
    else:
        print("Test Cauzalitate Mamba: FAILED!")
        print("Atenție: Există o scurgere de informație din viitor!")

if __name__ == "__main__":
    test_mamba_causality()