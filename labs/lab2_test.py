import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.autodiff import Value

def test_engine():
    # 1. Definirea input-urilor
    a = Value(2.0, label='a')
    b = Value(-3.0, label='b')
    c = Value(10.0, label='c')
    d = Value(0.5, label='d')

    # 2. Forward pass (Graful de calcul)
    e = a * b; e.label = 'e'
    f = e + c; f.label = 'f'
    y = f.tanh(); y.label = 'y'

    # 3. Backward pass
    y.backward()

    # 4. Verificare rezultate
    print(f"Rezultat y: {y.data:.4f}") # Ar trebui să fie tanh(2*-3 + 10) = tanh(4)
    print(f"Gradient a: {a.grad:.4f}")
    print(f"Gradient b: {b.grad:.4f}")
    print(f"Gradient d: {d.grad:.4f}")

if __name__ == "__main__":
    test_engine()