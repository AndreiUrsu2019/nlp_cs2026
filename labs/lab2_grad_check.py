import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from engine.autodiff import Value

def f(a_val, b_val, c_val, d_val):

    a = Value(a_val)
    b = Value(b_val)
    c = Value(c_val)
    d = Value(d_val)
    
    # Formula din curs
    res = (a * b + c) * d.tanh()
    res.backward()
    
    return res, a, b, c, d

def gradient_check():
    a_val, b_val, c_val, d_val = 2.0, -3.0, 10.0, 0.5
    h = 0.0001 # epsilon mic
    
    # 1.Autodiff
    res, a, b, c, d = f(a_val, b_val, c_val, d_val)
    grad_a_auto = a.grad
    
    # 2. Calculăm gradientul numeric pentru 'a'
    # g(x) = (f(x+h) - f(x-h)) / (2*h)
    res_plus, _, _, _, _ = f(a_val + h, b_val, c_val, d_val)
    res_minus, _, _, _, _ = f(a_val - h, b_val, c_val, d_val)
    grad_a_num = (res_plus.data - res_minus.data) / (2 * h)
    
    # 3. Calculăm eroarea relativă
    rel_error = abs(grad_a_auto - grad_a_num) / max(1e-8, abs(grad_a_auto) + abs(grad_a_num))
    
    print(f"Gradient 'a' (Auto): {grad_a_auto:.8f}")
    print(f"Gradient 'a' (Num):  {grad_a_num:.8f}")
    print(f"Eroare relativă:     {rel_error:.2e}")
    
    if rel_error < 1e-6:
        print("Gradient Check PASSED!")
    else:
        print("Gradient Check FAILED!")

if __name__ == "__main__":
    gradient_check()