import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from engine.autodiff import Value
except ModuleNotFoundError:
    sys.exit(1)

def run_cli_autodiff():
    
    if len(sys.argv) < 3:
        print("\nUtilizare: python3 lab3_cli.py <expresie> <valori_variabile>")
        print("Exemplu:   python3 lab3_cli.py \"(a*b).relu() + c\" \"a=2, b=-5, c=10\"")
        return

    expression_str = sys.argv[1]
    vars_str = sys.argv[2]

    context = {}
    try:
        pairs = vars_str.split(',')
        for pair in pairs:
            if '=' not in pair: continue
            name, val = pair.split('=')
            context[name.strip()] = Value(float(val.strip()), label=name.strip())
    except Exception as e:
        print(f"Eroare la parsarea variabilelor: {e}")
        return

    try:
        result = eval(expression_str, {"__builtins__": None}, context)
        
        if not isinstance(result, Value):
            result = Value(float(result))

        result.backward()

        print("\n" + "="*50)
        print("       RAPORT CALCUL SIMBOLIC (LAB 3)")
        print("="*50)
        print(f"Expresie:  {expression_str}")
        print(f"Rezultat:  {result.data:.6f}")
        print("-" * 50)
        print("Gradienți calculați (dL/dvar):")
        for name, var in context.items():
            print(f" dL/d{name} = {var.grad:.6f}")
        print("="*50 + "\n")

    except Exception as e:
        print(f"Eroare la evaluarea funcției: {e}")
        print("Indiciu: Folosește .relu(), .tanh() și variabilele definite în al doilea argument.")

if __name__ == "__main__":
    run_cli_autodiff()