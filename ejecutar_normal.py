import subprocess
import sys

if __name__ == "__main__":
    print("[Acceso Rápido] Ejecutando el pipeline en modo normal (usando dataset persistente por defecto)...")
    subprocess.run([sys.executable, "test.py"])
