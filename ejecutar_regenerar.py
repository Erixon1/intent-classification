import subprocess
import sys

if __name__ == "__main__":
    print("[Acceso Rápido] Ejecutando el pipeline y forzando la regeneración del dataset por defecto...")
    subprocess.run([sys.executable, "test.py", "--regenerate"])
