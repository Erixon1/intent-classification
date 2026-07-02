import subprocess
import sys

if __name__ == "__main__":
    print("=== CONFIGURACIÓN DE EJECUCIÓN PERSONALIZADA ===")
    
    # Solicitar nombre del dataset al usuario
    nombre_archivo = input("1. Ingrese el nombre del dataset (ej: test1.csv) [Deje en blanco para 'dataset_beex_simulado.csv']: ").strip()
    if not nombre_archivo:
        nombre_archivo = "dataset_beex_simulado.csv"
        
    # Solicitar si se desea regenerar
    regenerar = input("2. ¿Desea forzar la regeneración de este dataset con nuevos datos? (s/n) [n]: ").strip().lower()
    
    args = [sys.executable, "test.py", "--dataset", nombre_archivo]
    if regenerar == 's':
        args.append("--regenerate")
        
    print(f"\n[Acceso Rápido] Ejecutando: py test.py {' '.join(args[2:])} ...\n")
    subprocess.run(args)
