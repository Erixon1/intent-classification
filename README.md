# Customer Service Intent Classification & Optimization

Este proyecto implementa y compara múltiples modelos de Machine Learning (SVM, Random Forest y Árbol de Decisión) para clasificar las intenciones de los clientes en 4 categorías:
1. **Soporte**
2. **Facturación**
3. **Ventas**
4. **Reclamos**

Además de la clasificación, el sistema evalúa el impacto financiero/operativo y valida las métricas contra un umbral de éxito del negocio.

---

## Resumen de Resultados

### 1. Comparación de Modelos
| Modelo | F1-Score (Weighted) | Tiempo de Entrenamiento | Latencia de Inferencia (300 msjs) |
| :--- | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | **~94.3%** | **~0.80 s** | **~0.019 s** |
| **Random Forest (RF)** | ~93.3% | ~8.63 s | ~0.024 s |
| **Árbol de Decisión (DT)** | ~88.5% | ~0.39 s | ~0.004 s |

> **Nota:** El modelo **SVM** es el seleccionado para producción por su excelente balance entre precisión (F1-score más alto) y velocidad de inferencia/entrenamiento.

---

## Estructura del Proyecto

*   [test.py](test.py): Código principal del pipeline (Generación de datos, Feature Engineering, Entrenamiento, EDA y Evaluación de Impacto).
*   [requirements.txt](requirements.txt): Librerías de Python requeridas para ejecutar el proyecto.
*   [ejecutar_normal.py](ejecutar_normal.py): Script para ejecutar el pipeline de entrenamiento usando los datos persistentes.
*   [ejecutar_regenerar.py](ejecutar_regenerar.py): Script para forzar la regeneración del dataset con una nueva semilla y re-entrenar.
*   [ejecutar_dataset_personalizado.py](ejecutar_dataset_personalizado.py): Script interactivo para entrenar usando datasets externos.
*   `.gitignore`: Archivos y carpetas excluidas de Git.

---

## Cómo Empezar

### 1. Clonar el repositorio
```bash
git clone https://github.com/TU_USUARIO/intent-classification.git
cd intent-classification
```

### 2. Instalar dependencias
Se recomienda usar un entorno virtual:
```bash
python -m venv venv
# En Windows:
venv\Scripts\activate
# En Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Ejecutar el Proyecto
Tienes 3 maneras de ejecutar el proyecto:

*   **Ejecución estándar** (Usa el dataset persistente y evalúa los modelos):
    ```bash
    python ejecutar_normal.py
    ```
*   **Regenerar el dataset** (Genera un nuevo set simulado dinámicamente y entrena):
    ```bash
    python ejecutar_regenerar.py
    ```
*   **Usar un CSV personalizado**:
    ```bash
    python ejecutar_dataset_personalizado.py
    ```

---

## Análisis Exploratorio de Datos (EDA)
El script genera automáticamente dos visualizaciones clave que se guardan en la raíz del proyecto:
1. `distribucion_clases.png`: Muestra el balance entre las 4 categorías para asegurar que no haya sesgos severos.
2. `longitud_textos_clase.png`: Diagrama de caja (boxplot) que analiza la longitud del texto por cada tipo de ticket, útil para detectar la complejidad de los mensajes por departamento (donde *Reclamos* suele presentar los mensajes más detallados).
