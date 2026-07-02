import pandas as pd
import numpy as np
import random
import os
import argparse
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, confusion_matrix, accuracy_score
import warnings

warnings.filterwarnings("ignore")

# Configurar argumentos de consola
parser = argparse.ArgumentParser(description="Pipeline de clasificación de intenciones BEEX")
parser.add_argument("--regenerate", action="store_true", help="Forzar la regeneración del dataset simulado")
parser.add_argument("--dataset", type=str, default="dataset_beex_simulado.csv", help="Ruta del archivo dataset CSV (lectura/escritura)")
args = parser.parse_args()

dataset_path = args.dataset

# ==============================================================================
# 1. CARGA O GENERACIÓN DE DATASET SIMULADO OMNICANAL 
# ==============================================================================
if not os.path.exists(dataset_path) or args.regenerate:
    if args.regenerate:
        # Usamos una semilla aleatoria (por ejemplo, basada en el reloj interno) para datos nuevos
        semilla_nueva = random.SystemRandom().randint(1, 99999)
        np.random.seed(semilla_nueva)
        random.seed(semilla_nueva)
        print(f"[INFO] Regeneración forzada del dataset con una nueva semilla aleatoria ({semilla_nueva})...\n")
    else:
        print("[INFO] Dataset no encontrado. Generando nuevo dataset simulado con semilla estándar (42)...\n")
        np.random.seed(42)
        random.seed(42)
        
    n_samples = 1500

    # Diccionarios de inyección de ruido (Emulación Speech-to-Text y Chat informal)
    saludos = ["hola ", "buenos dias ", "ayuda ", "por favor ", "estimados ", "oye ", "buenas ", ""]
    ruido_voz = [" ehh", " mmm", " este...", " pucha", " osea", " ahh", ""]
    conectores = [" porque ", " y ", " o sea ", " pero ", " entonces ", " resulta que "]

    # Diccionarios ampliados por intención (~30-35 frases por categoría para diversidad léxica)
    textos_soporte = [
        "mi internet no funciona", "se cayo la red", "no puedo ingresar al sistema", 
        "tengo un problema de conexion con el servicio", "la pantalla se queda en blanco", 
        "necesito resetear mi clave de la cuenta", "el servicio de internet esta lento", 
        "no me carga la pagina web", "el router tiene la luz roja", "olvide mi contrasena",
        "el sistema esta caido", "no hay señal en mi zona", "se desconecta a cada rato",
        "error de login usuario bloqueado", "no recibo correos de verificacion", 
        "soporte tecnico urgente por favor", "aplicacion movil no abre se cierra",
        "mi modem parpadea sin parar", "no puedo conectar el wifi", "velocidad de internet inestable",
        "cambiar clave de mi red inalambrica", "no reconoce mis credenciales", "falla tecnica en la red local",
        "pagina web dice error 500", "error de red al descargar archivos", "no tengo acceso al portal de clientes",
        "mi computador no se conecta al servidor", "soporte con la configuracion del proxy", "problemas para ingresar",
        "falla de red inalambrica", "la conexion se cae constantemente", "mi cuenta aparece como suspendida",
        "error en el navegador al abrir la app", "el internet va a paso de tortuga"
    ]
    textos_facturacion = [
        "quiero pagar mi recibo", "duda con mi factura del servicio", "no me llego el cobro", 
        "pago con tarjeta rechazado", "cuanto es mi deuda", "detalles del ciclo de facturacion",
        "me estan cobrando de mas en la factura", "quiero ver mi estado de cuenta",
        "donde pago mi mensualidad", "el monto de este mes es incorrecto", "necesito mi comprobante",
        "mi transferencia no pasa", "quiero afiliar mi pago a debito automatico", 
        "cambiar mi fecha de vencimiento", "por que aumento el precio del recibo", "factura duplicada en mi cuenta",
        "quiero solicitar un reembolso de cobro", "pago pendiente sin procesar", "mi cuenta registra saldo a favor",
        "metodos de pago habilitados", "descuento no aplicado en el recibo", "recibo en formato digital por favor",
        "aclaracion de cargos adicionales", "confirmar si ya ingreso mi pago", "error en el link de pago",
        "pagar con tarjeta de credito", "facturacion de este mes atrasada", "quiero dar de alta mi ruc",
        "cobro indebido registrado", "duda con el desglose del cobro", "donde reporto mi comprobante"
    ]
    textos_ventas = [
        "quiero contratar el servicio", "informacion de planes", "precios del paquete", 
        "comprar nuevo equipo", "cuales son las promociones de internet", "quiero renovar mi plan",
        "me interesa adquirir otra linea de servicio", "costo de instalacion",
        "que beneficios tiene el plan premium", "quiero pasarme a postpago", "tienen fibra optica",
        "solicitar cotizacion corporativa", "portabilidad de mi linea", "cuales son los requisitos para contratar",
        "quiero comprar un plan ilimitado", "me gustaria agregar cable a mi paquete", "promociones para clientes nuevos",
        "catalogo de equipos disponibles", "deseo adquirir fibra simetrica", "costos adicionales por activacion",
        "planes familiares de telefonia", "asesor de ventas por favor", "quiero contratar telefonia fija",
        "informacion sobre cobertura de planes", "como adquiero un chip nuevo", "quiero aumentar la velocidad contratada",
        "costo de instalacion de la fibra", "planes postpago con gigas libres", "me interesa el servicio hogar"
    ]
    textos_reclamos = [
        "tengo un problema con el servicio es pesimo", "quiero cancelar mi cuenta ya", 
        "exijo hablar con un supervisor por este cobro", "me cobraron doble estoy harto del servicio", 
        "el internet es una basura", "voy a presentar una queja sobre mi cuenta",
        "llevo dias sin conexion de internet", "solucionen este problema con el pago ya",
        "nadie me da solucion", "es la tercera vez que llamo por lo mismo", "quiero darme de baja",
        "exijo una devolucion por falta de servicio", "pésima atencion al cliente de este bot",
        "me siento estafado con este plan", "voy a denunciarlos ante el regulador", "reclamar por cobro excesivo",
        "servicio inestable exijo cancelacion sin penalidad", "nadie atiende mis reclamos", "quiero rescindir mi contrato",
        "su servicio es una porqueria", "me prometieron algo que no cumplen", "exijo solucion inmediata",
        "pesimo soporte de la app", "es un robo este cobro de penalidad", "quiero suspender el servicio definitivamente"
    ]

    # Palabras ambiguas cruzadas
    ambiguedades = [
        "sobre mi cuenta", "del servicio", "de la aplicacion", "con mi tarjeta", 
        "rapido", "para hoy mismo", "con mi contrato", "en el sistema", "ahora mismo"
    ]

    datos = []
    for _ in range(n_samples):
        intencion = np.random.choice(['Soporte', 'Facturacion', 'Ventas', 'Reclamos'], p=[0.40, 0.25, 0.20, 0.15])
        
        if intencion == 'Soporte': base = random.choice(textos_soporte)
        elif intencion == 'Facturacion': base = random.choice(textos_facturacion)
        elif intencion == 'Ventas': base = random.choice(textos_ventas)
        else: base = random.choice(textos_reclamos)
            
        # Construcción base
        texto = random.choice(saludos) + base + random.choice(ruido_voz)
        
        # 45% de agregar ambigüedad
        if random.random() < 0.45:
            texto += random.choice(conectores) + random.choice(ambiguedades)
            
        # 20% de errores ortográficos
        if random.random() < 0.20:
            texto = texto.replace("c", "s").replace("v", "b").replace("h", "").replace("z", "s").replace("q", "k")
            
        # 5% de ruido de etiquetado
        if random.random() < 0.05:
            intencion_real = np.random.choice(['Soporte', 'Facturacion', 'Ventas', 'Reclamos'])
        else:
            intencion_real = intencion

        datos.append({'texto_interaccion': texto.strip().lower(), 'intencion_cliente': intencion_real})

    df = pd.DataFrame(datos)

    # 1.2 DEDUPLICACIÓN PARA EVITAR DATA LEAKAGE (Fuga de datos)
    count_antes = len(df)
    df = df.drop_duplicates(subset=['texto_interaccion']).reset_index(drop=True)
    count_despues = len(df)
    print(f"[INFO] Deduplicación: Se eliminaron {count_antes - count_despues} duplicados exactos.")
    print(f"[INFO] Registros únicos para entrenamiento y validación: {count_despues}\n")

    # 1.3 INGENIERÍA DE VARIABLES (Variables derivadas justificadas por el negocio)
    # Variable derivada 1: Longitud de caracteres de la consulta
    df['longitud_texto'] = df['texto_interaccion'].apply(len)
    
    # Variable derivada 2: Flag binario de urgencia basada en términos clave
    palabras_urgencia = ['urgente', 'ya', 'harto', 'basura', 'cancelar', 'queja', 'denuncia', 'robo', 'estafado', 'supervisor', 'baja']
    df['contiene_urgencia'] = df['texto_interaccion'].apply(lambda x: 1 if any(w in str(x) for w in palabras_urgencia) else 0)

    # EXPORTAR DATASET PARA VISUALIZACIÓN
    df.to_csv(dataset_path, index=False, encoding='utf-8')
    print(f"[OK] Archivo '{dataset_path}' exportado exitosamente en tu carpeta actual.\n")
else:
    print(f"[OK] Cargando dataset existente desde '{dataset_path}' (para volver a generarlo, usa: py test.py --regenerate)\n")
    df = pd.read_csv(dataset_path)
    
    # Asegurar la presencia de variables derivadas al cargar datasets antiguos
    if 'longitud_texto' not in df.columns or 'contiene_urgencia' not in df.columns:
        df['longitud_texto'] = df['texto_interaccion'].apply(lambda x: len(str(x)))
        palabras_urgencia = ['urgente', 'ya', 'harto', 'basura', 'cancelar', 'queja', 'denuncia', 'robo', 'estafado', 'supervisor', 'baja']
        df['contiene_urgencia'] = df['texto_interaccion'].apply(lambda x: 1 if any(w in str(x) for w in palabras_urgencia) else 0)

# ==============================================================================
# 2. REPORTE DE EXPLORACIÓN DE DATOS (EDA BÁSICO Y GRÁFICO)
# ==============================================================================
print("="*50)
print("[EDA] REPORTE EDA - DATASET OMNICANAL")
print("="*50)
print(f"Total de registros analizados: {len(df)}")
distribucion = df['intencion_cliente'].value_counts()
porcentajes = df['intencion_cliente'].value_counts(normalize=True).mul(100).round(1)
print("\nDistribución de clases:")
print(pd.DataFrame({'Cantidad': distribucion, 'Porcentaje (%)': porcentajes}))

# Generar y guardar Visualizaciones (Requisito: >= 2 gráficos guardados en disco)
try:
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=distribucion.index, y=distribucion.values, palette='viridis')
    for container in ax.containers:
        ax.bar_label(container, fmt='%d', label_type='edge', padding=3)
    plt.title('Distribución del Balance de Clases (Intenciones de Clientes)')
    plt.xlabel('Intención del Cliente')
    plt.ylabel('Cantidad de Interacciones')
    # Añadir un margen superior dinámico para que no se corten las etiquetas de los valores
    plt.ylim(0, max(distribucion.values) * 1.15)
    plt.tight_layout()
    plt.savefig('distribucion_clases.png', dpi=100)
    plt.close()
    print("[OK] Gráfico 'distribucion_clases.png' generado e impreso en disco.")
except Exception as e:
    print(f"[WARNING] No se pudo generar la gráfica de distribución: {e}")

try:
    plt.figure(figsize=(8, 5))
    ax = sns.boxplot(x='intencion_cliente', y='longitud_texto', data=df, palette='magma')
    
    # Calcular y escribir las medianas en el gráfico sobre cada caja
    medians = df.groupby('intencion_cliente')['longitud_texto'].median()
    for xtick in ax.get_xticks():
        categoria = ax.get_xticklabels()[xtick].get_text()
        valor_mediana = medians[categoria]
        ax.text(xtick, valor_mediana + 1.5, f'Med: {int(valor_mediana)}', 
                horizontalalignment='center', size='medium', color='white', weight='bold',
                bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.2'))
                
    plt.title('Distribución de Longitud de Texto por Intención')
    plt.xlabel('Intención del Cliente')
    plt.ylabel('Longitud de la Interacción (Caracteres)')
    plt.tight_layout()
    plt.savefig('longitud_textos_clase.png', dpi=100)
    plt.close()
    print("[OK] Gráfico 'longitud_textos_clase.png' generado e impreso en disco.")
except Exception as e:
    print(f"[WARNING] No se pudo generar la gráfica de longitud: {e}")

print("="*50 + "\n")

# ==============================================================================
# 3. PREPROCESAMIENTO Y MODELADO
# ==============================================================================
X = df['texto_interaccion']
y = df['intencion_cliente']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

stop_words_es = ['de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'del', 'se', 'las', 'por', 'un', 'para', 'con', 'no', 'una', 'su', 'al', 'lo', 'como', 'más', 'pero', 'sus', 'le', 'ya', 'o', 'este', 'sí', 'porque', 'esta', 'entre', 'cuando', 'muy', 'sin', 'sobre', 'también', 'me', 'hasta']

tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words=stop_words_es, min_df=2, max_df=0.90)

pipe_rf = Pipeline([('tfidf', tfidf), ('rf', RandomForestClassifier(class_weight='balanced', random_state=42))])
param_grid_rf = {
    'rf__n_estimators': [100, 200], 
    'rf__max_depth': [20, None],
    'rf__min_samples_split': [2, 5],
    'rf__max_features': ['sqrt', 'log2']
}

pipe_svm = Pipeline([('tfidf', tfidf), ('svm', SVC(class_weight='balanced', random_state=42))])
param_grid_svm = {
    'svm__C': [0.1, 0.5, 1, 5, 10], 
    'svm__kernel': ['linear', 'rbf']
}

# Pipeline Árbol de Decisión Individual
pipe_dt = Pipeline([('tfidf', tfidf), ('dt', DecisionTreeClassifier(class_weight='balanced', random_state=42))])
param_grid_dt = {
    'dt__max_depth': [10, 20, 30, None],
    'dt__min_samples_split': [2, 5, 10]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_rf = GridSearchCV(pipe_rf, param_grid_rf, cv=cv, scoring='f1_weighted', n_jobs=-1)
grid_svm = GridSearchCV(pipe_svm, param_grid_svm, cv=cv, scoring='f1_weighted', n_jobs=-1)
grid_dt = GridSearchCV(pipe_dt, param_grid_dt, cv=cv, scoring='f1_weighted', n_jobs=-1)

print("\nEntrenando Random Forest (Ajustando hiperparámetros)...")
start_time = time.time()
grid_rf.fit(X_train, y_train)
tiempo_train_rf = time.time() - start_time

print("Entrenando SVM (Buscando hiperplano óptimo)...")
start_time = time.time()
grid_svm.fit(X_train, y_train)
tiempo_train_svm = time.time() - start_time

print("Entrenando Árbol de Decisión Simple (Ajustando parámetros)...")
start_time = time.time()
grid_dt.fit(X_train, y_train)
tiempo_train_dt = time.time() - start_time

# ==============================================================================
# 4. RESULTADOS, COMPARATIVA Y EXPORTACIÓN
# ==============================================================================
start_time = time.time()
y_pred_rf = grid_rf.predict(X_test)
tiempo_pred_rf = time.time() - start_time

start_time = time.time()
y_pred_svm = grid_svm.predict(X_test)
tiempo_pred_svm = time.time() - start_time

start_time = time.time()
y_pred_dt = grid_dt.predict(X_test)
tiempo_pred_dt = time.time() - start_time

print("\n" + "="*50)
print("=== COMPARATIVA DE RENDIMIENTO DE MODELOS ===")
print("="*50)

print("\n[1] RANDOM FOREST:")
print(f" - Mejores Parámetros: {grid_rf.best_params_}")
print(f" - F1-Score (Weighted): {f1_score(y_test, y_pred_rf, average='weighted'):.4f}")
print(f" - Tiempo de Entrenamiento: {tiempo_train_rf:.2f} segundos")
print(f" - Latencia de Inferencia (300 interacciones): {tiempo_pred_rf:.4f} segundos")

print("\n[2] SUPPORT VECTOR MACHINE (SVM):")
print(f" - Mejores Parámetros: {grid_svm.best_params_}")
print(f" - F1-Score (Weighted): {f1_score(y_test, y_pred_svm, average='weighted'):.4f}")
print(f" - Tiempo de Entrenamiento: {tiempo_train_svm:.2f} segundos")
print(f" - Latencia de Inferencia (300 interacciones): {tiempo_pred_svm:.4f} segundos")

print("\n[3] ÁRBOL DE DECISIÓN SIMPLE:")
print(f" - Mejores Parámetros: {grid_dt.best_params_}")
print(f" - F1-Score (Weighted): {f1_score(y_test, y_pred_dt, average='weighted'):.4f}")
print(f" - Tiempo de Entrenamiento: {tiempo_train_dt:.2f} segundos")
print(f" - Latencia de Inferencia (300 interacciones): {tiempo_pred_dt:.4f} segundos")

# Selección del ganador
scores = {
    "Random Forest": f1_score(y_test, y_pred_rf, average='weighted'),
    "SVM": f1_score(y_test, y_pred_svm, average='weighted'),
    "Decision Tree": f1_score(y_test, y_pred_dt, average='weighted')
}
mejor_modelo_nombre = max(scores, key=scores.get)

if mejor_modelo_nombre == "SVM":
    mejor_modelo_obj = grid_svm.best_estimator_
    y_pred_final = y_pred_svm
elif mejor_modelo_nombre == "Random Forest":
    mejor_modelo_obj = grid_rf.best_estimator_
    y_pred_final = y_pred_rf
else:
    mejor_modelo_obj = grid_dt.best_estimator_
    y_pred_final = y_pred_dt

print("\n" + "="*50)
print(f"* EL MODELO GANADOR ES: {mejor_modelo_nombre} *")
print("="*50)

print("\nMatriz de Confusión:\n", confusion_matrix(y_test, y_pred_final))
print("\nReporte Detallado:\n", classification_report(y_test, y_pred_final))

# Exportación del modelo para simular paso a Producción
modelo_filename = 'modelo_beex_produccion.pkl'
joblib.dump(mejor_modelo_obj, modelo_filename)
print(f"\n[PRODUCCION] PROYECCIÓN A PRODUCCIÓN")
print(f"Modelo entrenado y serializado exitosamente como '{modelo_filename}'.")
print(f"Listo para ser embebido en la API de Beex para predicciones en tiempo real.")

# Validación frente al Umbral de Éxito de Negocio (Paso 1)
META_F1 = 0.80
f1_final = scores[mejor_modelo_nombre]
meta_alcanzada = f1_final >= META_F1
print(f"\n[NEGOCIO] VALIDACIÓN DE METAS:")
print(f" - Umbral mínimo de F1-Score requerido: {META_F1:.2f}")
print(f" - F1-Score alcanzado por el ganador ({mejor_modelo_nombre}): {f1_final:.4f}")
print(f" - ¿Meta de éxito de negocio alcanzada?: {'SÍ' if meta_alcanzada else 'NO'}")

# Impacto estimado en el negocio (Asumiendo 5,000 tickets mensuales, usando ACCURACY general como proxy correcto)
accuracy_general = accuracy_score(y_test, y_pred_final)
tickets_automatizados = int(5000 * accuracy_general)
print(f"\n - Accuracy global del modelo: {accuracy_general:.4%}")
print(f" - Impacto estimado: De 5,000 tickets mensuales, el modelo tipificará correctamente ~{tickets_automatizados}, reduciendo el cuello de botella operativo.")
print("="*50 + "\n")