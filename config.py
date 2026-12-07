"""
Configuración central del Evaluador de ejercicios.

Un solo lugar con rutas, la definición de cada ejercicio (puntos de
MediaPipe Pose, ángulos clave, umbrales para segmentar repeticiones,
etiquetas de error) e hiperparámetros, para que extraer_caracteristicas.py,
entrenar.py, evaluar.py y tiempo_real.py no se desincronicen.

Ejercicios y ángulos tomados del póster del equipo (lagartijas, sentadillas,
curl de bíceps; vista lateral; puntos 11 hombro, 13 codo, 15 muñeca,
23 cadera, 25 rodilla, 27 tobillo de MediaPipe Pose).
"""

import os
from pathlib import Path

import torch

# =========================================================
# RUTAS
# =========================================================

RAIZ = Path(__file__).resolve().parent

RUTA_DATOS = RAIZ / "data"
RUTA_VIDEOS_PROPIOS = RUTA_DATOS / "propios"  # <ejercicio>/<etiqueta>/*.mp4, grabados por el equipo
RUTA_CARACTERISTICAS = RUTA_DATOS / "caracteristicas"  # CSV por ejercicio (sí van a Git, son pequeños)

RUTA_SALIDAS = RAIZ / "salidas"
RUTA_MODELOS_MEDIAPIPE = RAIZ / "modelos_mediapipe"  # .task de MediaPipe (no va a Git, se descarga)

# Modelo de MediaPipe Pose Landmarker (Tasks API). "full" es el balance
# precisión/velocidad recomendado por Google para CPU; "lite" es más rápido
# si una laptop del equipo no da abasto en tiempo real.
MEDIAPIPE_MODELO_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
MEDIAPIPE_MODELO_PATH = RUTA_MODELOS_MEDIAPIPE / "pose_landmarker_full.task"

# =========================================================
# PUNTOS DE MEDIAPIPE POSE (33 puntos) QUE USAMOS
# =========================================================
# Cada nombre -> (índice lado izquierdo, índice lado derecho). El lado que se
# usa en cada frame se elige dinámicamente por visibilidad (quien esté dando
# el frente a la cámara), no está fijo a "izquierdo".

PUNTOS = {
    "nariz": (0, 0),  # punto único; sirve para saber hacia qué lado mira la persona
    "hombro": (11, 12),
    "codo": (13, 14),
    "muneca": (15, 16),
    "cadera": (23, 24),
    "rodilla": (25, 26),
    "tobillo": (27, 28),
    "talon": (29, 30),
    "pie": (31, 32),
}

# =========================================================
# DEFINICIÓN DE CADA EJERCICIO
# =========================================================
# angulo_rep: (p1, vertice, p3) usado para segmentar repeticiones (detecta el
#   "valle" de una repetición: flexión -> extensión).
# caida_minima_grados: cuántos grados tiene que bajar el ángulo de
#   segmentación desde su último pico (y volver a subir esos mismos grados)
#   para contar como una repetición. Es relativo, no un ángulo absoluto --
#   ver segmentacion.py para la razón (el ángulo mínimo real de una
#   repetición depende de cada persona/cámara, un umbral absoluto dejaba
#   fuera repeticiones válidas de gente con proporciones distintas). Son
#   valores iniciales; se ajustan conforme lleguen más grabaciones del
#   equipo, ver notas en GUIA_EQUIPO.md.
# angulos_clave: ángulos (aparte del de segmentación) que se calculan por
#   frame y se agregan (min/max/media/rango) como características.
# etiquetas: "correcto" siempre al índice 0; el resto son los errores del
#   póster. Deben coincidir exactamente con los nombres de carpeta en
#   data/propios/<ejercicio>/.

# senales_relativas: señales que se miden RESPECTO AL INICIO/FIN de la
#   repetición (la persona de pie), no en valor absoluto. El "cero" del talón
#   cambia con el ángulo de la cámara y con dónde ubica MediaPipe el pie (con
#   el pie plano a una persona le daba -0.10 y a otra +0.07), así que el talón
#   levantado de uno se veía igual que el talón plano de otro. Medido relativo,
#   cada quien tiene su propio cero. En sentadillas, con personas no vistas:
#   F1 correcto/incorrecto 0.55 -> 0.69 (ver README).
# pooling: pooling global de la CNN-1D ("avg", "max" o "avgmax"). avg+max
#   ayudó en lagartijas y curl (errores que duran un instante); en
#   sentadillas fue mejor solo avg.
# epocas / semillas: si un ejercicio no los define se usan NUM_EPOCAS y
#   SEMILLAS_ENSAMBLE. En lagartijas, comparando ambos modelos cada uno con
#   su mejor umbral, la red original (avg, 150 épocas, 1 semilla) ganó en
#   todo: 86% de errores detectados / 79% de correctos aceptados contra 83% /
#   75%. En sentadillas y curl, 40 épocas + 3 semillas quedó igual o mejor.
# umbral_correcto: la etapa 1 dice "correcto" si P(correcto) >= este valor.
#   Con 0.5 el modelo era demasiado estricto con personas nuevas (en
#   sentadillas aceptaba solo el 49% de las repeticiones bien hechas). Se
#   eligió por ejercicio con una regla fija: el umbral con mejor promedio
#   entre "detecta errores" y "acepta correctos", siempre que detecte al
#   menos el 70% de los errores. Se mide con la evaluación por persona
#   (salidas/predicciones_<ejercicio>.csv), no hace falta reentrenar.
# limites_fisicos: rangos físicamente posibles. Una repetición fuera de rango
#   (p. ej. rodilla a 30 grados en una sentadilla) es un error de MediaPipe
#   (confundió un lado con otro, la cámara no estaba de lado, algo tapaba el
#   cuerpo): no se usa para entrenar, y en vivo se avisa en vez de clasificar.

# Nota: la clasificación correcto/error la hace la red entrenada (modelo.py) a
# partir de las características agregadas de cada repetición -- no hay reglas de
# umbral fijo tipo "si el ángulo mínimo es mayor a X, es error Y". El único
# umbral de este archivo es caida_minima_grados, que solo sirve para SEGMENTAR
# dónde empieza y termina cada repetición (no para juzgar si salió bien).

EJERCICIOS = {
    "lagartijas": {
        "nombre_legible": "Lagartijas",
        "angulo_rep": ("hombro", "codo", "muneca"),
        "caida_minima_grados": 20.0,
        "angulos_clave": {
            "codo": ("hombro", "codo", "muneca"),
            "alineacion_cadera": ("hombro", "cadera", "tobillo"),
        },
        "senales_especiales": ["desviacion_cadera"],
        "etiquetas": ["correcto", "cadera_caida", "cadera_elevada", "no_bajar_suficiente"],
        "limites_fisicos": {"codo_min": (30, 180)},
        "pooling": "avg",
        "epocas": 150,
        "semillas": 1,
        "umbral_correcto": 0.30,
    },
    "sentadillas": {
        "nombre_legible": "Sentadillas",
        "angulo_rep": ("cadera", "rodilla", "tobillo"),
        "caida_minima_grados": 30.0,
        "angulos_clave": {
            "rodilla": ("cadera", "rodilla", "tobillo"),
        },
        "senales_especiales": ["inclinacion_tronco", "elevacion_talon"],
        "senales_relativas": ["elevacion_talon"],
        "etiquetas": ["correcto", "no_bajar_suficiente", "inclinarse_demasiado", "talones_levantados"],
        "limites_fisicos": {"rodilla_min": (40, 180)},
        "pooling": "avg",
        "umbral_correcto": 0.50,
        # "rodillas hacia adentro" del póster requiere toma FRONTAL (valgo de rodilla no se
        # ve en vista lateral) y queda fuera de esta primera versión -- ver README, sección
        # "Decisiones y limitaciones".
    },
    "curl_biceps": {
        "nombre_legible": "Curl de bíceps",
        "angulo_rep": ("hombro", "codo", "muneca"),
        "caida_minima_grados": 35.0,
        "angulos_clave": {
            "codo": ("hombro", "codo", "muneca"),
        },
        "senales_especiales": ["inclinacion_tronco", "codo_x_norm"],
        "etiquetas": ["correcto", "balancear_torso", "codo_se_adelanta", "no_completar_movimiento"],
        "limites_fisicos": {"codo_min": (20, 180)},
        "pooling": "avgmax",
        "umbral_correcto": 0.50,
    },
}

LISTA_EJERCICIOS = list(EJERCICIOS.keys())

VISIBILIDAD_MINIMA = 0.5  # por debajo de esto, MediaPipe no confía en el punto -> se descarta el frame

# Se sube cada vez que cambia cómo se calculan las características. Las filas
# del CSV con otra versión se ignoran al entrenar (hay que volver a correr
# `extraer` para regenerarlas) -- mezclar versiones mezclaría señales que
# significan cosas distintas.
# v2: señales con signo independientes del lado hacia el que mira la persona,
#     elevación de talón medida contra la punta del pie, sin duracion_frames
#     (dependía de los FPS de cada celular), + secuencia temporal remuestreada.
VERSION_CARACTERISTICAS = 2
PUNTOS_SECUENCIA = 20  # muestras por señal al remuestrear cada repetición a largo fijo

# Avisos de calidad al extraer: una serie de 6-8 repeticiones que da muchas
# más o muchas menos suele ser mal encuadre, otra persona en cuadro o la
# cámara moviéndose.
REPS_POR_VIDEO_ESPERADAS = (3, 15)

# =========================================================
# HIPERPARÁMETROS DEL CLASIFICADOR (un MLP por ejercicio)
# =========================================================

# Ensamble CNN-1D (secuencias) + MLP (agregadas), ver modelo.py.
# Número de épocas FIJO (sin early stopping): con tan pocas series por
# clase, una partición de validación pequeña es demasiado ruidosa para
# decidir cuándo parar; los valores de abajo se eligieron con validación
# cruzada por serie. Regularización: dropout + weight decay + label smoothing.
CAPAS_OCULTAS = [32, 16]
DROPOUT = 0.3
BATCH_SIZE = 32
NUM_EPOCAS = 40  # early stopping con validación por persona encontró 5-60 épocas óptimas; 150 sobreajustaba
SEMILLAS_ENSAMBLE = 3  # cada red se entrena 3 veces con distinta inicialización y se promedian
TASA_APRENDIZAJE = 3e-3
WEIGHT_DECAY = 1e-2
SUAVIZADO_ETIQUETAS = 0.1
PACIENCIA_EARLY_STOPPING = 25  # solo si se entrena con un conjunto de validación (ver modelo.py)
RANDOM_STATE = 42


# Personas del dataset público de Mendeley (ver importar_mendeley.py).
PREFIJO_MENDELEY = "mendeley_"

# Reparto de datos: agrupado por SERIE (video), no por repetición individual:
# las repeticiones de un mismo video son casi idénticas, así que si quedaran
# a la vez en train y en prueba las métricas saldrían infladas. Se agrupa por
# serie y no por persona porque el día de la entrega el modelo se prueba con
# las mismas 5 personas del equipo (todas deben estar en entrenamiento).
# `entrenar --por-persona` hace además leave-one-person-out para medir qué
# tan bien generaliza a alguien que nunca vio.
FRACCION_PRUEBA = 0.25

DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# TIEMPO REAL (webcam)
# =========================================================

CAMARA_INDICE = 0
VENTANA_SUAVIZADO_ANGULO = 3  # media móvil de N frames sobre el ángulo de segmentación, reduce parpadeo
