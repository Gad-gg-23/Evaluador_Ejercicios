# Evaluador de ejercicios (lagartijas, sentadillas, curl de bíceps)

Práctica de Machine Learning (ESCOM, IPN). Con la webcam, el sistema ve a
la persona haciendo uno de 3 ejercicios y dice, repetición por repetición,
si la hizo **bien** o **qué error tiene** (según el póster del equipo:
cadera caída, no bajar lo suficiente, codo que se adelanta, etc.).

👉 **¿Eres del equipo y vas a grabar tus videos o a entrenar? Ve directo a
[GUIA_EQUIPO.md](GUIA_EQUIPO.md).**

## Idea general

1. **MediaPipe Pose** detecta 33 puntos del cuerpo en cada frame (webcam o
   video). De ahí solo usamos hombro, codo, muñeca, cadera, rodilla,
   tobillo, talón y punta del pie — los mismos que marca el póster.
2. Con esos puntos se calculan **ángulos** (codo, rodilla, inclinación del
   tronco respecto a la vertical, alineación cadera-hombro-tobillo) y un par
   de **señales con signo** (desviación de la cadera hacia arriba/abajo de
   la línea hombro-tobillo, desplazamiento horizontal del codo) — sin esas
   últimas no se puede distinguir, por ejemplo, cadera caída de cadera
   elevada: un ángulo sin signo se ve igual en los dos casos.
3. Un **ángulo clave** por ejercicio (codo en lagartijas/curl, rodilla en
   sentadillas) sirve para **segmentar repeticiones**: el ángulo baja a un
   "valle" (flexión) y vuelve a subir (extensión) → eso es una repetición.
4. De cada repetición se sacan dos cosas: un **vector de características
   agregadas** (mínimo, máximo, media y rango de cada señal) y la
   **secuencia** de cada señal remuestreada a 20 puntos (la forma del
   movimiento, independiente de qué tan rápido se hizo).
5. Un **modelo de dos etapas por ejercicio** (PyTorch, entrenado desde cero)
   decide:
   - **Etapa 1: ¿correcto o incorrecto?** Se entrena con el equipo + 25
     personas del dataset público de Mendeley, para que funcione con
     alguien que el modelo nunca vio.
   - **Etapa 2: si es incorrecto, ¿qué error del póster?** Se entrena con
     los videos del equipo (Mendeley no trae el error específico).

   Cada etapa es un ensamble de una **CNN-1D híbrida** (convoluciona sobre
   las secuencias y concatena las agregadas antes de la capa final) y un
   **MLP** sobre las agregadas; se promedian sus probabilidades.

> **MediaPipe solo se usa para obtener los puntos del cuerpo.** Los ángulos
> se calculan en `caracteristicas.py` y quien decide correcto/incorrecto es
> nuestra red, entrenada desde cero con nuestros datos. No se usa ningún
> clasificador ni API preentrenada para la decisión.

### Resultados finales (personas que el modelo NO vio)

El día de la evaluación el profe escoge al azar a alguien del grupo, así
que la métrica que importa es con **personas fuera del entrenamiento**: se
entrena con 4 integrantes + Mendeley y se prueba con el quinto, rotando
(F1 macro sobre los 5 integrantes):

| Ejercicio | Etapa 1 sin Mendeley | Etapa 1 con Mendeley | Final (qué error) sin → con |
|---|---|---|---|
| Lagartijas | 0.77 | **0.78** | 0.65 → **0.67** |
| Sentadillas | 0.51 | **0.59** | 0.48 → **0.48** |
| Curl de bíceps | 0.67 | **0.71** | 0.64 → **0.68** |

También se probó usar de Mendeley solo las repeticiones "good" (para no
mezclar su "bad" genérico): fue peor que usarlo todo (0.76 / 0.56 / 0.64).

**Mejoras posteriores** (diciembre 2026). Se evaluaron igual: equipo + Mendeley, con personas
no vistas. F1 macro sobre los 5 integrantes:

| Ejercicio | Etapa 1 antes | Etapa 1 ahora | Final antes → ahora |
|---|---|---|---|
| Lagartijas | 0.77 | **0.81** | 0.67 → 0.67 |
| Sentadillas | 0.56 | **0.71** | 0.47 → **0.60** |
| Curl de bíceps | 0.74 | 0.73 | 0.70 → 0.68 |

1. **Talón relativo** (sentadillas). Una visualización con PCA mostró que
   las sentadillas *correctas* de una persona caían lejos de las de los
   demás. La causa era el "cero" del talón: con el pie plano, a una
   persona le daba −0.10 y a otra +0.07, según la cámara. Ahora el talón
   se mide respecto al inicio y al fin de la repetición (de pie), ver
   `caracteristicas.hacer_relativas`. Con esto, la persona más afectada
   pasó de F1 0.35 a 0.94. Se probó hacer relativas también las demás
   señales: en sentadillas quedó peor que solo el talón (0.65 contra
   0.69), y en curl no cambió (0.68 contra 0.69).
2. **Filtro de calidad**: se descartan repeticiones con ángulos
   físicamente imposibles (rodilla < 40° en sentadilla, codo < 30° en
   lagartija o < 20° en curl), que son errores de MediaPipe. Eran 164 de
   ~2,950. En vivo, en vez de clasificarlas, se pide acomodar la cámara.
3. **Intentos que no ayudaron** (no se integraron):
   - *Aumentación de datos* sobre las secuencias (deformar el ritmo,
     escalar y desplazar señales, ruido): lagartijas 0.78 → 0.79,
     sentadillas 0.59 → 0.57.
   - *Calibración por persona* (restar la mediana de sus repeticiones
     correctas): entre +0.00 y +0.04, dentro del ruido.

**Ajustes basados en los apuntes del curso** (early stopping, pooling,
umbral de decisión):

- **Early stopping** con validación por persona encontró que las mejores
  épocas eran entre 5 y 60, no 150: el modelo sobreajustaba. Se dejaron
  **40 épocas fijas** y un **ensamble de 3 semillas** (misma red, distinta
  inicialización, se promedian). En lagartijas, al comparar las dos
  configuraciones cada una con su mejor umbral, la original (150 épocas,
  pooling avg, 1 semilla) ganó en todo (86% / 79% contra 83% / 75%), así
  que lagartijas se quedó con ella: lo que fallaba ahí era el umbral, no
  el número de épocas.
- **Pooling avg+max** en la CNN para curl: el máximo detecta "el error
  pasó en algún momento" aunque dure un instante. En sentadillas y
  lagartijas quedó mejor solo el promedio.
- **Umbral por ejercicio** ("no todos los errores cuestan igual"). Con 0.5
  el modelo era demasiado estricto con gente nueva: aceptaba solo el 59%
  de las lagartijas bien hechas. Se eligió el umbral que equilibra los dos
  errores, medido con la misma evaluación por persona (`evaluar` guarda
  `salidas/predicciones_<ejercicio>.csv` para revisar otros umbrales sin
  reentrenar).

**Resultado final** (los 5 integrantes como personas no vistas; incluye
las regrabaciones de todo el equipo, 7 de diciembre). Umbral elegido con la
regla "mejor promedio entre detectar errores y aceptar correctos,
detectando al menos el 70% de los errores":

| Ejercicio | Umbral | Detecta errores | Acepta correctos | F1 etapa 1 | F1 final (qué error) |
|---|---|---|---|---|---|
| Lagartijas | 0.35 | 91% | 75% | 0.84 | 0.72 |
| Sentadillas | 0.45 | 70% | 87% | 0.73 | 0.61 |
| Curl de bíceps | 0.60 | 96% | 75% | 0.87 | 0.83 |

Las regrabaciones de los videos señalados por el análisis por persona
fueron lo que más subió curl: Bruno pasó de 0.53 a 0.79 y Diego de 0.52 a
0.70 (F1 cuando el modelo no los había visto).
Reportes completos (por persona, matrices de confusión) en `salidas/`,
generados con `evaluar`.

### Versión 2 de las características (qué se corrigió y por qué)

Con los datos de las 5 personas el primer modelo (MLP sobre agregadas v1)
no pasaba de F1 ≈ 0.5 en lagartijas y sentadillas. Al revisar las señales
se encontraron errores de diseño, no falta de datos:

| Problema en v1 | Corrección en v2 |
|---|---|
| El signo de la cadera caída/elevada dependía de hacia qué lado miraba la persona en el video. | `desviacion_perpendicular_normalizada` ordena el segmento hombro→tobillo de izquierda a derecha: el signo ya no depende de la orientación. |
| El desplazamiento del codo (curl) también dependía del lado. | `codo_x_norm` se multiplica por la dirección en la que mira la persona (nariz vs. hombro) y se normaliza por el largo del torso. |
| "Talón levantado" se medía con una línea base del primer frame, que no existe si la serie empieza ya abajo. | `elevacion_talon` = (pie.y − talón.y) / largo de la espinilla: se compara el talón con la punta del pie en el mismo frame, sin línea base. |
| La duración en frames dependía de los FPS del celular de cada quien. | Se quitó; la secuencia remuestreada captura el ritmo sin depender de los FPS. |
| Videos duplicados con otro nombre inflaban clases. | `entrenar` quita repeticiones idénticas. |

Cada fila del CSV lleva `version`; `entrenar` ignora las filas de una
versión anterior y avisa quién tiene que volver a correr `extraer`.

### Historial: resultados con validación por serie (mismas personas)

Con los videos de Gadiel (antes de que el resto del equipo reextraiga con
v2), mismas series, misma partición:

| Ejercicio | v1 (MLP agregadas) | v2 (ensamble CNN-1D + MLP) |
|---|---|---|
| Lagartijas | 0.52 | **1.00** |
| Sentadillas | 0.51 | **0.80** |
| Curl de bíceps | 0.71 | **0.87** |

Modelos comparados sobre v2 (F1 macro): regresión logística, Random
Forest, Gradient Boosting, MLP, CNN-1D y el ensamble. El ensamble fue el
único que quedó entre los mejores en los 3 ejercicios (la CNN-1D sola gana
en lagartijas/sentadillas, el MLP solo en curl).

**Equipo completo (5 personas, v2, diciembre 2026)** — F1 macro:

| Ejercicio | Reps | Por serie (como la entrega) | Persona fuera (LOPO) |
|---|---|---|---|
| Lagartijas | 338 | 0.70 | 0.68 |
| Sentadillas | 391 | 0.70 | 0.51 |
| Curl de bíceps | 394 | 0.70 | 0.70 |

Por persona (validación por serie):

| | Gadiel | Bruno | Diego | Gio | Miguel |
|---|---|---|---|---|---|
| Lagartijas | 0.95 | 0.50 | 0.83 | 0.39 | 0.64 |
| Sentadillas | 0.76 | 0.78 | 0.64 | 0.41 | 0.73 |
| Curl | 0.80 | 0.66 | 0.44 | 0.55 | 0.86 |

Las celdas bajas coinciden con videos donde MediaPipe detecta solo 1–2
repeticiones o donde la repetición "correcta" se parece a un error (ver
`extraer` → REVISAR). También se probó calibrar por persona (restar la
mediana de sus repeticiones correctas): +0.00 a +0.04, dentro del ruido,
así que no se integró.

### Por qué así y no de otra forma

- **Señales de pose por repetición, no píxeles**: el póster ya redujo el
  problema a ángulos de articulaciones, que es justo lo que hace manejable
  entrenar con pocos videos del equipo (una CNN/LSTM sobre píxeles
  necesitaría muchísimos más datos). La CNN-1D trabaja sobre esas señales
  (≈ 5 canales × 20 puntos), no sobre video, por eso entrena en segundos.
- **Un modelo por ejercicio, no uno solo para los 3**: cada ejercicio
  tiene su propio conjunto de errores y de ángulos relevantes; mezclarlos en
  una sola salida solo complica el problema sin ninguna ventaja.
- **Segmentación por repetición, no clasificación frame a frame**: así es
  como lo pide la práctica ("si cada repetición está bien hecha"), y además
  evita que un solo frame ruidoso (MediaPipe pierde un punto un instante)
  arruine la predicción — se agregan varios frames antes de decidir.

## Decisiones y limitaciones (léelas antes de grabar)

- **Vista lateral, cuerpo completo en cuadro**, igual que el póster. Todos
  los ángulos están pensados para esa cámara; una toma frontal da ángulos
  sin sentido.
- **"Rodillas hacia adentro" (sentadillas) se quedó fuera de esta primera
  versión.** El póster mismo lo marca como "requiere toma frontal": el valgo
  de rodilla no se puede medir desde la vista lateral que usan los demás
  ángulos de sentadillas, y pedir una segunda cámara (o cambiar de ángulo a
  media sesión) complica demasiado la grabación para lo que da. Si el equipo
  quiere agregarlo después, la señal (distancia horizontal rodilla-tobillo
  en vista frontal) se calcularía aparte, con su propio modelo.
- **Lagartijas es el ejercicio más difícil para MediaPipe**: el cuerpo
  horizontal es una pose menos común en los datos con los que se entrenó
  Pose Landmarker, así que pierde puntos más seguido que en los otros dos
  ejercicios (de pie). Ayuda grabar un poco en diagonal (no al ras del
  piso) y con buena luz. Es justo lo que ya anotó el póster con lo de
  "lado lejano" y la variante de rodillas apoyadas.
- **Cómo se detecta dónde empieza/termina cada repetición**
  (`caida_minima_grados` en `config.py`, ver `segmentacion.py`): al
  principio se usaba un umbral de ángulo absoluto ("repetición = el codo
  bajó de 110°"), pero con las primeras grabaciones del equipo (2
  personas) se vio que el ángulo mínimo real de una repetición depende
  mucho del brazo/cuerpo de cada quien — el mismo umbral dejaba fuera
  repeticiones válidas de una persona (sobre todo las de
  `no_bajar_suficiente`, que por definición son las más cercanas al punto
  de partida) mientras funcionaba bien para otra. Se cambió a **caída
  relativa**: cuenta como repetición cualquier bajada de al menos
  `caida_minima_grados` desde el último punto más alto, sin importar en
  qué ángulo absoluto pase eso. Son valores iniciales razonables, no
  calibrados a fondo todavía — si a alguien del equipo le detecta muy
  pocas repeticiones en un video que sí tiene varias, avisen en el grupo
  antes de cambiar el valor por su cuenta.
- **El codo "se adelanta" en el curl se mide en 2D (desplazamiento
  horizontal en la imagen), no en profundidad real.** MediaPipe sí da una
  z aproximada, pero es menos confiable que x/y con una sola cámara; en
  vista lateral, que el codo se adelante SÍ se ve como desplazamiento
  horizontal, así que no hace falta la z.

## Datos: videos propios + dataset de apoyo

El taxonomía de errores (cadera caída vs. elevada, talones levantados,
codo que se adelanta, etc.) es específica de este póster — no existe un
dataset público ya etiquetado así. **La fuente principal son videos
propios del equipo**, grabados dos veces a propósito: repeticiones
correctas Y repeticiones con cada error específico, exagerado a propósito
para que quede claro (ver [GUIA_EQUIPO.md](GUIA_EQUIPO.md)). Es más fácil
de lo que suena: en vez de esperar a cometer el error por accidente,
cada quien hace el error adrede y lo etiqueta con la carpeta correcta.

Para que el modelo no se sobreajuste a los 5 integrantes se agregó un
dataset público con push-up, sentadilla y curl de bíceps etiquetados
"good"/"bad", grabados en un gimnasio:

> Sai Prashanth D., Kamath P., Bhandary R., Pai S. A., Pratham P. N.,
> Advith P., Mashetty A. *A Multi-View Raw Video Dataset of Seven Fitness
> Exercises with Good/Bad Form Labels*. Mendeley Data, v3.
> DOI [10.17632/kgbb3yn47p.3](https://doi.org/10.17632/kgbb3yn47p.3).
> Licencia [CC BY 4.0](http://creativecommons.org/licenses/by/4.0).
> Cambios: se usa solo la vista lateral; "good" → `correcto`, "bad" →
> `incorrecto_generico`; de cada video se extraen nuestras
> características por repetición (no se redistribuyen los videos).

Se usa solo en la etapa 1 (correcto/incorrecto). No sustituye a los videos
propios con errores específicos, solo los complementa. Ver
`importar_mendeley.py` (solo una persona del equipo necesita correrlo: las
filas `mendeley_sNNN` viajan en el CSV).

## Archivos

| Archivo | Descripción |
|---|---|
| `Evaluador_Ejercicios.py` | Punto de entrada único (`extraer` / `entrenar` / `evaluar` / `tiempo-real`). |
| `config.py` | Puntos de MediaPipe, ángulos y umbrales por ejercicio, etiquetas, hiperparámetros. |
| `pose_utils.py` | Wrapper de MediaPipe Pose (Tasks API) y geometría (ángulos, lado visible, desviaciones con signo). |
| `caracteristicas.py` | Landmarks de un frame → señales del ejercicio; señales de una repetición → vector agregado. |
| `segmentacion.py` | Máquina de estados que detecta dónde empieza y termina cada repetición. |
| `modelo.py` | Modelo de dos etapas (correcto/incorrecto → qué error), cada una ensamble CNN-1D + MLP. |
| `extraer_caracteristicas.py` | `data/propios/.../*.mp4` → `data/caracteristicas/<ejercicio>.csv` (avisa videos con conteo de repeticiones raro). |
| `entrenar.py` | Entrena el modelo final de cada ejercicio con todas las repeticiones (lo que usa `tiempo-real`). |
| `evaluar.py` | Validación cruzada agrupada por persona (o `--por-serie`): reportes y matrices de confusión. |
| `tiempo_real.py` | Evaluación en vivo con la webcam (o con `--video` para probar con un video grabado). |
| `interfaz.py` | Interfaz del evaluador en vivo: cámara con esqueleto + panel con resultado, contadores, historial y errores detectados. |
| `importar_mendeley.py` | Importa la vista lateral del dataset de Mendeley directo desde su .zip. |
| `data/propios/<ejercicio>/<etiqueta>/<persona>/` | Videos del equipo (no van a Git, ver `.gitignore`). |
| `data/caracteristicas/*.csv` | Características ya extraídas, por repetición (sí van a Git, son pequeños). |
| `salidas/` | Modelos entrenados (`.pt`, pesan poco, sí van a Git), métricas y matrices de confusión. |

## Cómo ejecutar

```powershell
# mediapipe no soporta Python 3.14 todavía -- usar Python 3.11
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python Evaluador_Ejercicios.py extraer                       # videos -> características (CSV)
.venv\Scripts\python Evaluador_Ejercicios.py entrenar                      # entrena los 3 modelos
.venv\Scripts\python Evaluador_Ejercicios.py evaluar                       # validación con personas no vistas
.venv\Scripts\python Evaluador_Ejercicios.py evaluar --por-serie           # deja fuera videos (más optimista)
.venv\Scripts\python Evaluador_Ejercicios.py tiempo-real --ejercicio sentadillas   # webcam en vivo
```

El modelo de MediaPipe Pose (`pose_landmarker_full.task`, ~30 MB) se
descarga solo la primera vez que se usa (`pose_utils.descargar_modelo_mediapipe`).

Cada subcomando acepta `--ejercicio {lagartijas,sentadillas,curl_biceps}`
para correr sobre uno solo en vez de los 3 (`tiempo-real` lo requiere
siempre, porque hay que decirle a la cámara qué ejercicio esperar).

No hay notebook de Colab para esta práctica: el modelo entrena sobre un
puñado de números por repetición — toma segundos en CPU, así que no hace
falta GPU gratuita ni notebook aparte.

**Cómo se mide**: `entrenar` usa todas las repeticiones para el modelo
final. Las métricas que se reportan salen de `evaluar`, que entrena
modelos nuevos dejando fuera **personas completas**, porque el día de la
entrega el profe escoge al azar a alguien del grupo.
