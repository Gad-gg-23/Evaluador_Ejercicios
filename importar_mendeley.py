"""
Importa videos del dataset público de Mendeley a la estructura que espera
extraer_caracteristicas.py: data/propios/<ejercicio>/<etiqueta>/<persona>/.

Dataset: "A Multi-View Raw Video Dataset of Seven Fitness Exercises with
Good/Bad Form Labels" (Mendeley Data, DOI 10.17632/kgbb3yn47p.3, licencia
CC BY 4.0). 26 personas grabadas en un gimnasio, 3 vistas (front, side,
diagonal), etiqueta de calidad good/bad.

Para qué sirve: el día de la evaluación el profe escoge a alguien del grupo
al azar, o sea una persona que el modelo NO vio. Con solo 5 integrantes el
modelo aprende "cómo nos movemos nosotros". Las 26 personas de Mendeley le
dan variedad de cuerpos, cámaras y gimnasios para la decisión
correcto/incorrecto. No traen el error específico del póster, así que:
  good -> "correcto"
  bad  -> "incorrecto_generico"  (solo entrena la etapa correcto/incorrecto;
                                  la etapa "qué error" usa solo los videos
                                  del equipo, ver modelo.py)

Se leen los videos directo del .zip (sin descomprimir los 3 GB) y solo se
copian las vistas útiles: "side" (la misma que usa el equipo) y, opcional,
"diagonal". La vista frontal no sirve: los ángulos están pensados para
vista lateral.

Uso:
    1. Baja "Dataset Exercise-wise.zip" de
       https://data.mendeley.com/datasets/kgbb3yn47p a data/mendeley_bruto/
       (ignorada por Git).
    2. python importar_mendeley.py --zip data/mendeley_bruto/exercise_wise.zip
    3. python Evaluador_Ejercicios.py extraer

Solo una persona del equipo necesita hacer esto: las filas extraídas
(persona "mendeley_sNNN") quedan en el CSV y viajan por Git como las de
cualquier integrante.
"""

import argparse
import re
import shutil
import zipfile
from pathlib import Path

import config

MAPEO_EJERCICIO = {"push_up": "lagartijas", "squat": "sentadillas", "bicep_curl": "curl_biceps"}
MAPEO_CALIDAD = {"good": "correcto", "bad": "incorrecto_generico"}
PATRON = re.compile(
    r"subject_(\d+)_(" + "|".join(MAPEO_EJERCICIO) + r")_(good|bad)_(front|side|diagonal)\.mp4$", re.IGNORECASE
)


def main():
    parser = argparse.ArgumentParser(description="Importa el dataset de Mendeley desde su .zip.")
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--vistas", default="side", help="vistas separadas por coma (side,diagonal)")
    args = parser.parse_args()
    vistas = {v.strip().lower() for v in args.vistas.split(",")}

    copiados, ya_estaban = 0, 0
    with zipfile.ZipFile(args.zip) as z:
        for info in z.infolist():
            m = PATRON.search(info.filename.replace("\\", "/").split("/")[-1])
            if not m or m.group(4).lower() not in vistas:
                continue
            sujeto, ej_origen, calidad, vista = m.group(1), m.group(2).lower(), m.group(3).lower(), m.group(4).lower()
            ejercicio, etiqueta = MAPEO_EJERCICIO[ej_origen], MAPEO_CALIDAD[calidad]
            destino = (config.RUTA_VIDEOS_PROPIOS / ejercicio / etiqueta / f"mendeley_s{int(sujeto):03d}"
                       / f"{vista}.mp4")
            if destino.exists() and destino.stat().st_size == info.file_size:
                ya_estaban += 1
                continue
            destino.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as origen, open(destino, "wb") as salida:
                shutil.copyfileobj(origen, salida)
            copiados += 1

    print(f"{copiados} video(s) copiados ({ya_estaban} ya estaban) a {config.RUTA_VIDEOS_PROPIOS}.")


if __name__ == "__main__":
    main()
