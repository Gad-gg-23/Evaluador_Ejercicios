"""
Evaluador de ejercicios en vivo: abre la webcam, detecta la pose con
MediaPipe, segmenta repeticiones por el ángulo clave del ejercicio elegido
y, al completar cada repetición, la clasifica con el modelo entrenado
(correcto / error específico). La interfaz (interfaz.py) muestra la cámara
con el esqueleto y un panel con el resultado, contadores e historial.

Uso:
    python tiempo_real.py --ejercicio sentadillas
    python tiempo_real.py --ejercicio lagartijas --camara 1
    python tiempo_real.py --ejercicio curl_biceps --video ruta/al/video.mp4   # probar con un video grabado

Controles (con la ventana seleccionada):
    1 / 2 / 3  cambiar a lagartijas / sentadillas / curl de bíceps
    r          reiniciar contadores
    q o Esc    salir
"""

import argparse
import time

import cv2
import pandas as pd

import caracteristicas
import config
import interfaz
import modelo
import pose_utils
import segmentacion

CONEXIONES_ESQUELETO = [
    (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 12), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]
TECLAS_EJERCICIO = {ord("1"): "lagartijas", ord("2"): "sentadillas", ord("3"): "curl_biceps"}
VENTANA = "Evaluador de ejercicios"


def cargar_modelo(ejercicio):
    ruta_modelo = config.RUTA_SALIDAS / f"modelo_{ejercicio}.pt"
    if not ruta_modelo.with_name(ruta_modelo.stem + "_binario.pt").exists():
        raise FileNotFoundError(
            f"No existe {ruta_modelo}. Corre primero extraer_caracteristicas.py y entrenar.py "
            f"para '{ejercicio}'."
        )
    return modelo.ModeloDosEtapas.cargar(ruta_modelo)


def clasificar_repeticion(clasificador, frames_rep, ejercicio):
    """Regresa {'estado': correcto|incorrecto|no_valida, 'error': nombre o None, 'confianza': 0..1}."""
    fila = pd.DataFrame([caracteristicas.agregar_repeticion(frames_rep, ejercicio)])
    if caracteristicas.fuera_de_limites(fila, ejercicio)[0]:
        return {"estado": "no_valida", "error": None, "confianza": 0.0}
    fila = caracteristicas.hacer_relativas(fila, ejercicio)
    p_correcto, finales, _p_error = clasificador.predecir_detalle(fila)
    if finales[0] == modelo.ETIQUETA_CORRECTO:
        return {"estado": "correcto", "error": None, "confianza": float(p_correcto[0])}
    return {"estado": "incorrecto", "error": finales[0], "confianza": float(1 - p_correcto[0])}


def texto_resultado(res):
    if res["estado"] == "correcto":
        return "CORRECTO"
    if res["estado"] == "no_valida":
        return "NO VÁLIDA (acomoda la cámara)"
    return f"INCORRECTO: {res['error']}"


class Sesion:
    """Estado de un ejercicio: modelo, segmentador y contadores."""

    def __init__(self, ejercicio):
        self.cambiar(ejercicio)

    def cambiar(self, ejercicio):
        self.ejercicio = ejercicio
        self.cfg = config.EJERCICIOS[ejercicio]
        self.clasificador = cargar_modelo(ejercicio)
        self.reiniciar()

    def reiniciar(self):
        self.segmentador = segmentacion.SegmentadorRepeticiones(self.cfg["caida_minima_grados"])
        self.resultado, self.historial = None, []
        self.conteo_errores = {}
        self.correctas = self.incorrectas = 0
        self.momento_ultima = -10.0

    def estado_interfaz(self, angulo, persona, fps):
        destello = max(0.0, 1.0 - (time.perf_counter() - self.momento_ultima) / 0.8)
        return {
            "ejercicio": self.ejercicio, "nombre_ejercicio": self.cfg["nombre_legible"],
            "resultado": self.resultado, "total": len(self.historial),
            "correctas": self.correctas, "incorrectas": self.incorrectas,
            "historial": self.historial, "angulo": angulo, "angulo_rango": (30, 180),
            "persona_detectada": persona, "fps": fps, "destello": destello,
            "errores_posibles": [e for e in self.cfg["etiquetas"] if e != modelo.ETIQUETA_CORRECTO],
            "conteo_errores": self.conteo_errores,
        }


def main():
    parser = argparse.ArgumentParser(description="Evaluador de ejercicios en vivo con la webcam.")
    parser.add_argument("--ejercicio", choices=config.LISTA_EJERCICIOS, default="sentadillas")
    parser.add_argument("--camara", type=int, default=config.CAMARA_INDICE)
    parser.add_argument("--video", default=None, help="usar un video grabado en lugar de la webcam (para probar)")
    args = parser.parse_args()

    sesion = Sesion(args.ejercicio)
    detector = pose_utils.DetectorPose()
    captura = cv2.VideoCapture(args.video if args.video else args.camara)
    fps_video = captura.get(cv2.CAP_PROP_FPS) or 30.0
    if not captura.isOpened():
        print("No se pudo abrir la cámara. Cierra otros programas que la usen (Zoom, Teams) o prueba --camara 1.")
        return

    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(VENTANA, interfaz.ANCHO, interfaz.ALTO)
    inicio = time.perf_counter()
    num_frame, fps, t_prev = 0, 0.0, time.perf_counter()
    print("Evaluador de ejercicios (vista lateral). Teclas: 1/2/3 ejercicio, r reiniciar, q salir.")

    try:
        while True:
            ok, frame = captura.read()
            if not ok:
                if args.video:
                    print("Fin del video.")
                else:
                    print("No se pudo leer la cámara.")
                break
            alto, ancho = frame.shape[:2]
            if args.video:
                timestamp_ms = int(num_frame * 1000 / fps_video)
            else:
                timestamp_ms = int((time.perf_counter() - inicio) * 1000)
            num_frame += 1

            landmarks = detector.detectar(frame, timestamp_ms)
            angulo = None
            if landmarks is not None:
                interfaz.dibujar_esqueleto(frame, landmarks, CONEXIONES_ESQUELETO, config.VISIBILIDAD_MINIMA)
                senales, _lado, _vis = caracteristicas.calcular_senales_frame(landmarks, sesion.ejercicio, ancho, alto)
                if senales is not None:
                    angulo = senales["_angulo_rep"]
                    rep = sesion.segmentador.agregar_frame(angulo, senales)
                    if rep is not None and len(rep) >= 3:
                        res = clasificar_repeticion(sesion.clasificador, rep, sesion.ejercicio)
                        sesion.resultado = res
                        sesion.historial.append(res["estado"])
                        sesion.correctas += res["estado"] == "correcto"
                        sesion.incorrectas += res["estado"] == "incorrecto"
                        if res["error"]:
                            sesion.conteo_errores[res["error"]] = sesion.conteo_errores.get(res["error"], 0) + 1
                        sesion.momento_ultima = time.perf_counter()
                        print(f"Repetición {len(sesion.historial)}: {texto_resultado(res)} ({res['confianza']:.0%})")

            ahora = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(ahora - t_prev, 1e-6)); t_prev = ahora
            cv2.imshow(VENTANA, interfaz.componer(frame, sesion.estado_interfaz(angulo, landmarks is not None, fps)))

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla == ord("r"):
                sesion.reiniciar()
            elif tecla in TECLAS_EJERCICIO and TECLAS_EJERCICIO[tecla] != sesion.ejercicio:
                sesion.cambiar(TECLAS_EJERCICIO[tecla])
                print(f"Ejercicio: {sesion.cfg['nombre_legible']}")
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:  # cerraron la ventana con la X
                break
    finally:
        captura.release()
        cv2.destroyAllWindows()
        detector.cerrar()


if __name__ == "__main__":
    main()
