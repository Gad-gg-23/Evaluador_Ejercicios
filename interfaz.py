"""
Interfaz gráfica del evaluador en vivo (solo dibujo, sin lógica del modelo).

Arma un lienzo de 1280x720: a la izquierda la cámara con el esqueleto y a la
derecha un panel con el ejercicio, el resultado de la última repetición en
grande, la confianza, los contadores, el historial de repeticiones, el ángulo
en vivo y las teclas. Usa OpenCV + Pillow (Pillow ya viene con matplotlib),
así que no agrega dependencias; Pillow permite escribir acentos y la "ñ", que
cv2.putText no soporta.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ANCHO, ALTO = 1280, 720
ANCHO_PANEL = 420
ANCHO_CAMARA = ANCHO - ANCHO_PANEL

# colores en RGB (Pillow)
FONDO = (24, 26, 32)
TARJETA = (36, 39, 48)
TEXTO = (236, 238, 242)
TEXTO_SUAVE = (150, 156, 170)
VERDE = (46, 160, 90)
ROJO = (205, 55, 60)
GRIS = (95, 100, 115)
AZUL = (70, 140, 230)
ESQUELETO_BGR = (255, 200, 0)

NOMBRES_ERROR = {
    "cadera_caida": "Cadera caída",
    "cadera_elevada": "Cadera elevada",
    "no_bajar_suficiente": "No bajas lo suficiente",
    "inclinarse_demasiado": "Te inclinas demasiado",
    "talones_levantados": "Talones levantados",
    "balancear_torso": "Balanceas el torso",
    "codo_se_adelanta": "El codo se adelanta",
    "no_completar_movimiento": "No completas el movimiento",
}

CONSEJOS = {
    "lagartijas": "Cámara de lado, a la altura de la cadera, cuerpo completo en cuadro.",
    "sentadillas": "Cámara de lado, cuerpo completo con los pies y algo de piso.",
    "curl_biceps": "Cámara de lado, de la cabeza a la cadera como mínimo.",
}

_RUTAS_FUENTE = [
    "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_RUTAS_FUENTE_NEGRITA = [
    "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
_cache_fuentes = {}


def fuente(tamano, negrita=False):
    clave = (tamano, negrita)
    if clave not in _cache_fuentes:
        f = None
        for ruta in (_RUTAS_FUENTE_NEGRITA if negrita else _RUTAS_FUENTE):
            if Path(ruta).exists():
                f = ImageFont.truetype(ruta, tamano)
                break
        _cache_fuentes[clave] = f or ImageFont.load_default(size=tamano)
    return _cache_fuentes[clave]


def nombre_resultado(resultado):
    """Texto grande de la tarjeta para un resultado {'estado', 'error'}."""
    if resultado is None:
        return "Esperando..."
    if resultado["estado"] == "correcto":
        return "CORRECTO"
    if resultado["estado"] == "no_valida":
        return "NO VÁLIDA"
    return NOMBRES_ERROR.get(resultado["error"], resultado["error"].replace("_", " "))


def _color_estado(estado):
    return {"correcto": VERDE, "incorrecto": ROJO, "no_valida": GRIS}.get(estado, GRIS)


def dibujar_esqueleto(frame, landmarks, conexiones, visibilidad_minima):
    alto, ancho = frame.shape[:2]
    grosor = max(2, ancho // 320)
    for a, b in conexiones:
        pa = (int(landmarks[a].x * ancho), int(landmarks[a].y * alto))
        pb = (int(landmarks[b].x * ancho), int(landmarks[b].y * alto))
        cv2.line(frame, pa, pb, ESQUELETO_BGR, grosor, cv2.LINE_AA)
    for lm in landmarks:
        if lm.visibility >= visibilidad_minima:
            cv2.circle(frame, (int(lm.x * ancho), int(lm.y * alto)), grosor + 2, ESQUELETO_BGR, -1, cv2.LINE_AA)


def _envolver(draw, texto, f, ancho_max):
    palabras, lineas, actual = texto.split(), [], ""
    for p in palabras:
        prueba = (actual + " " + p).strip()
        if draw.textlength(prueba, font=f) <= ancho_max:
            actual = prueba
        else:
            lineas.append(actual); actual = p
    if actual:
        lineas.append(actual)
    return lineas


def componer(frame_bgr, estado):
    """
    Regresa el lienzo BGR de 1280x720 listo para cv2.imshow.

    estado: dict con
      ejercicio, nombre_ejercicio, resultado (None o {'estado','error','confianza'}),
      total, correctas, incorrectas, historial (lista de 'correcto'/'incorrecto'/'no_valida'),
      angulo (float o None), angulo_rango (min, max), persona_detectada (bool), fps (float),
      errores_posibles (lista), conteo_errores (dict error -> veces),
      destello (0..1: resalta la tarjeta justo después de una repetición)
    """
    lienzo = np.empty((ALTO, ANCHO, 3), dtype=np.uint8)
    lienzo[:] = FONDO[::-1]

    # ---- cámara (ajustada sin deformar; se copia directo, sin pasar por Pillow) ----
    if frame_bgr is not None:
        h, w = frame_bgr.shape[:2]
        esc = min(ANCHO_CAMARA / w, ALTO / h)
        nw, nh = int(w * esc), int(h * esc)
        chico = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0, y0 = (ANCHO_CAMARA - nw) // 2, (ALTO - nh) // 2
        lienzo[y0:y0 + nh, x0:x0 + nw] = chico

    # aviso sobre la cámara si no hay persona (parche pequeño, se cachea)
    if not estado.get("persona_detectada", True):
        aviso = _aviso_sin_persona()
        ah, aw = aviso.shape[:2]; ax = (ANCHO_CAMARA - aw) // 2
        lienzo[20:20 + ah, ax:ax + aw] = aviso
    if estado.get("fps"):
        cv2.putText(lienzo, f"{estado['fps']:.0f} FPS", (ANCHO_CAMARA - 80, ALTO - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    # ---- panel derecho: se dibuja con Pillow solo cuando cambia su contenido ----
    panel, geo = _panel_cacheado(estado)
    panel = panel.copy()
    # destello alrededor de la tarjeta justo después de una repetición
    brillo = estado.get("destello", 0.0)
    if brillo > 0:
        x0, y0, x1, y1 = geo["tarjeta"]
        col = tuple(int(c * brillo + f * (1 - brillo)) for c, f in zip(geo["color_tarjeta"][::-1], FONDO[::-1]))
        cv2.rectangle(panel, (x0 - 5, y0 - 5), (x1 + 5, y1 + 5), col, 3, cv2.LINE_AA)
    # barra del ángulo en vivo
    ang = estado.get("angulo")
    bx0, by0, bx1, by1 = geo["barra_angulo"]
    if ang is not None:
        amin, amax = estado.get("angulo_rango", (30, 180))
        frac = (float(np.clip(ang, amin, amax)) - amin) / (amax - amin)
        cv2.rectangle(panel, (bx0, by0), (int(bx0 + (bx1 - bx0) * frac), by1), AZUL[::-1], -1, cv2.LINE_AA)
        t = f"{ang:.0f} deg"
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(panel, t, (bx1 - tw, by0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXTO[::-1], 1, cv2.LINE_AA)
    lienzo[:, ANCHO_CAMARA:] = panel
    return lienzo


_cache_panel = {"clave": None}


def _panel_cacheado(estado):
    res = estado.get("resultado")
    clave = (estado["ejercicio"], estado["nombre_ejercicio"],
             None if res is None else (res["estado"], res["error"], round(res["confianza"], 2)),
             estado["total"], estado["correctas"], estado["incorrectas"], tuple(estado.get("historial", [])[-12:]),
             tuple(sorted(estado.get("conteo_errores", {}).items())), tuple(estado.get("errores_posibles", [])))
    if _cache_panel["clave"] != clave:
        _cache_panel["clave"] = clave
        _cache_panel["valor"] = _dibujar_panel(estado)
    return _cache_panel["valor"]


def _dibujar_panel(estado):
    geo = {}
    img = Image.new("RGB", (ANCHO_PANEL, ALTO), FONDO)
    d = ImageDraw.Draw(img, "RGBA")
    px, m = 0, 22
    ancho_util = ANCHO_PANEL - 2 * m
    ANCHO_P = ANCHO_PANEL

    # ---- encabezado ----
    y = 18
    d.text((px + m, y), "EVALUADOR DE EJERCICIOS", font=fuente(15, True), fill=TEXTO_SUAVE); y += 24
    d.text((px + m, y), estado["nombre_ejercicio"], font=fuente(34, True), fill=TEXTO); y += 50

    # ---- tarjeta de resultado ----
    res = estado.get("resultado")
    color = _color_estado(res["estado"]) if res else GRIS
    alto_tarjeta = 150
    geo["tarjeta"] = (px + m, y, ANCHO_P - m, y + alto_tarjeta)
    geo["color_tarjeta"] = color
    d.rounded_rectangle([px + m, y, ANCHO_P - m, y + alto_tarjeta], 16, fill=color)
    d.text((px + m + 18, y + 14), "ÚLTIMA REPETICIÓN", font=fuente(14, True), fill=(255, 255, 255, 200))
    titulo = nombre_resultado(res)
    tam = 40
    while d.textlength(titulo, font=fuente(tam, True)) > ancho_util - 36 and tam > 22:
        tam -= 2
    d.text((px + m + 18, y + 40), titulo, font=fuente(tam, True), fill=(255, 255, 255))
    if res and res["estado"] == "incorrecto":
        sub = "Incorrecto"
    elif res and res["estado"] == "no_valida":
        sub = "Acomoda la cámara: de lado y cuerpo completo"
    elif res:
        sub = "¡Bien hecho!"
    else:
        sub = "Haz una repetición completa"
    d.text((px + m + 18, y + 92), sub, font=fuente(17), fill=(255, 255, 255, 230))
    # barra de confianza
    if res and res["estado"] != "no_valida":
        conf = max(0.0, min(1.0, res["confianza"]))
        bx0, by = px + m + 18, y + alto_tarjeta - 22
        bx1 = ANCHO_P - m - 70
        d.rounded_rectangle([bx0, by, bx1, by + 8], 4, fill=(255, 255, 255, 70))
        d.rounded_rectangle([bx0, by, bx0 + (bx1 - bx0) * conf, by + 8], 4, fill=(255, 255, 255))
        d.text((bx1 + 10, by - 6), f"{conf:.0%}", font=fuente(15, True), fill=(255, 255, 255))
    y += alto_tarjeta + 22

    # ---- contadores ----
    cajas = [("Repeticiones", estado["total"], TEXTO), ("Correctas", estado["correctas"], VERDE),
             ("Incorrectas", estado["incorrectas"], ROJO)]
    ancho_caja = (ancho_util - 2 * 10) / 3
    for i, (et, val, col) in enumerate(cajas):
        x = px + m + i * (ancho_caja + 10)
        d.rounded_rectangle([x, y, x + ancho_caja, y + 78], 12, fill=TARJETA)
        f = fuente(32, True); s = str(val)
        d.text((x + (ancho_caja - d.textlength(s, font=f)) / 2, y + 8), s, font=f, fill=col)
        f2 = fuente(13); d.text((x + (ancho_caja - d.textlength(et, font=f2)) / 2, y + 52), et, font=f2, fill=TEXTO_SUAVE)
    y += 96

    # ---- historial ----
    d.text((px + m, y), "Historial", font=fuente(14, True), fill=TEXTO_SUAVE); y += 24
    hist = estado.get("historial", [])[-12:]
    lado, sep = 26, 6
    for i in range(12):
        x = px + m + i * (lado + sep)
        if i < len(hist):
            d.rounded_rectangle([x, y, x + lado, y + lado], 6, fill=_color_estado(hist[i]))
        else:
            d.rounded_rectangle([x, y, x + lado, y + lado], 6, outline=TARJETA, width=2)
    y += lado + 22

    # ---- ángulo en vivo (pista; el valor se dibuja en cada cuadro) ----
    d.text((px + m, y), "Movimiento", font=fuente(14, True), fill=TEXTO_SUAVE)
    y += 24
    d.rounded_rectangle([px + m, y, ANCHO_P - m, y + 12], 6, fill=TARJETA)
    geo["barra_angulo"] = (px + m, y, ANCHO_P - m, y + 12)
    y += 32

    # ---- resumen por tipo de error ----
    errores = estado.get("errores_posibles", [])
    if errores:
        d.text((px + m, y), "Errores detectados", font=fuente(14, True), fill=TEXTO_SUAVE); y += 24
        conteo = estado.get("conteo_errores", {})
        for e in errores:
            n = conteo.get(e, 0)
            d.text((px + m, y), NOMBRES_ERROR.get(e, e), font=fuente(15), fill=TEXTO if n else TEXTO_SUAVE)
            t = str(n); f = fuente(15, True)
            d.text((ANCHO_P - m - d.textlength(t, font=f), y), t, font=f, fill=ROJO if n else TEXTO_SUAVE)
            y += 23
        y += 14

    # ---- consejo ----
    for linea in _envolver(d, CONSEJOS.get(estado["ejercicio"], ""), fuente(14), ancho_util):
        d.text((px + m, y), linea, font=fuente(14), fill=TEXTO_SUAVE); y += 19

    # ---- teclas (abajo) ----
    teclas = "[1] Lagartijas   [2] Sentadillas   [3] Curl"
    teclas2 = "[R] Reiniciar contadores   [Q] Salir"
    d.text((px + m, ALTO - 50), teclas, font=fuente(14), fill=TEXTO_SUAVE)
    d.text((px + m, ALTO - 28), teclas2, font=fuente(14), fill=TEXTO_SUAVE)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), geo


_cache_aviso = {}


def _aviso_sin_persona():
    if "a" not in _cache_aviso:
        msg = "No se detecta a la persona: colócate de lado y con el cuerpo completo"
        f = fuente(20, True)
        tw = int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(msg, font=f))
        im = Image.new("RGB", (tw + 28, 40), (20, 20, 20))
        ImageDraw.Draw(im).text((14, 8), msg, font=f, fill=(255, 210, 90))
        _cache_aviso["a"] = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    return _cache_aviso["a"]
