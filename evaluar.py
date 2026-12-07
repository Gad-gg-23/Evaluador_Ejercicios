"""
Métricas honestas del modelo de dos etapas (ver modelo.py) con VALIDACIÓN
CRUZADA AGRUPADA POR PERSONA: en cada partición se entrena un modelo nuevo
(mismos hiperparámetros que entrenar.py) y se prueba con personas que ese
modelo nunca vio. Así se simula el día de la entrega: el profe escoge al
azar a alguien del grupo.

Se reporta:
  1. Etapa 1, correcto vs incorrecto (lo que se evalúa en la entrega):
     sobre todas las repeticiones y separado equipo / Mendeley.
  2. Resultado final (correcto o qué error) sobre las repeticiones del
     equipo, que son las únicas con el error específico etiquetado.
  3. Etapa 1 por cada integrante del equipo (cuando a esa persona no la vio).

--por-serie: en vez de dejar fuera personas, deja fuera videos (las mismas
personas aparecen en entrenamiento y prueba). Es más optimista; solo sirve
para comparar.

Guarda reportes y matrices de confusión en salidas/.

Uso:
    python evaluar.py
    python evaluar.py --ejercicio curl_biceps
    python evaluar.py --por-serie
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import config
import entrenar
import modelo

PARTICIONES = 5


def predicciones_cruzadas(df, ejercicio, etiquetas, por_serie=False):
    """Regresa (prob_correcto, etiqueta_final) por repetición, siempre predichas sin haber visto su grupo."""
    grupos = df["serie" if por_serie else "persona"].to_numpy()
    y_binaria = modelo.ModeloDosEtapas.a_binario(df["etiqueta"]).to_numpy()
    divisor = StratifiedGroupKFold(PARTICIONES, shuffle=True, random_state=config.RANDOM_STATE)
    p_correcto = np.zeros(len(df))
    finales = np.empty(len(df), dtype=object)
    errores = np.empty(len(df), dtype=object)
    for i, (idx_train, idx_prueba) in enumerate(divisor.split(df, y_binaria, grupos), 1):
        m = modelo.ModeloDosEtapas(ejercicio, etiquetas).entrenar(df.iloc[idx_train])
        pc, fin, _ = m.predecir_detalle(df.iloc[idx_prueba])
        p_correcto[idx_prueba], finales[idx_prueba] = pc, fin
        errores[idx_prueba] = [m.errores[i] for i in m.tipo_error.predecir(df.iloc[idx_prueba])]
        print(f"  partición {i}/{PARTICIONES} lista")
    return p_correcto, finales, errores


def guardar_matriz(y, y_pred, etiquetas, titulo, ruta_png):
    matriz = confusion_matrix(y, y_pred, labels=etiquetas)
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(matriz, display_labels=etiquetas).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(ruta_png)
    plt.close(fig)


def f1(y, y_pred):
    return f1_score(y, y_pred, average="macro", zero_division=0) if len(y) else float("nan")


def evaluar_ejercicio(ejercicio, por_serie):
    modo = "por serie" if por_serie else "personas no vistas"
    print(f"\n=== Evaluando {ejercicio} ({modo}) ===")
    df = entrenar.cargar_datos(ejercicio)
    etiquetas = config.EJERCICIOS[ejercicio]["etiquetas"]
    if df["persona"].nunique() < PARTICIONES:
        print(f"  Se necesitan al menos {PARTICIONES} personas.")
        return

    p_correcto, finales, errores = predicciones_cruzadas(df, ejercicio, etiquetas, por_serie)
    bin_real = modelo.ModeloDosEtapas.a_binario(df["etiqueta"]).to_numpy()
    umbral = config.EJERCICIOS[ejercicio]["umbral_correcto"]
    bin_pred = np.where(p_correcto >= umbral, modelo.ETIQUETA_CORRECTO, modelo.ETIQUETA_INCORRECTO)
    externas = df["persona"].str.startswith(config.PREFIJO_MENDELEY).to_numpy()
    equipo = ~externas

    binarias = [modelo.ETIQUETA_CORRECTO, modelo.ETIQUETA_INCORRECTO]
    rep_bin = classification_report(bin_real, bin_pred, labels=binarias, zero_division=0, digits=3)
    rep_final = classification_report(df["etiqueta"].to_numpy()[equipo], finales[equipo], labels=etiquetas,
                                      zero_division=0, digits=3)

    lineas = [
        f"{ejercicio} - {modo}",
        "",
        "ETAPA 1: correcto vs incorrecto (todas las repeticiones)",
        rep_bin,
        f"(umbral correcto = {umbral}; recall 'incorrecto' = errores detectados, recall 'correcto' = correctos aceptados)",
        f"F1 macro etapa 1: total {f1(bin_real, bin_pred):.3f} | "
        f"equipo {f1(bin_real[equipo], bin_pred[equipo]):.3f} | "
        f"Mendeley {f1(bin_real[externas], bin_pred[externas]):.3f}",
        "",
        "Etapa 1 por integrante del equipo:",
    ]
    for persona in sorted(df.loc[equipo, "persona"].unique()):
        mk = (df["persona"] == persona).to_numpy()
        lineas.append(f"  {persona:10s} F1 = {f1(bin_real[mk], bin_pred[mk]):.3f}  "
                      f"exactitud = {(bin_real[mk] == bin_pred[mk]).mean():.3f}  ({mk.sum()} reps)")
    lineas += [
        "",
        "RESULTADO FINAL (correcto o qué error) - repeticiones del equipo",
        rep_final,
        f"F1 macro final (equipo): {f1(df['etiqueta'].to_numpy()[equipo], finales[equipo]):.3f}",
    ]
    texto = "\n".join(lineas)
    print(texto)

    sufijo = "_por_serie" if por_serie else ""
    config.RUTA_SALIDAS.mkdir(parents=True, exist_ok=True)
    # probabilidades por repetición: permiten estudiar otros umbrales sin reentrenar
    df[["persona", "etiqueta", "video"]].assign(p_correcto=p_correcto, final=finales, error_si_incorrecto=errores).to_csv(
        config.RUTA_SALIDAS / f"predicciones_{ejercicio}{sufijo}.csv", index=False)
    (config.RUTA_SALIDAS / f"reporte_{ejercicio}{sufijo}.txt").write_text(texto, encoding="utf-8")
    guardar_matriz(bin_real, bin_pred, binarias, f"{ejercicio}: correcto vs incorrecto ({modo})",
                   config.RUTA_SALIDAS / f"matriz_binaria_{ejercicio}{sufijo}.png")
    guardar_matriz(df["etiqueta"].to_numpy()[equipo], finales[equipo], etiquetas,
                   f"{ejercicio}: resultado final, equipo ({modo})",
                   config.RUTA_SALIDAS / f"matriz_confusion_{ejercicio}{sufijo}.png")
    print(f"  Reporte y matrices guardados en {config.RUTA_SALIDAS}")


def main():
    parser = argparse.ArgumentParser(description="Métricas con validación cruzada agrupada por persona.")
    parser.add_argument("--ejercicio", choices=config.LISTA_EJERCICIOS, default=None)
    parser.add_argument("--por-serie", action="store_true",
                        help="deja fuera videos en vez de personas (más optimista, solo para comparar)")
    args = parser.parse_args()

    for ejercicio in [args.ejercicio] if args.ejercicio else config.LISTA_EJERCICIOS:
        evaluar_ejercicio(ejercicio, args.por_serie)


if __name__ == "__main__":
    main()
