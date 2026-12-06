"""
Clasificador de una repetición -> clase (correcto / error_X).

Es un ENSAMBLE de dos redes que promedian sus probabilidades:

  1. CNN-1D híbrida: convoluciones 1D sobre la SECUENCIA de cada señal
     (ángulos, inclinación, talón, codo... remuestreadas a
     config.PUNTOS_SECUENCIA puntos) -> captura la FORMA del movimiento
     (p. ej. el torso que se balancea a mitad del curl, el talón que se
     despega solo abajo). Su salida se concatena con las características
     agregadas (min/max/media/rango) antes de la capa final.
  2. MLP sobre las características agregadas -> más estable con pocos datos.

En la comparación con validación cruzada por serie (ver README) el
ensamble fue el más estable en los 3 ejercicios: la CNN gana en
lagartijas/sentadillas, el MLP en curl, y promediar se queda con lo mejor
de ambos.

`ModeloRepeticion` se encarga de todo (normalizar, entrenar, predecir,
guardar/cargar), así entrenar.py, evaluar.py y tiempo_real.py no repiten
esa lógica.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

import caracteristicas
import config


class CNN1DHibrida(nn.Module):
    """
    pooling: "avg" (GlobalAveragePooling: el patrón promedio de la repetición),
    "max" (GlobalMaxPooling: "el patrón apareció en algún momento", útil para
    errores que duran un instante) o "avgmax" (ambos concatenados).
    """

    def __init__(self, canales, n_agregadas, n_clases, pooling="avg"):
        super().__init__()
        self.pooling = pooling
        self.conv = nn.Sequential(
            nn.Conv1d(canales, 16, 5, padding=2), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
        )
        n_conv = 64 if pooling == "avgmax" else 32
        self.cabeza = nn.Sequential(
            nn.Dropout(config.DROPOUT), nn.Linear(n_conv + n_agregadas, 32), nn.ReLU(),
            nn.Dropout(config.DROPOUT), nn.Linear(32, n_clases),
        )

    def forward(self, secuencia, agregadas):
        h = self.conv(secuencia)
        partes = []
        if self.pooling in ("avg", "avgmax"):
            partes.append(h.mean(dim=2))
        if self.pooling in ("max", "avgmax"):
            partes.append(h.amax(dim=2))
        return self.cabeza(torch.cat(partes + [agregadas], dim=1))


class MLPAgregadas(nn.Module):
    def __init__(self, n_agregadas, n_clases):
        super().__init__()
        capas, tam_anterior = [], n_agregadas
        for tam in config.CAPAS_OCULTAS:
            capas += [nn.Linear(tam_anterior, tam), nn.ReLU(), nn.Dropout(config.DROPOUT)]
            tam_anterior = tam
        capas.append(nn.Linear(tam_anterior, n_clases))
        self.red = nn.Sequential(*capas)

    def forward(self, secuencia, agregadas):
        return self.red(agregadas)


class ModeloRepeticion:
    """Ensamble CNN-1D + MLP para un ejercicio."""

    def __init__(self, ejercicio, etiquetas):
        self.ejercicio = ejercicio
        self.etiquetas = list(etiquetas)
        self.col_agg = caracteristicas.columnas_caracteristicas(ejercicio)
        self.col_seq = caracteristicas.columnas_secuencia(ejercicio)
        self.canales = len(caracteristicas.senales_del_ejercicio(ejercicio))
        self.pooling = config.EJERCICIOS[ejercicio].get("pooling", "avg")
        self.semillas = config.EJERCICIOS[ejercicio].get("semillas", config.SEMILLAS_ENSAMBLE)
        self.epocas = config.EJERCICIOS[ejercicio].get("epocas", config.NUM_EPOCAS)
        self.redes = []
        self.epocas_usadas = []

    # ---------- preparación ----------
    def _matrices(self, df):
        agg = df[self.col_agg].to_numpy(dtype="float64")
        seq = df[self.col_seq].to_numpy(dtype="float64").reshape(len(df), self.canales, -1)
        return agg, seq

    def _tensores(self, df):
        agg, seq = self._matrices(df)
        agg = np.nan_to_num((agg - self.mu_agg) / self.sd_agg)
        seq = np.nan_to_num((seq - self.mu_seq) / self.sd_seq)
        return (torch.tensor(seq, dtype=torch.float32, device=config.DISPOSITIVO),
                torch.tensor(agg, dtype=torch.float32, device=config.DISPOSITIVO))

    def _nuevas_redes(self):
        n = len(self.etiquetas)
        return [CNN1DHibrida(self.canales, len(self.col_agg), n, self.pooling).to(config.DISPOSITIVO),
                MLPAgregadas(len(self.col_agg), n).to(config.DISPOSITIVO)]

    # ---------- entrenamiento ----------
    def entrenar(self, df, semilla=config.RANDOM_STATE, df_val=None):
        """
        df_val (opcional): repeticiones de personas que NO están en df. Si se da,
        se hace early stopping: cada red se queda con los pesos de la época con
        mejor F1 macro en df_val (y se detiene si no mejora en
        config.PACIENCIA_EARLY_STOPPING épocas).
        """
        torch.manual_seed(semilla)
        agg, seq = self._matrices(df)
        self.mu_agg, self.sd_agg = agg.mean(0), agg.std(0) + 1e-6
        self.mu_seq = seq.mean((0, 2), keepdims=True)
        self.sd_seq = seq.std((0, 2), keepdims=True) + 1e-6
        x_seq, x_agg = self._tensores(df)
        y = torch.tensor(df["etiqueta"].map(self.etiquetas.index).to_numpy(), device=config.DISPOSITIVO)

        # pesos por clase: si un error tiene menos repeticiones no se ignora
        conteo = np.bincount(y.cpu().numpy(), minlength=len(self.etiquetas)).clip(1)
        pesos = torch.tensor(len(y) / (len(self.etiquetas) * conteo), dtype=torch.float32, device=config.DISPOSITIVO)
        perdida_fn = nn.CrossEntropyLoss(weight=pesos, label_smoothing=config.SUAVIZADO_ETIQUETAS)

        usar_val = df_val is not None and len(df_val) > 0
        if usar_val:
            v_seq, v_agg = self._tensores(df_val)
            y_val = df_val["etiqueta"].map(self.etiquetas.index).to_numpy()

        self.redes = []
        for k in range(self.semillas):  # ensamble: mismas redes, distinta inicialización
            torch.manual_seed(semilla + k)
            self.redes += self._nuevas_redes()
        self.epocas_usadas = []
        for red in self.redes:
            opt = torch.optim.AdamW(red.parameters(), lr=config.TASA_APRENDIZAJE, weight_decay=config.WEIGHT_DECAY)
            mejor_f1, mejor_estado, mejor_epoca, sin_mejora = -1.0, None, self.epocas, 0
            for epoca in range(self.epocas):
                red.train()
                perm = torch.randperm(len(y), device=config.DISPOSITIVO)
                for i in range(0, len(y), config.BATCH_SIZE):
                    lote = perm[i:i + config.BATCH_SIZE]
                    if len(lote) < 2:  # BatchNorm necesita al menos 2 ejemplos
                        continue
                    opt.zero_grad()
                    perdida_fn(red(x_seq[lote], x_agg[lote]), y[lote]).backward()
                    opt.step()
                if usar_val:
                    red.eval()
                    with torch.no_grad():
                        pred = red(v_seq, v_agg).argmax(1).cpu().numpy()
                    f1 = f1_score(y_val, pred, average="macro", zero_division=0)
                    if f1 > mejor_f1:
                        mejor_f1, mejor_epoca, sin_mejora = f1, epoca + 1, 0
                        mejor_estado = {k: v.clone() for k, v in red.state_dict().items()}
                    else:
                        sin_mejora += 1
                        if sin_mejora >= config.PACIENCIA_EARLY_STOPPING:
                            break
            if usar_val and mejor_estado is not None:
                red.load_state_dict(mejor_estado)
            self.epocas_usadas.append(mejor_epoca)
        return self

    # ---------- predicción ----------
    def probabilidades(self, df):
        x_seq, x_agg = self._tensores(df)
        with torch.no_grad():
            probs = [torch.softmax(red.eval()(x_seq, x_agg), dim=1) for red in self.redes]
        return (sum(probs) / len(probs)).cpu().numpy()

    def predecir(self, df):
        """Regresa índices de clase (posición en self.etiquetas)."""
        return self.probabilidades(df).argmax(1)

    # ---------- guardar / cargar ----------
    def guardar(self, ruta, metadatos=None):
        torch.save({
            "ejercicio": self.ejercicio, "etiquetas": self.etiquetas,
            "version_caracteristicas": config.VERSION_CARACTERISTICAS,
            "mu_agg": self.mu_agg, "sd_agg": self.sd_agg, "mu_seq": self.mu_seq, "sd_seq": self.sd_seq,
            "redes": [red.state_dict() for red in self.redes], "pooling": self.pooling, "semillas": self.semillas,
            "metadatos": metadatos or {},
        }, ruta)

    @classmethod
    def cargar(cls, ruta):
        p = torch.load(ruta, map_location=config.DISPOSITIVO, weights_only=False)
        if p.get("version_caracteristicas") != config.VERSION_CARACTERISTICAS:
            raise ValueError(f"{ruta} se entrenó con otra versión de características: vuelve a correr `entrenar`.")
        m = cls(p["ejercicio"], p["etiquetas"])
        m.mu_agg, m.sd_agg, m.mu_seq, m.sd_seq = p["mu_agg"], p["sd_agg"], p["mu_seq"], p["sd_seq"]
        m.pooling = p.get("pooling", "avg")
        m.semillas = p.get("semillas", 1)
        m.redes = [red for _ in range(m.semillas) for red in m._nuevas_redes()]
        for red, estado in zip(m.redes, p["redes"]):
            red.load_state_dict(estado)
            red.eval()
        m.metadatos = p.get("metadatos", {})
        return m


ETIQUETA_CORRECTO = "correcto"
ETIQUETA_INCORRECTO = "incorrecto"
ETIQUETA_GENERICA = "incorrecto_generico"  # "bad" de Mendeley: incorrecto, pero sin decir qué error


class ModeloDosEtapas:
    """
    Etapa 1 (la que se evalúa en la entrega): ¿correcto o incorrecto?
        Se entrena con TODAS las repeticiones: equipo + Mendeley (26 personas
        más), así aprende a generalizar a alguien que nunca vio.
    Etapa 2: si es incorrecto, ¿qué error del póster?
        Se entrena solo con las repeticiones del equipo que tienen un error
        específico (Mendeley no trae ese detalle).
    """

    def __init__(self, ejercicio, etiquetas):
        self.ejercicio = ejercicio
        self.etiquetas = list(etiquetas)  # las del póster: correcto + errores
        self.errores = [e for e in self.etiquetas if e != ETIQUETA_CORRECTO]
        self.binario = ModeloRepeticion(ejercicio, [ETIQUETA_CORRECTO, ETIQUETA_INCORRECTO])
        self.tipo_error = ModeloRepeticion(ejercicio, self.errores)

    @staticmethod
    def a_binario(etiquetas):
        return etiquetas.where(etiquetas == ETIQUETA_CORRECTO, ETIQUETA_INCORRECTO)

    def entrenar(self, df, semilla=config.RANDOM_STATE, df_val=None):
        val_bin = None if df_val is None else df_val.assign(etiqueta=self.a_binario(df_val["etiqueta"]))
        val_err = None if df_val is None else df_val[df_val["etiqueta"].isin(self.errores)]
        self.binario.entrenar(df.assign(etiqueta=self.a_binario(df["etiqueta"])), semilla, val_bin)
        self.tipo_error.entrenar(df[df["etiqueta"].isin(self.errores)], semilla, val_err)
        return self

    def predecir_detalle(self, df):
        """Regresa (prob_correcto, etiqueta_final, prob_del_error) por fila."""
        p_correcto = self.binario.probabilidades(df)[:, 0]
        p_error = self.tipo_error.probabilidades(df)
        idx_error = p_error.argmax(1)
        umbral = config.EJERCICIOS[self.ejercicio]["umbral_correcto"]
        finales = [ETIQUETA_CORRECTO if pc >= umbral else self.errores[i]
                   for pc, i in zip(p_correcto, idx_error)]
        return p_correcto, finales, p_error.max(1)

    def guardar(self, ruta, metadatos=None):
        ruta = Path(ruta)
        self.binario.guardar(ruta.with_name(ruta.stem + "_binario.pt"), metadatos)
        self.tipo_error.guardar(ruta.with_name(ruta.stem + "_error.pt"), metadatos)

    @classmethod
    def cargar(cls, ruta):
        ruta = Path(ruta)
        binario = ModeloRepeticion.cargar(ruta.with_name(ruta.stem + "_binario.pt"))
        tipo_error = ModeloRepeticion.cargar(ruta.with_name(ruta.stem + "_error.pt"))
        m = cls(binario.ejercicio, [ETIQUETA_CORRECTO] + tipo_error.etiquetas)
        m.binario, m.tipo_error = binario, tipo_error
        return m
