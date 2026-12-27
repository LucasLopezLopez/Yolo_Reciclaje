"""Procesador ONNX del stand «Reciclaje» (operación 9 de la app de la feria).

Reconoce cuatro clases de envases (``botella``, ``lata``, ``bolsa`` y ``caja``) con un
modelo YOLO26n exportado a ONNX (opset 17) y devuelve el fotograma con las cajas,
la clase, la puntuación y la latencia de inferencia dibujadas.

El procesador es un adaptador entre la app y el modelo: cumple el contrato de la
operación 9, ``process(frame BGR) -> frame BGR`` del mismo tamaño, y se apoya solo en
``onnxruntime``, NumPy y OpenCV (ni ``ultralytics`` ni ``torch`` en tiempo de ejecución).

Cada fotograma pasa por cuatro etapas, una por método:

1. :meth:`DetectorStandProcessor.preprocesar`: letterbox, BGR a RGB, HWC a NCHW y
   valores de 0 a 1.
2. :meth:`DetectorStandProcessor.inferir`: ejecuta el modelo; la salida tiene la forma
   ``[1, 4 + n_clases, N]`` (por ejemplo ``[1, 8, 8400]`` con cuatro clases).
3. :meth:`DetectorStandProcessor.posprocesar`: filtro de confianza, NMS, deshacer el
   letterbox y recortar las cajas al borde del fotograma.
4. :meth:`DetectorStandProcessor.dibujar`: cajas, nombre de la clase y puntuación, y
   una línea inferior con el número de objetos y la latencia mediana.

Los nombres y el número de clases se leen de los metadatos que ``ultralytics`` escribe
dentro del ONNX al exportar: si el modelo cambia de clases, este fichero no cambia.

Los umbrales se pueden cambiar sin tocar el código con las variables de entorno
``STAND_CONF`` (confianza mínima, 0,40 por defecto) y ``STAND_IOU`` (solape máximo en
el NMS, 0,45 por defecto). La correspondencia entre clase y contenedor de reciclaje
está en :data:`CONTENEDOR_POR_CLASE` y la consulta :func:`contenedor_de`.
"""

from __future__ import annotations

import ast
import os
import time
from collections import deque

import cv2
import numpy as np
import onnxruntime as ort

# --- Parámetros del procesador (ningún número mágico suelto en el código) ---

#: Confianza mínima para quedarse una candidata. Se cambia con ``STAND_CONF``.
CONF = float(os.environ.get("STAND_CONF", "0.40"))

#: Solape máximo (IoU) para que el NMS suprima una caja. Se cambia con ``STAND_IOU``.
IOU = float(os.environ.get("STAND_IOU", "0.45"))

#: Gris con el que YOLO rellena las bandas del letterbox al entrenar.
GRIS_RELLENO = 114

#: Los píxeles llegan de 0 a 255 y el modelo los espera de 0 a 1.
ESCALA_PIXEL = 255.0

#: Las 4 primeras filas de la salida son la caja (cx, cy, ancho, alto); el resto, clases.
N_COORDENADAS = 4

#: Cuántas inferencias entran en la mediana de latencia que se dibuja en el vídeo.
VENTANA_LATENCIA = 30

#: Grosor (px) de las cajas y del texto, y margen (px) para que el texto no se corte.
GROSOR = 2
MARGEN = 12

#: Fuente y tamaño del texto dibujado con OpenCV.
FUENTE = cv2.FONT_HERSHEY_SIMPLEX
TAM_FUENTE = 0.5

#: Color blanco (BGR) para la línea inferior de latencia.
BLANCO = (255, 255, 255)

#: Un color BGR por clase. Si hay más clases que colores, se reutilizan con ``%``.
COLORES = [
    (0, 180, 255),    # 0 botella · naranja
    (255, 160, 0),    # 1 lata    · azul
    (0, 180, 0),      # 2 bolsa   · verde
    (200, 80, 200),   # 3 caja    · malva
    (0, 215, 255),    # 4 (reserva)
    (180, 0, 180),    # 5 (reserva)
]

#: Correspondencia clase -> contenedor que se muestra en el panel del frontend.
#: Es la regla del stand: botella, lata y bolsa van al amarillo (plástico y metal);
#: la caja de cartón va al azul (papel y cartón).
CONTENEDOR_POR_CLASE = {
    "botella": "amarillo",
    "lata": "amarillo",
    "bolsa": "amarillo",
    "caja": "azul",
}

#: Texto para una clase que no esté en el diccionario anterior.
CONTENEDOR_DESCONOCIDO = "desconocido"

#: Ruta por defecto del modelo: ``app/backend/assets/stand.onnx``, calculada desde
#: este fichero para que funcione se llame desde donde se llame.
RUTA_MODELO_POR_DEFECTO = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "stand.onnx"
)


def contenedor_de(clase: str) -> str:
    """Devuelve el contenedor de reciclaje que corresponde a una clase.

    Args:
        clase: Nombre de la clase tal como lo guarda el modelo (``botella``, ``lata``,
            ``bolsa`` o ``caja``).

    Returns:
        ``"amarillo"`` para botella, lata y bolsa; ``"azul"`` para caja; y
        ``"desconocido"`` para cualquier otro nombre.
    """
    return CONTENEDOR_POR_CLASE.get(clase, CONTENEDOR_DESCONOCIDO)


class DetectorStandProcessor:
    """Detector de envases del stand «Reciclaje» sobre un modelo ONNX.

    Se construye una sola vez (al arrancar la app) y se reutiliza en cada fotograma:
    el constructor abre la sesión de ``onnxruntime`` en CPU y lee del modelo el tamaño
    de entrada y los nombres de las clases.

    Attributes:
        sesion: Sesión de ``onnxruntime`` que ejecuta el grafo en CPU.
        nombre_entrada: Nombre del tensor de entrada que espera el modelo.
        size: Tamaño de la entrada (el ``imgsz`` de la exportación, grabado en el modelo).
        clases: Diccionario ``{índice: nombre}`` leído de los metadatos del ONNX.
        tiempos: Latencia en milisegundos de las últimas :data:`VENTANA_LATENCIA`
            inferencias, para calcular la mediana que se dibuja.
    """

    def __init__(self, ruta_modelo: str | None = None) -> None:
        """Abre el modelo ONNX y comprueba que es coherente con sus metadatos.

        Args:
            ruta_modelo: Ruta del ``.onnx``. Si es ``None`` se usa
                :data:`RUTA_MODELO_POR_DEFECTO` (``app/backend/assets/stand.onnx``).

        Raises:
            FileNotFoundError: Si el fichero del modelo no existe.
            ValueError: Si el número de clases de la salida no coincide con los nombres
                guardados en los metadatos.
            onnxruntime.capi.onnxruntime_pybind11_state.Fail: Si el modelo no se puede
                abrir (por ejemplo, un IR mayor que el que admite ``onnxruntime 1.17.0``).
        """
        ruta_modelo = ruta_modelo or RUTA_MODELO_POR_DEFECTO
        if not os.path.exists(ruta_modelo):
            raise FileNotFoundError(
                f"No existe el modelo {ruta_modelo}: cópialo a backend/assets/"
            )
        self.sesion = ort.InferenceSession(ruta_modelo, providers=["CPUExecutionProvider"])
        entrada = self.sesion.get_inputs()[0]
        self.nombre_entrada = entrada.name
        self.size = int(entrada.shape[2])  # imgsz de la exportación, grabado en el modelo
        # ultralytics guarda {0: 'clase', ...} en los metadatos del ONNX
        meta = self.sesion.get_modelmeta().custom_metadata_map
        self.clases = ast.literal_eval(meta["names"]) if "names" in meta else {}
        n_salida = self.sesion.get_outputs()[0].shape[1] - N_COORDENADAS
        if len(self.clases) != n_salida:
            raise ValueError(
                f"El modelo tiene {n_salida} clases y los metadatos {len(self.clases)}"
            )
        self.tiempos: deque[float] = deque(maxlen=VENTANA_LATENCIA)

    # --- Etapa 1: preprocesar -------------------------------------------------

    def letterbox(self, img: np.ndarray):
        """Escala la imagen sin deformarla y la centra en un lienzo cuadrado gris.

        Args:
            img: Imagen BGR de entrada, de cualquier tamaño (``alto x ancho x 3``).

        Returns:
            Una tupla ``(lienzo, r, left, top)``: el lienzo cuadrado de
            ``self.size x self.size`` con la imagen escalada y centrada, la escala
            ``r`` aplicada, y los píxeles de relleno a la izquierda y arriba.
        """
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)            # escala que cabe en los dos ejes
        nh, nw = round(h * r), round(w * r)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2  # relleno centrado
        lienzo = np.full((self.size, self.size, 3), GRIS_RELLENO, np.uint8)
        lienzo[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
        return lienzo, r, left, top

    def preprocesar(self, frame: np.ndarray):
        """Convierte un fotograma BGR en el tensor ``[1, 3, size, size]`` del modelo.

        Args:
            frame: Fotograma BGR del mismo tipo que llega a ``process``.

        Returns:
            Una tupla ``(x, r, left, top)``: el tensor ``float32`` en formato NCHW con
            valores de 0 a 1, y los datos del letterbox para deshacerlo después.
        """
        x, r, left, top = self.letterbox(frame)
        x = x[:, :, ::-1].transpose(2, 0, 1)[None]        # BGR -> RGB, HWC -> NCHW
        x = np.ascontiguousarray(x, dtype=np.float32) / ESCALA_PIXEL
        return x, r, left, top

    # --- Etapa 2: inferir -----------------------------------------------------

    def inferir(self, x: np.ndarray) -> np.ndarray:
        """Ejecuta el modelo y devuelve su salida bruta.

        Args:
            x: Tensor de entrada preparado por :meth:`preprocesar`.

        Returns:
            La salida del modelo, con forma ``[1, 4 + n_clases, N]``.
        """
        t = time.perf_counter()
        y = self.sesion.run(None, {self.nombre_entrada: x})[0]
        self.tiempos.append((time.perf_counter() - t) * 1000)
        return y

    # --- Etapa 3: posprocesar -------------------------------------------------

    def posprocesar(self, y: np.ndarray, r: float, left: int, top: int,
                    ancho: int, alto: int) -> list[tuple[int, int, int, int, int, float]]:
        """Filtra candidatas con CONF, aplica el NMS y devuelve las cajas en el fotograma.

        Args:
            y: Salida bruta del modelo ``[1, 4 + n_clases, N]``.
            r: Escala que aplicó el letterbox.
            left: Relleno a la izquierda del letterbox.
            top: Relleno arriba del letterbox.
            ancho: Ancho del fotograma original en píxeles.
            alto: Alto del fotograma original en píxeles.

        Returns:
            Lista de tuplas ``(x0, y0, x1, y1, clase, puntuacion)`` en píxeles del
            fotograma, con las cajas ya recortadas al borde. Lista vacía si ninguna
            candidata supera :data:`CONF`.
        """
        pred = y[0].T                                       # (N, 4 + n): una fila por candidata
        puntuaciones = pred[:, N_COORDENADAS:].max(axis=1)  # la mejor clase de cada candidata
        clases = pred[:, N_COORDENADAS:].argmax(axis=1)
        ok = puntuaciones > CONF
        if not ok.any():                                    # caso límite: nada por encima del umbral
            return []
        cajas, puntuaciones, clases = pred[ok, :N_COORDENADAS].copy(), puntuaciones[ok], clases[ok]
        cajas[:, 0] -= cajas[:, 2] / 2                       # centro -> esquina superior izquierda
        cajas[:, 1] -= cajas[:, 3] / 2
        # NMS: de varias cajas que solapan sobre el mismo objeto, se queda la de más puntuación
        indices = cv2.dnn.NMSBoxes(cajas.tolist(), puntuaciones.tolist(), CONF, IOU)
        resultado: list[tuple[int, int, int, int, int, float]] = []
        for i in np.array(indices).flatten():
            cx0, cy0, w, h = cajas[i]
            x0, y0 = (cx0 - left) / r, (cy0 - top) / r       # deshacer el letterbox
            x1, y1 = x0 + w / r, y0 + h / r
            # caso límite: una caja que se sale del fotograma (objeto cortado en el borde) se recorta
            x0, x1 = np.clip([x0, x1], 0, ancho - 1)
            y0, y1 = np.clip([y0, y1], 0, alto - 1)
            resultado.append((int(x0), int(y0), int(x1), int(y1), int(clases[i]), float(puntuaciones[i])))
        return resultado

    def detectar(self, frame: np.ndarray) -> list[tuple[int, int, int, int, int, float]]:
        """Encadena preprocesar, inferir y posprocesar sobre un fotograma.

        Args:
            frame: Fotograma BGR de cualquier tamaño.

        Returns:
            Lista de detecciones ``(x0, y0, x1, y1, clase, puntuacion)`` en píxeles
            del fotograma. Lista vacía si no hay nada que supere :data:`CONF`.
        """
        x, r, left, top = self.preprocesar(frame)
        y = self.inferir(x)
        alto, ancho = frame.shape[:2]
        return self.posprocesar(y, r, left, top, ancho, alto)

    # --- Etapa 4: dibujar -----------------------------------------------------

    def latencia_ms(self) -> float:
        """Devuelve la mediana (ms) de las últimas :data:`VENTANA_LATENCIA` inferencias.

        Returns:
            La mediana en milisegundos, o ``0.0`` si todavía no se ha inferido nada.
        """
        if not self.tiempos:
            return 0.0
        return float(np.median(self.tiempos))

    def dibujar(self, frame: np.ndarray,
                detecciones: list[tuple[int, int, int, int, int, float]]) -> np.ndarray:
        """Devuelve una copia del fotograma con las detecciones y la latencia dibujadas.

        Cada caja se pinta con el color de su clase y la etiqueta ``clase puntuacion``
        (por ejemplo ``botella 0.86``). Abajo del todo se escribe el número de objetos
        y la latencia mediana. El texto es solo ASCII: ``cv2.putText`` no dibuja tildes.

        Args:
            frame: Fotograma BGR original; no se modifica.
            detecciones: Lista devuelta por :meth:`detectar`.

        Returns:
            Copia del fotograma con las cajas y los textos.
        """
        salida = frame.copy()
        for x0, y0, x1, y1, c, p in detecciones:
            color = COLORES[c % len(COLORES)]
            cv2.rectangle(salida, (x0, y0), (x1, y1), color, GROSOR)
            cv2.putText(salida, f"{self.clases[c]} {p:.2f}", (x0, max(y0 - MARGEN // 2, MARGEN + 2)),
                        FUENTE, TAM_FUENTE, color, GROSOR, cv2.LINE_AA)
        # Abajo, para no tapar etiquetas. Solo ASCII: cv2.putText no dibuja tildes ni «·» (saldrían «??»)
        cv2.putText(salida, f"{len(detecciones)} obj | inferencia {self.latencia_ms():.0f} ms "
                            f"(mediana {VENTANA_LATENCIA})",
                    (10, salida.shape[0] - MARGEN), FUENTE, TAM_FUENTE, BLANCO, GROSOR, cv2.LINE_AA)
        return salida

    # --- Contrato de la app ----------------------------------------------------

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Procesa un fotograma: detecta envases y los devuelve dibujados.

        Es el único método que llama la app (operación 9). Cumple el contrato
        ``frame BGR -> frame BGR`` del mismo tamaño.

        Args:
            frame: Fotograma BGR recibido de la cámara o del vídeo.

        Returns:
            Copia del fotograma con las cajas, sus etiquetas y la línea de latencia.
        """
        return self.dibujar(frame, self.detectar(frame))

    def contenedores(self, detecciones: list[tuple[int, int, int, int, int, float]]) -> list[str]:
        """Traduce detecciones a contenedores de reciclaje, sin repetir y en orden.

        Es la regla que usa el panel del frontend de la operación 9: cada clase se
        convierte con :func:`contenedor_de` y se quitan los contenedores repetidos.

        Args:
            detecciones: Lista devuelta por :meth:`detectar`.

        Returns:
            Lista de contenedores, por ejemplo ``["azul", "amarillo"]``.
        """
        vistos: list[str] = []
        for *_, c, _p in detecciones:
            contenedor = contenedor_de(self.clases.get(c, ""))
            if contenedor not in vistos:
                vistos.append(contenedor)
        return vistos
