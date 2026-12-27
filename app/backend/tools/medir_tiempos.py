"""Mide la latencia del modelo ONNX en la app y, si se le da, la del ``.pt``.

Sirve para el ejemplo 3 de la parte B («¿.pt o .onnx, con tu modelo?») y para el
registro 1 de ``docs/decisiones.md``. Mide tres cosas comparables:

* tiempo de importación de las librerías (en un proceso nuevo, para que sea real);
* tiempo por imagen (mediana), con el mismo tamaño de entrada 640;
* tamaño en disco del paquete principal (``onnxruntime`` u ``ultralytics``/``torch``).

Uso, desde ``app/backend`` con el entorno activado::

    python tools/medir_tiempos.py assets/stand.onnx ../../datos/prueba/images
    python tools/medir_tiempos.py assets/stand.onnx ../../datos/prueba/images ruta/a/best.pt
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import subprocess
import sys
import time

# Se importa el fichero del procesador directamente, como en probar_detector.py.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "processors"))

from detector_stand import DetectorStandProcessor  # noqa: E402

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMGSZ = 640


def _tiempo_importacion(codigo: str) -> float:
    """Mide en milisegundos cuánto tarda un ``import`` en un proceso Python nuevo."""
    plantilla = "import time; t = time.perf_counter(); {codigo}; print((time.perf_counter() - t) * 1000)"
    salida = subprocess.check_output([sys.executable, "-c", plantilla.format(codigo=codigo)], text=True)
    return float(salida.strip().splitlines()[-1])


def _tamano_paquete(modulo: str) -> str:
    """Devuelve el tamaño en disco (MB) del paquete de un módulo, o ``n/d`` si falla."""
    codigo = (
        "import importlib.util, os; "
        f"s = importlib.util.find_spec({modulo!r}); "
        "p = os.path.dirname(s.origin) if s and s.origin else None; "
        "total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) if p else 0; "
        "print(round(total / 1e6, 1))"
    )
    try:
        salida = subprocess.check_output([sys.executable, "-c", codigo], text=True)
        return f"{float(salida.strip().splitlines()[-1]):.1f} MB"
    except Exception:  # noqa: BLE001 - solo es informativo
        return "n/d"


def main() -> int:
    """Punto de entrada: mide ONNX (siempre) y ``.pt`` (si se pasa) y saca la tabla."""
    parser = argparse.ArgumentParser(description="Mide latencia e importación del modelo ONNX y del .pt.")
    parser.add_argument("modelo_onnx", help="ruta del .onnx (por ejemplo assets/stand.onnx)")
    parser.add_argument("carpeta", help="carpeta con las imágenes de prueba (por ejemplo ../../datos/prueba/images)")
    parser.add_argument("modelo_pt", nargs="?", default=None, help="ruta opcional de best.pt para comparar")
    args = parser.parse_args()

    import cv2

    imagenes = sorted(p for p in pathlib.Path(args.carpeta).iterdir() if p.suffix.lower() in EXTENSIONES)
    if not imagenes:
        print(f"No hay imágenes en {args.carpeta}", file=sys.stderr)
        return 1
    frames = [(p, cv2.imread(str(p))) for p in imagenes]
    frames = [(p, f) for p, f in frames if f is not None]

    print(f"Imágenes: {len(frames)} · tamaño de entrada: {IMGSZ} px · CPU")
    print()
    print(f"{'':<28}{'ONNX (onnxruntime)':>22}")
    print("-" * 50)
    t_import_onnx = _tiempo_importacion("import onnxruntime, numpy, cv2")
    print(f"{'Tiempo de import (ms)':<28}{t_import_onnx:>22.0f}")

    procesador = DetectorStandProcessor(args.modelo_onnx)
    tiempos_onnx = []
    for _p, frame in frames:
        t = time.perf_counter()
        procesador.detectar(frame)
        tiempos_onnx.append((time.perf_counter() - t) * 1000)
    med_onnx = statistics.median(tiempos_onnx)
    print(f"{'Tiempo por imagen, mediana (ms)':<28}{med_onnx:>22.1f}")
    print(f"{'Paquete onnxruntime (disco)':<28}{_tamano_paquete('onnxruntime'):>22}")

    if args.modelo_pt:
        from ultralytics import YOLO  # importación perezosa: solo si se pide comparar

        t_import_pt = _tiempo_importacion("from ultralytics import YOLO")
        modelo = YOLO(args.modelo_pt)
        tiempos_pt = []
        for _p, frame in frames:
            t = time.perf_counter()
            modelo.predict(frame, imgsz=IMGSZ, conf=procesador_conf(), iou=procesador_iou(), verbose=False)
            tiempos_pt.append((time.perf_counter() - t) * 1000)
        med_pt = statistics.median(tiempos_pt)
        print()
        print(f"{'':<28}{'ONNX (onnxruntime)':>22}{'.pt (ultralytics)':>22}")
        print("-" * 72)
        print(f"{'Tiempo de import (ms)':<28}{t_import_onnx:>22.0f}{t_import_pt:>22.0f}")
        print(f"{'Tiempo por imagen, mediana (ms)':<28}{med_onnx:>22.1f}{med_pt:>22.1f}")
        print(f"{'Paquete principal (disco)':<28}{_tamano_paquete('onnxruntime'):>22}{_tamano_paquete('torch'):>22}")
        print()
        print("Nota: torch incluye sus propias dependencias; ultralytics añade además su paquete.")
    return 0


def procesador_conf() -> float:
    """Umbral de confianza con el que se compara el ``.pt`` (el mismo de ``detector_stand``)."""
    import detector_stand

    return detector_stand.CONF


def procesador_iou() -> float:
    """Umbral de IoU del NMS con el que se compara el ``.pt`` (el mismo de ``detector_stand``)."""
    import detector_stand

    return detector_stand.IOU


if __name__ == "__main__":
    raise SystemExit(main())
