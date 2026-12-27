"""Prueba el detector del stand fuera de la app (sin Docker ni navegador).

Recorre una carpeta de imágenes con el mismo procesador que usa la app
(``processors/detector_stand.py``), dibuja las cajas en una carpeta de salida y
escribe en la terminal una línea por imagen con las clases detectadas y, al final,
la latencia mediana del modelo. Sirve para aislar el procesador del resto de la app
y para comprobar los casos límite (una imagen negra, un objeto cortado en el borde).

Uso, desde ``app/backend`` con el entorno activado::

    python tools/probar_detector.py assets/stand.onnx ../../datos/prueba/images /tmp/salida_prueba

En Windows, cambia ``/tmp/salida_prueba`` por una carpeta temporal, por ejemplo
``..\\..\\..\\salida_prueba``.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import cv2

# Se importa el fichero del procesador directamente (no el paquete processors/),
# para no cargar mediapipe ni el resto de operaciones de la app.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "processors"))

from detector_stand import DetectorStandProcessor  # noqa: E402

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    """Punto de entrada: lee argumentos, procesa la carpeta y resume el resultado."""
    parser = argparse.ArgumentParser(description="Prueba el detector del stand sobre una carpeta de imágenes.")
    parser.add_argument("modelo", help="ruta del .onnx (por ejemplo assets/stand.onnx)")
    parser.add_argument("carpeta", help="carpeta con las imágenes (por ejemplo ../../datos/prueba/images)")
    parser.add_argument("salida", help="carpeta donde guardar las imágenes con las cajas dibujadas")
    args = parser.parse_args()

    procesador = DetectorStandProcessor(args.modelo)

    carpeta = pathlib.Path(args.carpeta)
    imagenes = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES)
    if not imagenes:
        print(f"No hay imágenes en {carpeta}", file=sys.stderr)
        return 1

    salida = pathlib.Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    procesadas = 0
    for ruta in imagenes:
        frame = cv2.imread(str(ruta))
        if frame is None:
            print(f"{ruta.name}: no se ha podido leer la imagen")
            continue
        detecciones = procesador.detectar(frame)
        cv2.imwrite(str(salida / ruta.name), procesador.dibujar(frame, detecciones))
        clases = [procesador.clases[c] for *_, c, _ in detecciones]
        print(f"{ruta.name}: {len(detecciones)} detecciones · {clases}")
        procesadas += 1

    print(f"{procesadas} imágenes · latencia mediana del modelo {procesador.latencia_ms():.1f} ms")
    print(f"Cajas dibujadas en: {salida.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
