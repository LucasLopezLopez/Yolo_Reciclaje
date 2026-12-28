"""Descarga las imágenes seleccionadas de Open Images y genera el dataset YOLO.

La selección final (ids, reparto train/val, cajas revisadas y metadatos de
autoría) vive en ``seleccion_openimages.json``, junto a este script. Así el
dataset se puede reconstruir sin volver a descargar los CSV completos de Open
Images ni rehacer la revisión manual.

Uso desde cualquier carpeta:
    python datos/herramientas/construir_dataset.py

Las imágenes se descargan del bucket público de CVDF usado por Open Images
(``open-images-dataset.s3.amazonaws.com``). Las cajas se convierten de
coordenadas normalizadas [xmin, xmax, ymin, ymax] a formato YOLO
``<clase> <cx> <cy> <ancho> <alto>`` y se escriben en ``datos/CREDITOS.csv``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

import requests
from PIL import Image
import yaml

BUCKET_BASE = "https://open-images-dataset.s3.amazonaws.com"
CREDITOS_HEADER = [
    "id_open_images",
    "archivo",
    "clase",
    "split",
    "url_original",
    "autor",
    "licencia",
    "url_licencia",
    "fecha_descarga",
]
EXTENSIONES_VALIDAS = {"JPEG", "PNG", "WEBP"}


def cargar_clases(data_yaml: Path) -> list[str]:
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = config["names"]
    if isinstance(names, dict):
        return [names[i] for i in range(len(names))]
    return list(names)


def descargar_imagen(image_id: str, oi_split: str, destino: Path, sesion: requests.Session) -> bytes:
    """Descarga una imagen de CVDF y comprueba que es una imagen legible."""
    url = f"{BUCKET_BASE}/{oi_split}/{image_id}.jpg"
    respuesta = sesion.get(url, timeout=60)
    respuesta.raise_for_status()
    try:
        with Image.open(io.BytesIO(respuesta.content)) as imagen:
            formato = imagen.format
            imagen.verify()
    except Exception as error:  # noqa: BLE001 - se informa del fichero concreto
        raise RuntimeError(f"{image_id}: la descarga no es una imagen válida: {error}") from error
    if formato not in EXTENSIONES_VALIDAS:
        raise RuntimeError(f"{image_id}: formato inesperado {formato}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(respuesta.content)
    return respuesta.content


def linea_yolo(box: dict, clases: list[str]) -> str:
    nombre = box["clase"]
    if nombre not in clases:
        raise ValueError(f"Clase desconocida: {nombre}")
    xmin = max(0.0, min(1.0, float(box["xmin"])))
    xmax = max(0.0, min(1.0, float(box["xmax"])))
    ymin = max(0.0, min(1.0, float(box["ymin"])))
    ymax = max(0.0, min(1.0, float(box["ymax"])))
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Caja degenerada: {box}")
    ancho = xmax - xmin
    alto = ymax - ymin
    cx = xmin + ancho / 2
    cy = ymin + alto / 2
    return f"{clases.index(nombre)} {cx:.6f} {cy:.6f} {ancho:.6f} {alto:.6f}"


def main() -> int:
    raiz_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seleccion",
        type=Path,
        default=Path(__file__).with_name("seleccion_openimages.json"),
        help="JSON con la selección revisada",
    )
    parser.add_argument(
        "--datos",
        type=Path,
        default=raiz_repo / "datos",
        help="carpeta datos/ del repositorio",
    )
    parser.add_argument(
        "--fecha",
        default=time.strftime("%Y-%m-%d"),
        help="fecha de descarga que se apunta en CREDITOS.csv (AAAA-MM-DD)",
    )
    args = parser.parse_args()

    datos = args.datos.resolve()
    data_yaml = datos / "dataset" / "data.yaml"
    clases = cargar_clases(data_yaml)
    seleccion = json.loads(args.seleccion.read_text(encoding="utf-8"))
    registros = seleccion["imagenes"] if isinstance(seleccion, dict) else seleccion

    vistos: set[str] = set()
    creditos: list[list[str]] = []
    sesion = requests.Session()
    sesion.headers["User-Agent"] = "Mozilla/5.0 (Reciclaje dataset builder)"
    descargadas = 0
    for indice, registro in enumerate(registros, start=1):
        image_id = registro["id"]
        oi_split = registro["oi_split"]
        split = registro["split"]
        if image_id in vistos:
            raise ValueError(f"Id repetido en la selección: {image_id}")
        vistos.add(image_id)
        if split not in {"train", "val"}:
            raise ValueError(f"Split inválido para {image_id}: {split}")
        if oi_split not in {"train", "validation", "test"}:
            raise ValueError(f"Split de Open Images inválido para {image_id}: {oi_split}")
        cajas = registro["boxes"]
        if not cajas:
            raise ValueError(f"{image_id}: no tiene cajas")

        imagen_destino = datos / "dataset" / split / "images" / f"{image_id}.jpg"
        etiqueta_destino = datos / "dataset" / split / "labels" / f"{image_id}.txt"

        if not imagen_destino.exists():
            contenido = descargar_imagen(image_id, oi_split, imagen_destino, sesion)
            descargadas += 1
            print(f"[{indice:>3}/{len(registros)}] descargada {image_id} ({len(contenido) / 1024:.0f} KB)")
        else:
            with Image.open(imagen_destino) as imagen:
                imagen.verify()

        # Comprobar que el fichero descargado se abre como imagen; se usa
        # ImageOps.exif_transpose para detectar si hay orientación EXIF, pero
        # las cajas de Open Images corresponden al píxel tal como se guarda.
        with Image.open(imagen_destino) as imagen:
            ancho_px, alto_px = imagen.size
            exif_orientacion = imagen.getexif().get(274, 1)
        if exif_orientacion != 1:
            print(f"  AVISO {image_id}: orientación EXIF {exif_orientacion}; revisar cajas al pintar")

        etiqueta_destino.parent.mkdir(parents=True, exist_ok=True)
        lineas = [linea_yolo(caja, clases) for caja in cajas]
        etiqueta_destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")

        clases_imagen = list(dict.fromkeys(caja["clase"] for caja in cajas))
        creditos.append([
            image_id,
            f"datos/dataset/{split}/images/{image_id}.jpg",
            ";".join(clases_imagen),
            split,
            registro.get("url_original") or f"{BUCKET_BASE}/{oi_split}/{image_id}.jpg",
            registro.get("autor", "").strip(),
            registro.get("licencia", "").strip(),
            registro.get("url_licencia", "").strip(),
            args.fecha,
        ])

    creditos_path = datos / "CREDITOS.csv"
    with creditos_path.open("w", encoding="utf-8", newline="") as stream:
        escritor = csv.writer(stream)
        escritor.writerow(CREDITOS_HEADER)
        escritor.writerows(creditos)

    print(f"\nSelección: {len(registros)} imágenes ({descargadas} descargadas ahora)")
    print(f"Créditos: {creditos_path} ({len(creditos)} filas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
