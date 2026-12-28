"""Validate the YOLO dataset layout, labels, duplicates, and project minimums.

Run from any working directory with:
    python datos/herramientas/validar_dataset.py

Add --strict-minimos to return a non-zero exit code when the project dataset
has not yet reached the minimum image and box counts.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_IMAGES = 120
MIN_BOXES_PER_CLASS = 40
MIN_VALIDATION_BOXES_PER_CLASS = 8
MIN_TEST_IMAGES = 30


def class_names_from_config(config: dict) -> list[str]:
    names = config.get("names")
    if isinstance(names, dict):
        try:
            return [str(names[index]) for index in range(len(names))]
        except KeyError as error:
            raise ValueError("'names' debe tener índices consecutivos desde 0") from error
    if isinstance(names, list):
        return [str(name) for name in names]
    raise ValueError("'names' en data.yaml debe ser una lista o un mapa de índices")


def image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_split(
    split_name: str,
    images_dir: Path,
    labels_dir: Path,
    class_names: list[str],
    errors: list[str],
) -> dict:
    images = image_files(images_dir)
    image_by_stem: dict[str, Path] = {}
    for image in images:
        key = image.stem.casefold()
        if key in image_by_stem:
            errors.append(
                f"{split_name}: dos imágenes comparten nombre base: "
                f"{image_by_stem[key].name} y {image.name}"
            )
        image_by_stem[key] = image

    labels = {
        path.stem.casefold(): path
        for path in labels_dir.glob("*.txt")
        if path.is_file()
    } if labels_dir.is_dir() else {}

    for key, image in image_by_stem.items():
        if key not in labels:
            errors.append(f"{split_name}: falta etiqueta para {image.name}")
    for key, label in labels.items():
        if key not in image_by_stem:
            errors.append(f"{split_name}: etiqueta sin imagen: {label.name}")

    boxes = Counter()
    images_with_boxes = 0
    for key, label_path in labels.items():
        if key not in image_by_stem:
            continue
        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as error:
            errors.append(f"{split_name}: no se puede leer {label_path.name}: {error}")
            continue

        image_has_boxes = False
        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            location = f"{label_path.name}:{line_number}"
            if len(parts) != 5:
                errors.append(f"{split_name}: {location}: se esperaban 5 columnas YOLO")
                continue
            try:
                class_id = int(parts[0])
                cx, cy, width, height = map(float, parts[1:])
            except ValueError:
                errors.append(f"{split_name}: {location}: clase o coordenadas no numéricas")
                continue
            if not 0 <= class_id < len(class_names):
                errors.append(
                    f"{split_name}: {location}: clase {class_id} fuera de rango "
                    f"(0–{len(class_names) - 1})"
                )
                continue
            if not all(math.isfinite(value) for value in (cx, cy, width, height)):
                errors.append(f"{split_name}: {location}: coordenada NaN o infinita")
                continue
            if width <= 0 or height <= 0:
                errors.append(f"{split_name}: {location}: ancho y alto deben ser positivos")
                continue
            tolerance = 1e-6
            if not (
                -tolerance <= cx <= 1 + tolerance
                and -tolerance <= cy <= 1 + tolerance
                and cx - width / 2 >= -tolerance
                and cy - height / 2 >= -tolerance
                and cx + width / 2 <= 1 + tolerance
                and cy + height / 2 <= 1 + tolerance
            ):
                errors.append(f"{split_name}: {location}: caja fuera de la imagen")
                continue
            boxes[class_id] += 1
            image_has_boxes = True
        if image_has_boxes:
            images_with_boxes += 1

    return {
        "images": len(images),
        "images_with_boxes": images_with_boxes,
        "boxes": boxes,
        "image_paths": images,
    }


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-minimos",
        action="store_true",
        help="falla si aún no se cumplen los mínimos oficiales del proyecto",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dataset" / "data.yaml",
        help="ruta al data.yaml (por defecto: datos/dataset/data.yaml)",
    )
    args = parser.parse_args()

    data_yaml = args.data_yaml.resolve()
    if not data_yaml.is_file():
        print(f"ERROR: no existe {data_yaml}", file=sys.stderr)
        return 2
    try:
        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        names = class_names_from_config(config)
    except (OSError, yaml.YAMLError, ValueError) as error:
        print(f"ERROR: no se pudo leer la configuración: {error}", file=sys.stderr)
        return 2

    dataset_root = Path(config.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()

    errors: list[str] = []
    splits = {}
    for split_name in ("train", "val"):
        configured_images = config.get(split_name)
        if not configured_images:
            errors.append(f"data.yaml: falta la ruta '{split_name}'")
            continue
        images_dir = Path(configured_images)
        if not images_dir.is_absolute():
            images_dir = dataset_root / images_dir
        labels_dir = images_dir.parent / "labels"
        splits[split_name] = validate_split(
            split_name, images_dir, labels_dir, names, errors
        )

    test_root = data_yaml.parent.parent / "prueba"
    splits["prueba"] = validate_split(
        "prueba", test_root / "images", test_root / "labels", names, errors
    )

    print(f"Dataset: {data_yaml}")
    print("Clases:", ", ".join(f"{i}={name}" for i, name in enumerate(names)))
    print()
    print(f"{'Conjunto':<10} {'Imágenes':>9} {'Con cajas':>10} " + " ".join(f"{name:>9}" for name in names))
    print("-" * (31 + 10 * len(names)))
    for split_name, result in splits.items():
        per_class = " ".join(f"{result['boxes'][i]:>9}" for i in range(len(names)))
        print(
            f"{split_name:<10} {result['images']:>9} "
            f"{result['images_with_boxes']:>10} {per_class}"
        )

    train_val_images = sum(splits.get(part, {}).get("images", 0) for part in ("train", "val"))
    train_val_boxes = Counter()
    for part in ("train", "val"):
        train_val_boxes.update(splits.get(part, {}).get("boxes", {}))
    print(f"{'train+val':<10} {train_val_images:>9} {'':>10} " + " ".join(
        f"{train_val_boxes[i]:>9}" for i in range(len(names))
    ))

    hashes: dict[str, Path] = {}
    for split_name, result in splits.items():
        for image in result["image_paths"]:
            try:
                digest = md5(image)
            except OSError as error:
                errors.append(f"No se pudo calcular MD5 de {image}: {error}")
                continue
            if digest in hashes:
                errors.append(
                    f"Imagen duplicada (MD5 {digest}): {hashes[digest]} y {image}"
                )
            else:
                hashes[digest] = image

    if args.strict_minimos:
        if train_val_images < MIN_IMAGES:
            errors.append(f"Mínimo oficial: {MIN_IMAGES} imágenes en train+val; hay {train_val_images}")
        for class_id, name in enumerate(names):
            if train_val_boxes[class_id] < MIN_BOXES_PER_CLASS:
                errors.append(
                    f"Mínimo oficial: {MIN_BOXES_PER_CLASS} cajas de {name}; "
                    f"hay {train_val_boxes[class_id]}"
                )
        validation_boxes = splits.get("val", {}).get("boxes", Counter())
        for class_id, name in enumerate(names):
            if validation_boxes[class_id] < MIN_VALIDATION_BOXES_PER_CLASS:
                errors.append(
                    f"Objetivo de trabajo: {MIN_VALIDATION_BOXES_PER_CLASS} cajas de "
                    f"{name} en val; hay {validation_boxes[class_id]}"
                )
        test_images = splits["prueba"]["images"]
        if test_images < MIN_TEST_IMAGES:
            errors.append(f"Mínimo oficial: {MIN_TEST_IMAGES} fotos de prueba; hay {test_images}")

    if errors:
        print("\nIncidencias:")
        for error in errors:
            print(f"- {error}")
        print(f"\nResultado: NO VÁLIDO ({len(errors)} incidencia(s))")
        return 1

    print("\nResultado: estructura y etiquetas válidas.")
    if not args.strict_minimos:
        print("Nota: para comprobar los mínimos del proyecto, añade --strict-minimos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
