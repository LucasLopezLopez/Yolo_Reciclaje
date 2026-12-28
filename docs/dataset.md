# Dataset y prueba aparte · stand «Reciclaje»

> **Estado a 28/12/2026: pasos 3 y 4 terminados.** Los apartados 1 a 5 son la estructura fija de la ficha. El dataset de `train` y `val` está descargado, revisado y convertido a YOLO, y la prueba aparte tiene sus 30 fotos propias anotadas. Las definiciones de clase y los criterios ya están cerrados y no se cambian.

## 1. Fuente

- **Dataset de entrenamiento y validación (paso 3):** solo imágenes de **Open Images V7** (https://storage.googleapis.com/openimages/web/index.html), buscadas por las clases de origen `Bottle`, `Tin can`, `Plastic bag` y `Box`, del split `train`.
  - Fecha de descarga: **28/12/2026** (apuntada en las 160 filas de `datos/CREDITOS.csv`).
  - Script de descarga y conversión a YOLO: **`datos/herramientas/construir_dataset.py`**, que lee la selección revisada de **`datos/herramientas/seleccion_openimages.json`**, descarga del bucket público CVDF (`https://open-images-dataset.s3.amazonaws.com/train/{id}.jpg`) y convierte las cajas de Open Images a formato YOLO. El validador es **`datos/herramientas/validar_dataset.py`**.
  - Revisión y corrección manual de las cajas: **revisión visual propia con hojas de contacto**, no con CVAT. No había CVAT instalado ni disponible en el entorno, así que se generaron hojas de contacto con las imágenes candidatas y sus cajas de Open Images dibujadas y etiquetadas (clase y área), y se aceptaron o rechazaron a ojo una a una. Las cajas **no se redibujaron**: son las anotaciones originales de Open Images y solo se comprobó visualmente que estuvieran bien colocadas; se descartaron las imágenes con cajas desplazadas, objetos recortados o piezas visibles sin anotar. Cada imagen de `seleccion_openimages.json` conserva su código de revisión (`B/BD/L/S/SE/C/CE`), y las tandas extra (`BD`, `SE`, `CE`) se usaron para completar `botella`, `bolsa` y `caja` cuando las primeras hojas no daban suficientes imágenes limpias. Esta sustitución de CVAT por hojas de contacto se anota como limitación en el apartado 5.
  - **Reparto:** 40 imágenes por clase (36 con una pieza y 4 con dos piezas), 160 imágenes en total; asignación aleatoria con semilla fija 0: por clase, 32 imágenes a `train` (29 simples + 3 parejas = 35 cajas) y 8 a `val` (7 simples + 1 pareja = 9 cajas). En total: 128 train / 32 val, 176 cajas (140 train / 36 val), 44 cajas por clase. En la comprobación final de `val` se cambió `BD-S62` (botella cortada por el borde superior, sin tapón visible) por `BD-S61`, aprobada en la misma revisión.
- **Prueba aparte (paso 4):** **30 fotos propias** hechas con el móvil el **28/12/2026** por el alumno y entregadas en la carpeta `Fotos yo`; se copiaron sin recomprimir ni recortar a `datos/prueba/images/` como `foto_01.jpg` … `foto_30.jpg` (nombres originales de cámara/WhatsApp normalizados). Son 30 JPEG únicos: 26 de 1536×2048, 3 de 2048×1536 y 1 de 1152×2048. Los objetos son reales y no proceden de Open Images: botellas de agua de plástico, latas de refresco, bolsas de film/polybag y cajas de cartón. Se fotografiaron en interiores domésticos y una tienda, sobre cama, suelo, mesa, silla o estantería; no es un stand real, y esa es la limitación principal de esta prueba (apartado 5). No se usaron fotos descargadas de internet ni duplicados.
  - **Anotación:** a mano, con rejilla de coordenadas al 10 % sobre cada foto y hojas de contacto propias con las cajas dibujadas para comprobarlas; no con CVAT (no estaba instalado). Se anotaron **43 cajas** en total: **11 `botella`, 10 `lata`, 10 `bolsa` y 12 `caja`**; 13 fotos tienen un solo objeto y 17 tienen dos o más (la foto 02 tiene las cuatro clases). Se etiquetaron los objetos protagonistas claramente visibles de las cuatro clases, aunque estuvieran parcialmente cortados por el encuadre o tapados por una mano. No se anotaron los objetos de fondo de estantería/tienda (packs de botellas de agua, cajas de zapatos o de sidra, objetos borrosos o tapados) ni un objeto rojo/blanco ambiguo que sale junto a la botella en la foto 10; varias fotos incluyen manos, brazos, piernas o zapatos del alumno, pero ninguna cara.
  - **Uso:** estas 30 fotos no se han usado para entrenar, validar ni ajustar nada; solo se usarán en la evaluación del paso 7.
- **Recuentos oficiales al cerrar el paso 4** (`python datos/herramientas/validar_dataset.py`, salida real):

```text
Dataset: C:\Users\lulol\OneDrive\Documentos\Joserra\Projecte Reciclatge\mi-stand\datos\dataset\data.yaml
Clases: 0=botella, 1=lata, 2=bolsa, 3=caja

Conjunto    Imágenes  Con cajas   botella      lata     bolsa      caja
-----------------------------------------------------------------------
train            128        128        35        35        35        35
val               32         32         9         9         9         9
prueba            30         30        11        10        10        12
train+val        160                   44        44        44        44

Resultado: estructura y etiquetas válidas.
```

Con `--strict-minimos` el validador termina con código 0 y el mismo resultado: se cumplen los mínimos oficiales (160 imágenes en `train+val`, 44 cajas por clase, 30 fotos de prueba) y los objetivos de trabajo (9 cajas por clase en `val`).

## 2. Licencia

- **Imágenes de Open Images:** se revisa la licencia de **cada imagen** antes de usarla. Solo entran las que permiten reutilización citando autor, fuente y licencia. Las **160 imágenes** del dataset son **CC BY 2.0** (`https://creativecommons.org/licenses/by/2.0/`), según el campo `License` de los metadatos oficiales de Open Images; las anotaciones de Open Images son CC BY 4.0. Ninguna candidata válida se descartó por licencia porque el conjunto de candidatos ya se filtró por `License == CC BY 2.0` antes de descargar; el detalle de descartes por otros motivos está en el apartado 4.
- **Autoría y licencia de cada imagen usada:** una fila por imagen en **`datos/CREDITOS.csv`** (160 filas, cabecera `id_open_images,archivo,clase,split,url_original,autor,licencia,url_licencia,fecha_descarga`). Resumen: **160/160 CC BY 2.0**, **143 autores distintos**, 132 de ellos con una sola imagen; los más repetidos son Nacho (6 imágenes), David Pursehouse (4) y 9 autores con 2 imágenes cada uno. No hay autores ni URLs originales vacías.
- **Fotos propias de la prueba aparte:** **30 fotos propias** hechas por el alumno el 28/12/2026; la autoría es mía y se usan solo dentro de este proyecto académico. No llevan fila en `datos/CREDITOS.csv` porque no son de terceros.
- **Obligaciones:** en CC BY hay que citar autor, fuente y licencia. Los créditos de las imágenes que aparecen en la captura de la app o en el vídeo también van en `datos/CREDITOS.csv`.

## 3. Contenido

### Clases y definición (cerrada el 27/12/2026, no se cambia)

Los nombres van en minúsculas, sin tildes y sin espacios porque son los que dibuja la app con `cv2.putText` y los que lee el modelo de los metadatos del ONNX.

| N.º | Clase | Qué cuenta (se anota) | Qué NO cuenta |
|---|---|---|---|
| 0 | `botella` | Botella de plástico para bebidas (agua, refresco, zumo), con cuello y tapón; transparente o coloreada | Botellas de vidrio, tarros, garrafas de más de 5 L, botes de limpieza, biberones |
| 1 | `lata` | Lata metálica de bebida (aluminio u hojalata), cilíndrica, con anilla o tapa | Latas de conservas, botes de pintura, aerosoles, latas muy abolladas que no se reconocen |
| 2 | `bolsa` | Bolsa de plástico o film flexible con asas o sin asas (supermercado, basura, un solo uso) | Bolsas de tela, de papel, mochilas, envoltorios pequeños, globos |
| 3 | `caja` | Caja de cartón o cartulina rígida (embalaje, zapatos, cereales, etc.) | Cajas de plástico, madera o metal; tetrabriks; cajas muy rotas o deshechas |

En cada imagen se anotan **todas** las piezas visibles de las cuatro clases: una pieza sin caja enseña al modelo que eso no es un objeto. En `seleccion_openimages.json` cada imagen lleva sus cajas revisadas (`clase`, `xmin`, `xmax`, `ymin`, `ymax`); las 36 imágenes simples de cada clase tienen 1 caja y las 4 de pareja tienen 2 cajas de la misma clase.

### Recuentos

| Conjunto | Imágenes | Cajas `botella` | Cajas `lata` | Cajas `bolsa` | Cajas `caja` | Total cajas |
|---|---|---|---|---|---|---|
| `datos/dataset/train` | 128 | 35 | 35 | 35 | 35 | 140 |
| `datos/dataset/val` | 32 | 9 | 9 | 9 | 9 | 36 |
| `datos/prueba` | 30 | 11 | 10 | 10 | 12 | 43 |
| **Total `train+val`** | **160** | **44** | **44** | **44** | **44** | **176** |

- **Mínimos oficiales:** al menos 120 imágenes en `datos/dataset/` (sin contar la prueba) y al menos 40 cajas de cada clase entre train y val, más 30 fotos en `datos/prueba/`. El dataset cumple (160 imágenes, 44 cajas por clase y 9 en `val` por clase) y la prueba aparte también (30 fotos con 10–12 cajas por clase).
- **Objetivo de trabajo:** unas 160 imágenes en el dataset, unos 45 envases por clase (nunca menos de 40) y reparto 80/20 (128 train / 32 val), estratificado por clase, con semilla fija 0 y al menos 8–10 cajas de cada clase en `val`. Se cumple: 160 imágenes, 44 cajas por clase (176 en total), 128/32, semilla 0 y 9 cajas por clase en `val`. Algunas fotos llevan 2 envases juntos: 4 parejas por clase (1 en `val` y 3 en `train`). Tras la comprobación final de `val` quedaron 31 imágenes aprobadas sin usar (2 simples y 2 parejas de botella; 6 y 4 de lata; 4 y 3 de bolsa; 4 y 6 de caja) porque se llegó a la cuota de 160.
- **Para qué sirve cada conjunto:** `train` entrena; `val` se usa para vigilar el sobreajuste y elegir la época (`best.pt`); `datos/prueba` es la prueba aparte, se toca una sola vez en el paso 7 y nunca se usa para decidir épocas, tamaño ni umbrales.
- **Comprobación de estructura y duplicados:** `python datos/herramientas/validar_dataset.py` devuelve `Resultado: estructura y etiquetas válidas.` (sin etiquetas huérfanas ni imágenes sin etiqueta, coordenadas dentro de 0–1, clases válidas y sin cajas degeneradas). Además calcula el MD5 de las 190 imágenes (160 de `train+val` y 30 de `prueba`) y no encuentra ningún duplicado exacto (190 hashes distintos). Tamaño de las imágenes: 32,4 MB en `train`, 7,6 MB en `val` y 4,9 MB en `prueba` (44,8 MB en total). Con `--strict-minimos` el resultado es válido.
- **Origen de cada imagen:** las 160 de `train+val`, en `datos/CREDITOS.csv` (160 filas); las 30 de `prueba` son fotos propias (`foto_01.jpg` … `foto_30.jpg`) y sus etiquetas están en `datos/prueba/labels/`.

## 4. Datos personales

- **Sin personas:** se retira cualquier imagen con cara, cabeza, tronco o cuerpo, aunque sea de fondo o en un reflejo; una mano sola vale. En Open Images se quitan las imágenes con anotación de persona y, además, se revisan a ojo en las hojas de contacto.
- **Descargadas y quitadas:** para llegar a las 160 imágenes finales se partió de los metadatos de Open Images `train` (15.394 imágenes con cajas de las 4 clases; 11.653 sin anotación de persona) y del pool filtrado por licencia CC BY 2.0, sin persona, sin `IsGroupOf`/`IsDepiction`/`IsInside` y con rotación 0: 7.276 imágenes de botella (4.332 simples y 851 parejas), 977 de lata (670 y 99), 367 de bolsa (244 y 51) y 1.759 de caja (1.140 y 275).
  - **604 candidatas descargadas** para revisar (botella 204 simples + 52 parejas, lata 60 + 16, bolsa 132 + 16, caja 108 + 16).
  - **436 candidatas revisadas a ojo** en hojas de contacto; **168 descargadas no se llegaron a revisar** porque con las 192 aprobadas ya había margen suficiente sobre las 160 necesarias (36 simples + 4 parejas por clase).
  - **244 candidatas descartadas** en la revisión en hojas (motivo principal de cada una): **113** por material o tipo de objeto fuera de la definición (sobre todo botellas de vidrio, conservas, aerosoles, cajas de madera/plástico/metal, bolsas de embalaje, café, etc.); **47** por personas o partes del cuerpo (personas, piernas, pies, brazos); **35** por objeto demasiado pequeño, oscuro/dudoso o escena confusa; **25** por caja mal puesta u objeto recortado/tapado (por ejemplo cajas que cubren casi toda la imagen o piezas cortadas por el borde); **14** por piezas visibles sin anotar (varias botellas/latas/bolsas/cajas en la misma foto sin todas sus cajas); **10** por dibujos, juguetes, anuncios o representaciones (carteles antiguos, maquetas, juguetes de cartón).
  - **192 candidatas aprobadas** en la revisión en hojas. En la comprobación final de `val` se retiró una de ellas, `BD-S62` (botella cortada por el borde superior), y se sustituyó por `BD-S61`, otra aprobada que estaba en el sobrante. Resultado final: **191 aprobadas** (160 usadas + **31 sobrantes** sin usar por cuota: 2 simples y 2 parejas de botella; 6 y 4 de lata; 4 y 3 de bolsa; 4 y 6 de caja) y **245 descartadas** en total (244 en hojas + 1 en la comprobación final). Los sobrantes no se volvieron a revisar en detalle porque no entran en el dataset.
- **Fotos de la prueba aparte:** son del alumno y en varias aparecen sus manos, brazos, piernas o zapatos (sin caras ni otras personas identificables); se usan solo para evaluar el modelo en este proyecto académico.
- No se recogen datos de visitantes ni se guardan imágenes de la cámara de la feria; el detector solo procesa el fotograma y lo devuelve.

## 5. Limitaciones conocidas

- **Cambio de contexto:** las imágenes de Open Images son de otra cámara, otra luz y otros fondos; la prueba aparte sí está en condiciones de stand.
- **Clases desequilibradas en origen:** `Plastic bag` tiene muchas menos candidatas que `Bottle`; `bolsa` y `caja` son además deformables o mates y más difíciles. En el pool filtrado había 7.276 imágenes de botella frente a 367 de bolsa; `bolsa` necesitó una tanda extra de candidatos (72 simples más descargados, 24 revisados, 11 aprobados) y `caja` otra (48 simples más, 24 revisados, 8 aprobados) para llegar a 40 imágenes limpias por clase. Aun así, `bolsa` es la clase con menos margen de calidad y `lata` incluye café en lata, bebidas energéticas, cerveza, refrescos y algún té en lata, que son variantes válidas de la definición pero heterogéneas.
- **Definición estrecha:** `botella` es de plástico, pero en Open Images la clase `Bottle` incluye vidrio; se filtró a mano y todas las botellas de vidrio detectadas en la revisión se descartaron. Si en `val` o en la prueba aparece vidrio u otro objeto parecido, el modelo puede confundirlo; es una limitación de la definición aceptada en la decisión 2.3. En `caja` entran cajas de embalaje muy variadas (zapatería, productos electrónicos, medicamentos, regalo, cereales, etc.) mientras que la definición deja fuera cartón muy roto y otros materiales; en `lata` y `bolsa` ocurre lo mismo con objetos parecidos que no cumplen la definición.
- **Revisión sin CVAT y no exhaustiva:** no se usó CVAT (no estaba disponible); la revisión fue visual, de un solo revisor, con hojas de contacto, y las cajas no se redibujaron. Open Images no garantiza que estén anotadas todas las instancias de estas cuatro clases en cada foto: aunque se descartaron las escenas con piezas claramente visibles sin caja, alguna pieza pequeña de fondo o de otra clase podría quedar sin etiqueta. Además, las cajas son las originales de Open Images y pueden incluir objetos parcialmente tapados o muy ajustados; se descartaron las más claramente recortadas o mal puestas, no se afinó su precisión píxel a píxel.
- **Desequilibrio de tamaño:** los envases pequeños o muy tapados pueden quedar por debajo de 40 cajas o no detectarse. Se filtra por área mínima en la descarga, pero algunas cajas aceptadas siguen siendo pequeñas (por ejemplo varias `lata` y `botella` de área ~0,06–0,15).
- **Prueba aparte pequeña y en condiciones no ideales:** son 30 fotos propias (43 cajas: 10–12 por clase), hechas en casa y en una tienda, sobre cama, suelo, mesa, silla o estantería, no en el stand de la feria. La luz, los fondos y los ángulos no coinciden del todo con el puesto; algunas fotos son borrosas o tienen el objeto cortado o tapado por la mano. Además, en la prueba no se anotaron los objetos de fondo de estantería/tienda (packs de botellas, cajas de zapatos o sidra, objetos borrosos) ni un objeto rojo/blanco ambiguo junto a la botella en la foto 10; si el modelo los detecta, cuentan como falsos positivos. Con 10–12 cajas por clase, un solo acierto o fallo mueve la precisión o la exhaustividad unos 0,08–0,10, así que las cifras del paso 7 tendrán bastante variación y habrá que interpretarlas con cuidado.
