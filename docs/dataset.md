# Dataset y prueba aparte · stand «Reciclaje»

> **Estado a 27/12/2026: esqueleto.** Los apartados 1 a 5 son la estructura fija de la ficha; los huecos marcados `[PENDIENTE]` se rellenan con los datos reales al terminar el paso 3 (dataset) y el paso 4 (prueba). Las definiciones de clase y los criterios ya están cerrados y no se cambian.

## 1. Fuente

- **Dataset de entrenamiento y validación (paso 3):** solo imágenes de **Open Images V7** (https://storage.googleapis.com/openimages/web/index.html), buscadas por las clases de origen `Bottle`, `Tin can`, `Plastic bag` y `Box`.
  - Fecha de descarga: `[PENDIENTE]`.
  - Script de descarga y conversión a YOLO: `[PENDIENTE: ruta del script en datos/herramientas/]`.
  - Revisión y corrección manual de las cajas: **CVAT** (una a una).
- **Prueba aparte (paso 4):** **30 fotos propias**, hechas con el móvil `[PENDIENTE: modelo y fecha]`, en condiciones de stand (mesa, luz interior y fondo parecido al del puesto), con envases reales de distintas marcas y tamaños. Sin fotos descargadas, sin duplicados y sin envases que estén en Open Images. Se anotaron a mano en CVAT antes de entrenar y no se usan para entrenar, validar ni ajustar nada.
- **Recuentos oficiales al cerrar el dataset (paso 3):** `[PENDIENTE: pegar aquí la salida de los comandos de recuento]`.

## 2. Licencia

- **Imágenes de Open Images:** se revisa la licencia de **cada imagen** antes de usarla. Solo entran las que permiten reutilización citando autor, fuente y licencia (CC BY 2.0 en las imágenes y CC BY 4.0 en las anotaciones, según la ficha de la idea 8). La comprobación de cuántas se descartaron y por qué: `[PENDIENTE]`.
- **Autoría y licencia de cada imagen usada:** una fila por imagen en `datos/CREDITOS.csv` (id de Open Images, archivo en el repo, clase, split, URL original, autor, licencia, URL de la licencia y fecha de descarga). Resumen por licencia y por autor: `[PENDIENTE]`.
- **Fotos propias de la prueba aparte:** son mías; se usan solo dentro de este proyecto académico.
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

En cada imagen se anotan **todas** las piezas visibles de las cuatro clases: una pieza sin caja enseña al modelo que eso no es un objeto.

### Recuentos

| Conjunto | Imágenes | Cajas `botella` | Cajas `lata` | Cajas `bolsa` | Cajas `caja` | Total cajas |
|---|---|---|---|---|---|---|
| `datos/dataset/train` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` |
| `datos/dataset/val` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` |
| `datos/prueba` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` | `[PENDIENTE]` |

- **Mínimos oficiales:** al menos 120 imágenes en `datos/dataset/` (sin contar la prueba) y al menos 40 cajas de cada clase entre train y val, más 30 fotos en `datos/prueba/`.
- **Objetivo de trabajo:** unas 160 imágenes en el dataset, unos 45 envases por clase (nunca menos de 40) y reparto 80/20 (128 train / 32 val), estratificado por clase, con semilla fija 0 y al menos 8–10 cajas de cada clase en `val`. Algunas fotos con 2–3 envases juntos.
- **Para qué sirve cada conjunto:** `train` entrena; `val` se usa para vigilar el sobreajuste y elegir la época (`best.pt`); `datos/prueba` es la prueba aparte, se toca una sola vez en el paso 7 y nunca se usa para decidir épocas, tamaño ni umbrales.
- **Comprobación de estructura y duplicados:** `[PENDIENTE: pegar la salida de find/md5sum]`.
- **Origen de cada imagen:** `datos/CREDITOS.csv`.

## 4. Datos personales

- **Sin personas:** se retira cualquier imagen con cara, cabeza, tronco o cuerpo, aunque sea de fondo o en un reflejo; una mano sola vale. En Open Images se quitan las imágenes con anotación de persona y, además, se revisan a ojo.
- **Descargadas y quitadas:** `[PENDIENTE: cuántas descargadas, cuántas quitadas por personas, cuántas por dibujos/juguetes/carteles, cuántas por no cumplir la definición de la clase o por cajas mal puestas]`.
- No se recogen datos de visitantes ni se guardan imágenes de la cámara de la feria; el detector solo procesa el fotograma y lo devuelve.

## 5. Limitaciones conocidas

- **Cambio de contexto:** las imágenes de Open Images son de otra cámara, otra luz y otros fondos; la prueba aparte sí está en condiciones de stand.
- **Clases desequilibradas en origen:** `Plastic bag` tiene muchas menos candidatas que `Bottle`; `bolsa` y `caja` son además deformables o mates y más difíciles. Si una clase se queda con menos cajas que las demás, se anota aquí.
- **Definición estrecha:** `botella` es de plástico, pero en Open Images la clase `Bottle` incluye vidrio; se filtra a mano. Si en `val` o en la prueba aparece vidrio u otro objeto parecido, el modelo puede confundirlo; es una limitación de la definición aceptada en la decisión 2.3.
- **Desequilibrio de tamaño:** los envases pequeños o muy tapados pueden quedar por debajo de 40 cajas o no detectarse.
- **Prueba aparte pequeña:** 30 fotos dan cifras con bastante variación de una imagen a otra; una sola foto con varios fallos mueve bastante la precisión o la exhaustividad de una clase.
