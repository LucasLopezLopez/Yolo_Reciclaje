# Decisiones técnicas · stand «Reciclaje»

> **Estado a 27/12/2026.** Los dos registros están decididos y con sus números fijados. La parte **Mi medida** y **Cuándo la cambiaría** de cada uno se completan con las cifras reales en los pasos 5, 6 y 7 (están marcadas `[PENDIENTE]`). Las decisiones generales del proyecto (stand, clases, dataset, entrenamiento, entrega, etc.) están en `Decisiones.md`, en la raíz de la carpeta de trabajo.
>
> Recordatorio de la rúbrica: cada registro lleva cinco partes en este orden: **Contexto · Opciones · Mi medida · Decisión · Cuándo la cambiaría**.

## 1. Librerías del procesador

**Contexto.** El stand «Reciclaje» reconoce cuatro clases (`botella`, `lata`, `bolsa`, `caja`) con un YOLO26n reentrenado y exportado a ONNX. El modelo se ejecuta en el servidor de la app, en CPU, en cada fotograma que llega de la operación 9.

**Opciones.**

| | `.pt` con `ultralytics` (sobre PyTorch) | `.onnx` con `onnxruntime` + NumPy + OpenCV |
|---|---|---|
| Qué hace por mí | Carga el modelo, preprocesa y hace el NMS dentro de `predict` | El procesador hace letterbox, inferencia y NMS a mano; `onnxruntime` solo ejecuta el grafo |
| Dependencias que arrastra | `torch` y `ultralytics` hacia la app | `onnxruntime`, NumPy y OpenCV (ya presentes en la app) |
| Licencia | AGPL-3.0 (ultralytics) + BSD (PyTorch) | MIT (onnxruntime) + BSD (NumPy) + Apache 2.0 (OpenCV) |
| Riesgo de versiones | Más piezas y actualizaciones frecuentes | Un fichero autocontenido; el formato ONNX es estable con opset 17 |
| Arranque | Más lento (carga PyTorch y el modelo) | Más rápido (solo abre el grafo) |
| Portabilidad a la app | Habría que meter PyTorch y ultralytics en el contenedor | El modelo ONNX va a `app/backend/assets/stand.onnx`; es lo que la app espera |

**Mi medida.** `[PENDIENTE: ejecutar tools/medir_tiempos.py con stand.onnx y best.pt]`

| Medida (40 imágenes de la prueba, mediana) | `.pt` con `ultralytics` | `.onnx` con `onnxruntime` |
|---|---|---|
| Tiempo por imagen | `[PENDIENTE]` ms | `[PENDIENTE]` ms |
| Tiempo de import | `[PENDIENTE]` s | `[PENDIENTE]` s |
| Paquete principal instalado | `torch: [PENDIENTE]` MB | `onnxruntime: [PENDIENTE]` MB |

Nota: la medida con `best.pt` se hace con `tools/medir_tiempos.py assets/stand.onnx ../../datos/prueba/images ruta/a/best.pt` (el tiempo del `.pt` incluye el preprocesado y el NMS de ultralytics; el del `.onnx` es el de `detectar()` del procesador). Si `best.pt` no está a mano, se descarga de Colab junto a `results.csv` y `args.yaml`.

**Decisión.** `onnxruntime`, NumPy y OpenCV con `app/backend/assets/stand.onnx` (opset 17). Razones: es lo que la app ya usa y espera (contrato `process(frame) -> frame` y operación 9 ya enganchada), el contenedor no necesita PyTorch, y el procesador dividido en cuatro etapas hace visible y medible cada paso. Es la opción que fijó el taller y no cambia el modelo de la app.

**Cuándo la cambiaría.** Si necesitara reentrenar o hacer *fine-tuning* dentro de la propia app o en el servidor (por ejemplo, con correcciones de los visitantes en marcha), entonces el `.pt` con `ultralytics` sería más directo. También si el posprocesado creciera mucho (seguimiento entre fotogramas, por ejemplo) y pasara de una cuarta parte del tiempo total. Qué pierdo con la decisión: la comodidad de que `predict` lo haga todo y la posibilidad de reentrenar desde el mismo objeto; a cambio, la app pesa y arranca menos.

## 2. El modelo elegido

**Contexto.** El objetivo de `mi_plan.md` (fijado el 21/12/2026) es precisión ≥ 0,70 y exhaustividad ≥ 0,70 en cada una de las cuatro clases sobre la prueba aparte, con al menos 10 FPS en la app. En el stand molesta más un falso negativo (un envase que no se ve) que un falso positivo ocasional. El equipo no tiene GPU; se entrena en Colab.

**Opciones.**

| | YOLO26n | YOLO26s / m | Otra familia (YOLO11n, YOLOv8n) |
|---|---|---|---|
| Tamaño y latencia en CPU | La más ligera; mejor para los 10 FPS mínimos | Más capacidad, pero más lenta; puede no llegar a los FPS en CPU | Válidas, pero el cuaderno del taller ya entrena YOLO26 y no hay motivo para cambiar |
| Datos que necesita | 160 imágenes y ~180 cajas van justas: por eso `n` | `s`/`m` pueden sobreajustar con tan pocos datos | — |
| Encaje con el taller y la app | Ya probado en el cuaderno y en la app | Habría que justificar el cambio y medir la latencia | Salirse del cuaderno oficial añade trabajo |
| Época de partida | 100 épocas, `imgsz=640`, semilla 0 (celda 2 del cuaderno) | — | — |
| Confianza / IoU | 0,40 / 0,45 (variables `STAND_CONF` y `STAND_IOU`) | — | — |

**Mi medida.** `[PENDIENTE: rellenar al terminar el paso 5 y el paso 7]`

- `val` (mejor época, `results.csv` / validación del cuaderno): mAP50 `[PENDIENTE]`, mAP50-95 `[PENDIENTE]`, época de `best.pt` `[PENDIENTE]`.
- Prueba aparte (cuaderno 02, umbral 0,40, acierto con IoU ≥ 0,5): tabla de precisión y exhaustividad por clase `[PENDIENTE]`.
- Latencia mediana en la app `[PENDIENTE]` ms y FPS con la operación 9 `[PENDIENTE]`.

**Decisión.** YOLO26n (`yolo26n.pt`), entrada de 640 × 640, 100 épocas en una sola tanda con semilla 0, quedándose con `best.pt`, exportado a ONNX con opset 17 (IR ≤ 9 para onnxruntime 1.17.0). Umbrales de la app: confianza 0,40 e IoU 0,45. Razones: es la variante más ligera y la que mejor encaja con la app en CPU; el tamaño 640 es el del cuaderno y da detalle suficiente para envases pequeños; con 160 imágenes un modelo más grande tendría más riesgo de sobreajuste; y los umbrales del ejemplo miden el objetivo con las mismas condiciones con las que se verá la app. El objetivo fijado no se cambia.

**Cuándo la cambiaría.** Si tras las 100 épocas `val` mostrara sobreajuste claro (mAP de entrenamiento subiendo y mAP de validación estancada o bajando) y el análisis de errores dijera que el modelo no tiene capacidad suficiente para las cuatro clases, probaría YOLO26s con la misma receta y mediría latencia y FPS; si lo que falla es una clase con pocos datos (`bolsa`), la palanca sería más datos y no el modelo. Esa revisión se haría solo con `val`, se explicaría en este registro y se declararía si la prueba aparte se reutilizó. Qué pierdo con la decisión: algo de capacidad frente a un modelo más grande y latencia extra frente a un 416.
