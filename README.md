# Reciclaje · detector del stand

> **Estado a 27/12/2026: app integrada, todavía sin dataset ni modelo propio.** La app de la feria (`app/`) es la copia del ejemplo común `mesa_fruta` (perfil ligero, operaciones 2, 3, 8 y 9) con el procesador del stand y el panel de contenedor ya enganchados; en `app/backend/assets/` falta el modelo entrenado `stand.onnx`. Lo marcado como `[PENDIENTE]` se completa al preparar los datos, entrenar y evaluar (pasos 3 a 11). No entregar tal cual.

## 1. Qué hace

El stand **«Reciclaje»** (idea 8: *un punto de reciclaje reconoce el envase que le enseñas para decir en qué contenedor va*) reconoce cuatro clases de envases y recomienda su contenedor:

| Clase | Contenedor que se muestra | Qué cuenta (definición estrecha) |
|---|---|---|
| `botella` | Amarillo | Botella de plástico para bebidas, con cuello y tapón; no vale vidrio ni garrafas |
| `lata` | Amarillo | Lata metálica de bebida; no valen conservas, aerosoles ni botes |
| `bolsa` | Amarillo | Bolsa o film de plástico; no valen tela, papel ni mochilas |
| `caja` | Azul | Caja de cartón o cartulina rígida; no valen plástico, madera, metal ni tetrabrik |

- **Componente:** procesador ONNX `DetectorStandProcessor` en `app/backend/processors/detector_stand.py`, con el modelo `app/backend/assets/stand.onnx` y la operación 9 («Stand») de la app de la feria; el panel de la operación 9 muestra los contenedores recomendados.
- **Objetivo fijado el 21/12/2026 en `mi_plan.md` (requisito R1):** precisión ≥ 0,70 y exhaustividad ≥ 0,70 en **cada una** de las cuatro clases sobre la prueba aparte (umbral de confianza 0,40; acierto con IoU ≥ 0,5), y **10 FPS mínimos** en la app (objetivo de trabajo 15 FPS).
- **Resultado:** `[PENDIENTE: pegar la tabla por clase del cuaderno 02 y decir si cumple o no y por qué]`. El detalle está en `notebooks/02_evaluacion.ipynb`.

## 2. Requisitos

- **Para entrenar y evaluar:** Python 3.12, entorno conda `dcsw-pry1` (`environment.yml`): `ultralytics==8.4.236`, `onnx==1.23.2`, `onnxslim==0.1.98`, `onnxruntime==1.17.0`, `numpy==1.26.4`, `torch==2.6.0+cpu`, `opencv-python`, `pandas`, `pyyaml`, `pdoc`, `jupyterlab`.
- **Para ejecutar el procesador (la app):** solo `onnxruntime==1.17.0`, NumPy y OpenCV, dentro del contenedor de la app.
- **Para la app:** Docker con `docker compose` y el modelo ligero `yolo26n.pt` para la operación 3 (no está en el repositorio: se descarga en el apartado 3).
- **Para entrenar:** Google Colab con GPU T4 (el equipo del alumno no tiene GPU); el cuaderno `notebooks/01_entrenamiento.ipynb` también funciona en local, pero 100 épocas en CPU son horas.

## 3. Instalación y arranque

Desde la raíz del repositorio:

```bash
# 1) Entorno de Python (una vez) y activarlo en cada terminal
conda env create -f environment.yml
conda activate dcsw-pry1

# 2) Modelo base de YOLO26n para la operación 3 de la app (5,3 MB; no se versiona: está en .gitignore)
curl -L -o app/backend/assets/yolo26n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt
sha256sum app/backend/assets/yolo26n.pt     # debe empezar por 9b09cc8bf347 (en PowerShell: Get-FileHash -Algorithm SHA256 app\backend\assets\yolo26n.pt)

# 3) Arrancar la app (perfil ligero)
cd app
docker compose -f docker-compose.lite.yml up --build -d
curl -s http://localhost:8000/health        # "operations" debe incluir el 9
# abrir http://localhost/  ·  parar:  docker compose -f docker-compose.lite.yml down
```

- **La app** es la copia del ejemplo común del módulo (`mesa_fruta`, perfil ligero): backend FastAPI + WebSocket, frontend servido por nginx y `docker-compose.lite.yml`. Operaciones disponibles: 2 (blur de caras), 3 (objetos con YOLO26n), 8 (grises) y 9 (stand). La operación 9 carga `app/backend/assets/stand.onnx`; mientras no se entrene, `[PENDIENTE: incluir app/backend/assets/stand.onnx]`.
- Si el puerto 80 está ocupado: `FERIA_HTTP_PORT=8080 docker compose -f docker-compose.lite.yml up --build -d` y abrir `http://localhost:8080/`.
- **Entrenar (Colab):** desde `datos/`, comprimir `dataset/` en `dataset.zip` (`python -m zipfile -c dataset.zip dataset/`), subir `notebooks/01_entrenamiento.ipynb` a Colab, activar GPU T4 y ejecutar las celdas en orden; la primera pide `dataset.zip`. Descargar `best.onnx` y copiarlo como `app/backend/assets/stand.onnx`.

## 4. Uso

- **En la app:** abrir la interfaz, pulsar el botón **Stand** (operación 9) y enseñar envases a la cámara, o cargar un vídeo de prueba. Cada envase sale recuadrado con `clase puntuación`; el panel muestra el contenedor recomendado para las clases detectadas y abajo se leen el número de objetos, la latencia y los FPS.
- **Captura real:** `capturaRealOp9.png`, junto a este README, con la operación 9 activa. `[PENDIENTE: captura real con al menos dos clases legibles y el panel de contenedor; no vale la fruta del ejemplo]`.
- **Prueba fuera de la app (sin Docker):** desde `app/backend`,

  ```bash
  python tools/probar_detector.py assets/stand.onnx ../../datos/prueba/images /tmp/salida_prueba
  ```

  escribe en la terminal una línea por imagen con las clases detectadas y la latencia mediana, y deja las cajas dibujadas en la carpeta de salida.
- **Vídeo para la operación 9:** `python tools/hacer_video.py ../../datos/prueba/images /tmp/prueba.webm` genera un WebM (VP8, 640 × 480, 15 FPS, 2 s por imagen) con las fotos de la prueba; en la app se elige con «Fitxer de vídeo…» en el selector de la cabecera.
- **Vídeo de la entrega:** `[PENDIENTE: enlace en EnlaceAlVideo.txt; máximo 8 minutos, pantalla y voz]`.

## 5. El modelo

- **Fichero:** `app/backend/assets/stand.onnx` `[PENDIENTE: incluir el modelo exportado]`.
- **Origen:** entrenado en Google Colab (GPU T4) con `notebooks/01_entrenamiento.ipynb` a partir de `yolo26n.pt`, 100 épocas, `imgsz=640`, `seed=0`, 4 clases; datasets y licencias en `docs/dataset.md`.
- **Entrada:** `[1, 3, 640, 640]`, float32, RGB, valores de 0 a 1, con letterbox gris 114.
- **Salida:** `[1, 8, 8400]` (`4 + 4 clases`, sin objeto separado) `[PENDIENTE: confirmar con la celda 7 del cuaderno 01]`.
- **Formato:** ONNX **opset 17**, IR ≤ 9 (con `onnx==1.23.2` sale IR 8), para que lo abra `onnxruntime 1.17.0` de la app. Clases en los metadatos `names` (`{0: 'botella', 1: 'lata', 2: 'bolsa', 3: 'caja'}`).
- **Versiones:** `ultralytics 8.4.236` (primera que entrena YOLO26), `onnx 1.23.2`, `onnxruntime 1.17.0`.

## 6. Cómo se integra

El procesador cumple el contrato de la app, `process(frame BGR) -> frame BGR` del mismo tamaño, y se engancha en los cinco sitios de la app:

① `app/backend/main.py` (líneas 36 y 58): `from processors.detector_stand import DetectorStandProcessor` y atributo `detector_stand` en `AppState`.
② `app/backend/main.py` (líneas 95 y 96): en `lifespan`, se crea `state.detector_stand = DetectorStandProcessor()` al arrancar.
③ `app/backend/main.py` (líneas 270 a 273): en `process_frame`, `elif op == 9:` llama a `procesar_con_contenedores(frame)` (una sola inferencia; dibuja con `dibujar` y guarda los contenedores en `state.ultimos_contenedores`).
④ `app/backend/main.py` (línea 48): el `9` en `VALID_OPS = (2, 3, 8, 9) if LITE else ...`.
⑤ `app/frontend/static/index.html` (93–97) y `app.js` (60): botón `data-op="9"` («Stand») y `9: "Stand"` en `OP_NAMES`.

**Panel del stand (decisión 6.1 C):** la operación 9 muestra en el panel derecho los contenedores recomendados (`botella`, `lata` y `bolsa` → *Contenidor groc*; `caja` → *Contenidor blau*). Es un sexto sitio, marcado con `⑥`:

| Sitio | Fichero | Qué se ha añadido |
|---|---|---|
| ⑥ regla | `app/backend/processors/detector_stand.py` | `CONTENEDOR_POR_CLASE`, `contenedor_de()`, `contenedores(detecciones)` y `procesar_con_contenedores(frame)` |
| ⑥ backend | `app/backend/main.py` | `state.ultimos_contenedores` (59), rama de la operación 9 (270–273) y campo `"contenedores"` del mensaje del WebSocket (363–364) |
| ⑥ frontend | `app/frontend/static/index.html` | panel `#containerPanel` / `#containerList` (136–142) |
| ⑥ frontend | `app/frontend/static/app.js` | tabla `CONTENEDORES` (64–68), `syncOperationUI()` (90–91), `renderContenedores()` (95–122) y lectura de `data.contenedores` (398) |
| ⑥ estilos | `app/frontend/static/style.css` | estilos `.container-panel`, `.container-chip`, `.container-dot` (líneas 317–337, bloque «Panel del stand») |

El campo `contenedores` solo viaja en los mensajes de la operación 9 (`["amarillo"]`, `["azul"]`, `["amarillo", "azul"]` o `[]`); las demás operaciones y el contrato `process(frame) -> frame` no cambian.

- **Comprobado el 27/12/2026 (sin el modelo real todavía):** con `docker compose -f docker-compose.lite.yml up --build -d`, `GET /health` devuelve `operations: [2, 3, 8, 9]` y, enviando una foto por el WebSocket, responden las operaciones 2, 3, 8 y 9; solo la 9 trae `contenedores`. Como el `stand.onnx` del stand aún no existe, la prueba se hizo con un ONNX temporal de ejemplo con las clases renombradas a `botella`, `lata` y `caja` (y con las clases de ejemplo, que dan `["desconocido"]`): la operación 9 devolvió `["amarillo", "azul"]` y dibujó las cajas. Ese ONNX temporal **no** está en el repositorio. Falta repetirlo con `app/backend/assets/stand.onnx` real.
- **Cómo llevarlo a otra copia de la app:** copiar `detector_stand.py` y `stand.onnx`, mantener los cinco sitios y reconstruir el contenedor; el panel del stand es opcional fuera de este repositorio.

## 7. Parámetros

| Parámetro | Valor por defecto | Qué es | Cómo se cambia |
|---|---|---|---|
| `STAND_CONF` (`CONF`) | 0,40 | Confianza mínima para aceptar una detección | Variable de entorno del contenedor o del sistema (`STAND_CONF=0.35`) |
| `STAND_IOU` (`IOU`) | 0,45 | Solape máximo (IoU) antes de que el NMS suprima una caja | Variable de entorno (`STAND_IOU=0.50`) |
| `TARGET_FPS` (frontend) | 15 | FPS máximos que envía el navegador | `app.js`; no se toca en este proyecto |

Los valores se leen una vez al importar el módulo. Cualquier cambio se prueba con `val` y con el vídeo de prueba (nunca con la prueba aparte para elegir) y se apunta en `docs/decisiones.md` (registro 2).

## 8. Limitaciones

Resumen: definición estrecha de las clases (`botella` solo de plástico; `lata` solo de bebida; `bolsa` solo de plástico; `caja` solo de cartón), fotos de Open Images con otro contexto que el stand, `bolsa` con pocos datos en origen, 30 fotos de prueba que no cubren todas las condiciones de la feria y máximo de 15 FPS del frontend. El detalle está en `docs/limitaciones.md`; los fallos que sigan abiertos al entregar, en `docs/fallos.md`.

## 9. Documentación de la API

La documentación del procesador se genera con pdoc desde sus docstrings, en `docs/api/detector_stand.html`:

```bash
cd app/backend/processors
python -m pdoc --docformat google detector_stand -o ../../../docs/api
```

Generado el 27/12/2026 con la versión actual del procesador (`docs/api/{detector_stand.html,index.html,search.js}`); si se cambia `detector_stand.py`, hay que regenerarlo con el comando de arriba antes de entregar.

## 10. Decisiones

- `docs/decisiones.md`, **registro 1 · Librerías del procesador:** `.pt` con ultralytics frente a `.onnx` con onnxruntime + NumPy + OpenCV; se elige ONNX y se mide con `tools/medir_tiempos.py`.
- `docs/decisiones.md`, **registro 2 · El modelo elegido:** YOLO26n, 640 px, 100 épocas, semilla 0, `best.pt`, umbrales 0,40 / 0,45, para el objetivo 0,70 / 0,70 por clase y 10 FPS.
- El resto de decisiones del proyecto (stand, clases, dataset, prueba aparte, Colab, vídeo y defensa, entrega…) están en `Decisiones.md`, en la carpeta de trabajo del proyecto.

## 11. Versiones

- **Versión que se entrega:** etiqueta anotada `v1.0` (`git tag -a v1.0 -m "Entrega Proyecto 1 · stand Reciclaje"` y `git push origin v1.0`; las etiquetas no se suben con el `push` normal).
- **Remoto:** `origin` → `https://github.com/LucasLopezLopez/Yolo_Reciclaje` `[PENDIENTE: crear el repositorio en GitHub y subir]`.
- **Historia:** `Desarrollo de componentes software para sistemas de aprendizaje automático · Curso de especialización en Aprendizaje automático: gestión de datos y entrenamiento · IES Simarro · 2026-2027`.

## 12. Uso de IA

- `[PENDIENTE: declaración de uso de IA de Lucas López López, conforme a las normas del módulo: qué herramientas, para qué (documentación, borradores, dudas de código) y qué se comprobó a mano]`.
- **Código que no es mío (citado):**
  - La app de la feria y la plantilla `mesa_fruta` (incluida la operación 9 y el procesador de ejemplo) son material del módulo, de Jose Ramón Cebolla (licencia CC BY-ND 4.0 en los documentos; la app, según el zip del ejemplo).
  - Buena parte de la estructura de `detector_stand.py`, `probar_detector.py` y `medir_tiempos.py` sigue los fragmentos y descripciones del taller `DCSW_PRY1_VIS_03_Taller`; se ha adaptado al stand «Reciclaje».
  - Plantillas `docs/`: las de `DCSW_PRY1_VIS_01_Presentacion_Proyecto.pdf` (diapositivas 25–27) y `DCSW_PRY1_VIS_04_Plan_Trabajo.pdf`.
