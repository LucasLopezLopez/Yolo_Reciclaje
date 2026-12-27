# Limitaciones conocidas · stand «Reciclaje»

Lo que el componente no hace bien o directamente no hace. Se escribe aquí lo que se sepa antes de entrenar y se completa con lo que salga en la evaluación (paso 7). Un fallo sin resolver va a `docs/fallos.md`.

## Del modelo y del objetivo

- **Objetivo exigente por clase:** se pide precisión ≥ 0,70 y exhaustividad ≥ 0,70 en las cuatro clases, con 30 fotos de prueba. Si una clase no lo cumple, no baja la nota por sí solo, pero hay que documentarlo en el cuaderno 02, en el README (apartado 1) y aquí.
- **Pocas épocas y modelo pequeño:** YOLO26n con 160 imágenes puede quedarse corto en `bolsa` (deformable, fondos variados) o en envases pequeños; se verá con `results.csv` y en la prueba.
- **Época `best.pt` elegida con `val`:** puede sobreajustar a los 32 `val` si las clases están poco representadas.
- **Umbral único de confianza (0,40):** el mismo para las cuatro clases. Si una clase necesitara un umbral distinto para llegar a 0,70, en esta versión no se hace un umbral por clase; se apunta como mejora.

## De la definición de las clases

- **`botella` es solo de plástico**, pero en Open Images la clase `Bottle` mezcla vidrio, tarros y garrafas: las fotos de vidrio se filtran a mano y, si queda alguna, el modelo puede llamar `botella` a una botella de vidrio que en la app no debería ir al contenedor amarillo. Es la consecuencia asumida de la definición estrecha (decisión 2.3).
- **`lata` es solo de bebida** (no conservas, aerosoles ni botes de pintura); **`bolsa` es solo de plástico o film** (no tela ni papel); **`caja` es solo de cartón o cartulina rígida** (no plástico, madera, metal ni tetrabrik). Los objetos parecidos que no entran en la definición pueden no detectarse o confundirse.
- **`caja` puede confundirse con una bolsa de papel** o con una caja muy rota, porque la definición deja fuera ambos casos; si aparece en la prueba, se documenta como error en el cuaderno 02.

## Del dataset y de la prueba

- **Cambio de contexto:** las imágenes de Open Images salen de internet (otra luz, otro fondo, otra cámara). La prueba aparte sí es de stand, pero 30 fotos no cubren todas las condiciones reales de la feria (poca luz, reflejos, mucha gente alrededor).
- **Clases desequilibradas en Open Images:** `Plastic bag` tiene muchas menos candidatas que `Bottle`; puede costar llegar a 40 cajas de `bolsa` sin bajar la calidad. Se compensa con filtros y revisión; si aun así queda corta, se anota aquí y se decide antes de entrenar.
- **Sin personas:** las imágenes se seleccionan sin caras, cabezas ni cuerpos (una mano sola vale). En la feria sí habrá manos y personas detrás del envase; el modelo puede dibujar cajas falsas sobre ropa u objetos parecidos.
- **Fotos propias de la prueba:** los objetos de la prueba son reales y de marcas y tamaños distintos a los de Open Images, pero el alumno puede no tener ejemplos de todas las variantes (por ejemplo, lata fina, caja muy grande).

## De la app y del entorno

- **FPS máximos:** el frontend envía como mucho 15 fotogramas por segundo (`TARGET_FPS`), así que aunque el modelo fuera más rápido la app no pasa de ahí; el mínimo del objetivo son 10 FPS con objetos delante y sin otros contenedores consumiendo CPU.
- **«Contenedor amarillo» y «azul» son la simplificación del stand:** en el stand real el amarillo es envases de plástico y metal y el azul es papel y cartón; la app recomienda ese contenedor para las cuatro clases, sin distinguir materiales dentro de la misma clase ni otros tipos de envase que no reconoce.
- **Dependencia de `onnxruntime 1.17.0` en la app:** el modelo debe tener IR ≤ 9 (se exporta con `onnx==1.23.2`, que produce IR 8). Un ONNX exportado con otra versión puede no abrirse en el contenedor.
- **Solo CPU:** no se usa GPU en la app; la latencia depende de la CPU del equipo y de los procesos que estén en marcha.
