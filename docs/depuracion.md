# Diario de depuración · stand «Reciclaje»

> **Estado a 27/12/2026: pendiente de rellenar** con los 3–5 problemas importantes que aparezcan al entrenar, integrar y evaluar. Se escriben **sobre la marcha** (paso 8), con el mensaje real copiado de la terminal o del registro del contenedor.

Cada entrada lleva las seis partes en este orden:

```markdown
## <n>. <El error, en una línea>

**Síntoma.** <lo que se ve, con el mensaje real copiado de la terminal>
**Hipótesis.** <qué crees que lo causa y por qué>
**Prueba.** <qué hiciste para confirmarla o descartarla: una orden, una herramienta>
**Causa.** <lo que de verdad pasaba>
**Arreglo.** <qué cambiaste>
**Comprobación.** <cómo sabes que ya no pasa>
```

## Candidatos a entrada (se convierten en entrada real o se tachan cuando se comprueben)

| Cuándo | Qué hay que probar | Herramienta |
|---|---|---|
| Dataset (paso 3) | Cajas de clase equivocada, personas o dibujos que se cuelan de Open Images; cajas fuera del borde al convertir | Revisión en CVAT + script de recuento |
| Exportación a ONNX (paso 5) | `Unsupported model IR version: 10, max supported IR version: 9` si se exporta con otra versión de `onnx` distinta de 1.23.2 | Celda 7 del cuaderno 01 (con onnxruntime 1.17.0) |
| Procesador (paso 6) | Clase con tilde o nombre con espacio que sale como `??` en `cv2.putText`; número de clases de los metadatos distinto de 4; `INVALID_ARGUMENT: Invalid rank for input` | `tools/probar_detector.py`, `tools/medir_tiempos.py` |
| App (paso 6) | El modelo no aparece o el detector no arranca en el contenedor; el panel no muestra el contenedor | `docker compose logs`, registro del contenedor, navegador |
| Evaluación (paso 7) | Clase que no cumple (por ejemplo `bolsa`) por poquísimas cajas o por confusión con `caja` | Cuaderno 02 + salida de `probar_detector.py` |

## Entradas

`[PENDIENTE: añadir aquí cada error real con sus seis partes]`
