# Mi plan · Lucas López López · Reciclaje

## 1. Calendario

| Paso | Fecha prevista | Hecho |
|---|---|---|
| 1. Prepara tu repositorio | 22/12/2026 | [ ] |
| 2. Fija tu stand y tu objetivo | 22/12/2026 | [ ] |
| 3. Reúne y anota tu dataset | 28/12/2026 | [x] |
| 4. Haz tu prueba aparte | 30/12/2026 | [x] |
| 5. Entrena y exporta tu modelo | 31/12/2026 | [ ] |
| 6. Adapta tu procesador y pon tu modelo en la app | 02/01/2027 | [ ] |
| 7. Evalúa sobre tu prueba aparte | 04/01/2027 | [ ] |
| 8. Escribe tu diario de depuración | 05/01/2027 | [ ] |
| 9. Escribe docs/decisiones.md | 06/01/2027 | [ ] |
| 10. Documenta tu código y genera docs/api/ | 07/01/2027 | [ ] |
| 11. Escribe tu README | 07/01/2027 | [ ] |
| 12. Etiqueta v1.0, revisa y entrega (hasta el viernes 8/1) | 08/01/2027 | [ ] |

## 2. Mi stand y mi objetivo (requisito R1: no se cambia después sin explicarlo en el registro 2)

Clases: botella, lata, bolsa, caja (4, sin tildes ni espacios; al menos 40 cajas de cada una)

| Clase | Precisión mínima | Exhaustividad mínima |
|---|---|---|
| botella | 0.70 | 0.70 |
| lata | 0.70 | 0.70 |
| bolsa | 0.70 | 0.70 |
| caja | 0.70 | 0.70 |

FPS mínimos en la app: 10

Por qué estas cifras: en el stand me molesta más que un objeto se quede sin detectar (un falso negativo, que baja la exhaustividad) que alguna caja inventada de vez en cuando (que baja la precisión). Con 120 imágenes y cuatro clases, 0.70 en ambas métricas por clase es un objetivo realista para la primera versión; los 10 FPS mínimos son el umbral para que la app se vea fluida en el vídeo del stand, aunque el objetivo de la app es trabajar a 15 FPS.

## 3. Decisiones de mi stand

a) Mis imágenes (paso 3 · docs/dataset.md):
   las 120 imágenes saldrán de Open Images. Revisaré los metadatos de licencia de cada imagen y usaré solo las que pueda reutilizar; citaré las fuentes y licencias concretas en docs/dataset.md. Buscaré las clases bottle, can, bag y box, las anotaré en formato YOLO y revisaré que haya al menos 40 cajas de cada clase.

b) Mi prueba aparte (paso 4 · docs/dataset.md):
   haré 30 fotos propias en condiciones de stand (mesa, luz interior y fondo parecido al del puesto) con objetos reales de distintas marcas y tamaños. Evitaré que se parezcan a las de entrenamiento usando objetos que no estén en Open Images, fondos y ángulos nuevos y ninguna imagen duplicada o descargada.

c) Dónde entrenaré (paso 5):
   en Google Colab con GPU T4, porque mi equipo no tiene una GPU adecuada y en el taller ya comprobé que el cuaderno de entrenamiento funciona en Colab.

d) Con qué modelo empezaré (paso 5 · registro 2):
   YOLO26n (yolo26n.pt), con tamaño de entrada 640 y 100 épocas. Elijo la variante n porque es la más ligera y la que mejor encaja con la app en CPU; 640 es la resolución del cuaderno del taller y da buen detalle para objetos pequeños; 100 épocas es la configuración de partida del taller y después decidiré si la ajusto mirando las curvas.

e) Opcional: qué ejemplos de la parte B pienso hacer.
   Los ejemplos 3 «¿.pt o .onnx, con tu modelo?» (medir latencia en la app) y 6 «¿Qué época eliges y por qué?» (elegir la época con results.csv). Si hago la defensa, también explicaré el ejemplo 2, el recorrido del fotograma.

## 4. Vídeo y/o defensa (en firme)

- Vídeo: si
- Defensa: sí

