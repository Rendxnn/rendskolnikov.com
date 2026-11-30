# Detectar el cuerpo de una imagen

El script `detect_pose.py` analiza una imagen local con MediaPipe Pose Landmarker y genera dos archivos: un JSON con los landmarks y un PNG con el esqueleto sobre la fotografía. No modifica la página web ni la imagen de entrada.

## Preparación (una vez)

Desde la raíz del proyecto, con Python 3.13:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`.venv` aísla las dependencias de este proyecto. Ya se preparó en esta máquina; en futuras terminales basta con activarlo.

## Uso

```sh
source .venv/bin/activate
python detect_pose.py "/ruta/a/mi imagen.jpg"
```

Las comillas permiten usar rutas con espacios. Para `frontlever.jpg`, se generan `frontlever_pose.json` y `frontlever_pose.png` junto a la imagen. Repetir el comando reemplaza esos dos archivos generados.

Opciones:

```sh
python detect_pose.py foto.jpg --output-dir resultados
python detect_pose.py grupo.jpg --num-poses 3
python detect_pose.py foto.jpg --model /ruta/modelo.task
python detect_pose.py --help
```

La primera ejecución descarga el modelo Heavy oficial de Google (~30 MB) a `.models/`. Las siguientes reutilizan ese archivo. Con `--model` puedes proporcionar un modelo Pose Landmarker local y omitir la descarga. La inferencia se hace localmente: la imagen no se envía a un servicio remoto. `.venv/` y `.models/` están ignorados por Git.

Si no se detecta ninguna persona, se generan igualmente los dos archivos: el JSON tiene `pose_count: 0` y `poses: []`; el PNG es una copia de la imagen procesada, sin esqueleto. Si la ruta no existe, el formato no se puede leer o falla el modelo, el script termina con un mensaje de error y código 1.

## Cómo funciona el código

1. `parse_arguments()`: `argparse` lee la ruta obligatoria y las opciones de la terminal. `Path` permite manejar rutas como objetos.
2. `get_model()`: busca el archivo `.task`; si no existe, lo descarga por HTTPS y lo guarda para reutilizarlo. El modelo contiene los pesos entrenados que MediaPipe necesita para inferir articulaciones.
3. `main()`: abre la foto con Pillow, aplica la orientación EXIF (importante en fotos de teléfono), convierte a RGB y crea el objeto `mp.Image` a partir de un array de NumPy.
4. `PoseLandmarkerOptions`: configura inferencia CPU, modo `IMAGE`, cantidad máxima de personas y umbrales. `detector.detect(mp_image)` ejecuta la red. El bloque `with` libera los recursos al terminar.
5. `serialize_result()`: transforma los objetos de MediaPipe en listas y diccionarios normales, que `json.dumps()` puede guardar. Asocia cada índice con un nombre como `left_elbow` o `right_knee`.
6. `draw_skeleton()`: trabaja sobre una copia. `CONNECTIONS` indica qué pares de puntos unir (hombro-codo, codo-muñeca, etc.). Pillow dibuja líneas cian y puntos verdes si su visibilidad es >= 0.8, naranjas si es menor. Ese umbral solo controla el color; los puntos inciertos también se guardan y dibujan.
7. `main()` escribe el JSON y el PNG, y muestra sus rutas. `if __name__ == "__main__"` ejecuta el programa cuando lo invocas desde la terminal; no lo ejecuta si lo importas desde otro script.

## Leer el JSON

`poses` contiene las personas detectadas (hasta una por defecto). Cada persona tiene 33 landmarks, con:

| Campo | Contenido |
| --- | --- |
| `id`, `name` | Índice MediaPipe y nombre de la articulación. Izquierda/derecha son los lados del cuerpo según el modelo. |
| `image_normalized` | `x`, `y` normalizadas respecto al ancho/alto; `z` es profundidad relativa. No son tres coordenadas en metros. |
| `pixels` | `x`, `y` multiplicadas por ancho/alto de la imagen ya orientada. |
| `world_meters` | Posición 3D estimada en metros, con origen en el centro de las caderas. |
| `visibility` | Probabilidad estimada de que el punto sea visible; no mide precisión geométrica. |
| `presence` | Probabilidad estimada de que el landmark esté presente. |

Ejemplo para leer un codo sin memorizar su índice:

```python
import json

with open("frontlever_pose.json", encoding="utf-8") as file:
    result = json.load(file)

if result["poses"]:
    points = result["poses"][0]["landmarks"]
    elbow = next(point for point in points if point["name"] == "right_elbow")
    print(elbow["pixels"])
    print(elbow["world_meters"])
    print(elbow["visibility"])
```

## Límites

La profundidad se infiere de una sola foto. Oclusiones, poses poco habituales y extremidades superpuestas pueden causar errores, aunque el modelo devuelva los 33 puntos. El esqueleto es la salida sin corregir, no una reconstrucción anatómica calibrada. En imágenes con varias personas, el orden de las detecciones no constituye una identidad persistente.

Referencia oficial: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python
