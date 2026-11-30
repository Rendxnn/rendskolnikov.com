"""Detecta una pose en una imagen y guarda sus puntos y un esqueleto superpuesto.

Ejemplo: python detect_pose.py "/ruta/frontlever.jpg"
"""

import argparse
import json
import shutil
import ssl
import sys
from pathlib import Path
from urllib.request import urlopen

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)
DEFAULT_MODEL = Path(__file__).resolve().parent / ".models" / "pose_landmarker_heavy.task"

# Los índices y lados corresponden al cuerpo de la persona, no a la pantalla.
LANDMARK_NAMES = (
    "nose left_eye_inner left_eye left_eye_outer right_eye_inner right_eye "
    "right_eye_outer left_ear right_ear mouth_left mouth_right left_shoulder "
    "right_shoulder left_elbow right_elbow left_wrist right_wrist left_pinky "
    "right_pinky left_index right_index left_thumb right_thumb left_hip right_hip "
    "left_knee right_knee left_ankle right_ankle left_heel right_heel "
    "left_foot_index right_foot_index"
).split()

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Ruta de la imagen a analizar.")
    parser.add_argument("--output-dir", type=Path, help="Carpeta de salida; por defecto, junto a la imagen.")
    parser.add_argument("--model", type=Path, help="Modelo .task local; omite la descarga automática.")
    parser.add_argument("--num-poses", type=int, default=1, help="Máximo de personas a detectar (por defecto: 1).")
    args = parser.parse_args()
    if args.num_poses < 1:
        parser.error("--num-poses debe ser mayor que cero.")
    return args


def get_model(custom_model):
    if custom_model is not None:
        path = custom_model.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"No existe el modelo: {path}")
        return path
    if not DEFAULT_MODEL.is_file():
        import certifi

        print("Descargando modelo oficial MediaPipe Heavy (~30 MB)...", flush=True)
        DEFAULT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        temporary = DEFAULT_MODEL.with_suffix(".download")
        try:
            context = ssl.create_default_context(cafile=certifi.where())
            with urlopen(MODEL_URL, timeout=120, context=context) as response:
                with temporary.open("wb") as target:
                    shutil.copyfileobj(response, target)
            temporary.replace(DEFAULT_MODEL)
        finally:
            temporary.unlink(missing_ok=True)
    return DEFAULT_MODEL


def xyz(point):
    return {axis: float(getattr(point, axis)) for axis in ("x", "y", "z")}


def serialize_result(result, width, height):
    poses = []
    for pose_id, (image_points, world_points) in enumerate(
        zip(result.pose_landmarks, result.pose_world_landmarks)
    ):
        landmarks = []
        for index, (point, world) in enumerate(zip(image_points, world_points)):
            landmarks.append({
                "id": index,
                "name": LANDMARK_NAMES[index],
                "image_normalized": xyz(point),
                "pixels": {"x": float(point.x * width), "y": float(point.y * height)},
                "world_meters": xyz(world),
                "visibility": float(point.visibility),
                "presence": float(point.presence),
            })
        poses.append({"pose_id": pose_id, "landmarks": landmarks})
    return poses


def draw_skeleton(image, poses):
    from PIL import ImageDraw

    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    thickness = max(2, round(min(image.size) / 240))
    radius = thickness + 1
    for pose in poses:
        points = pose["landmarks"]
        for a, b in CONNECTIONS:
            start = tuple(points[a]["pixels"].values())
            end = tuple(points[b]["pixels"].values())
            draw.line((start, end), fill="#00dcff", width=thickness)
        for point in points:
            x, y = point["pixels"].values()
            # Dibujamos también puntos inciertos, pero los distinguimos con color.
            color = "#60ff90" if point["visibility"] >= 0.8 else "#ffb347"
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline="black")
    return overlay


def main():
    args = parse_arguments()
    source = args.image.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"No existe la imagen: {source}")

    import mediapipe as mp
    import numpy as np
    from PIL import Image, ImageOps

    # Respeta la orientación EXIF de fotografías de teléfono y elimina el canal alfa.
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    width, height = image.size
    model = get_model(args.model)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=args.num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(image))
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    poses = serialize_result(result, width, height)
    payload = {
        "schema_version": 1,
        "source_image": str(source),
        "image": {"width": width, "height": height, "exif_orientation_applied": True},
        "mediapipe_version": mp.__version__,
        "model_path": str(model),
        "model_url": MODEL_URL if args.model is None else None,
        "settings": {"running_mode": "IMAGE", "num_poses": args.num_poses, "min_pose_detection_confidence": 0.5, "min_pose_presence_confidence": 0.5},
        "coordinates": {
            "image_normalized": "x/image width; y/image height; z is relative depth, not meters. Origin of z: hip midpoint. Smaller z is closer to camera.",
            "pixels": "Coordinates in the image after EXIF orientation; origin top-left, x right, y down.",
            "world_meters": "Estimated 3D meters relative to the hip midpoint; not calibrated measurements.",
            "visibility": "Estimated likelihood of landmark visibility, not geometric accuracy.",
        },
        "pose_count": len(poses),
        "connections": CONNECTIONS,
        "poses": poses,
    }
    output_dir = (args.output_dir or source.parent).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{source.stem}_pose.json"
    overlay_path = output_dir / f"{source.stem}_pose.png"
    # Nunca sobrescribir la imagen de entrada, incluso con nombres poco comunes.
    if source in (json_path, overlay_path):
        raise ValueError("La salida coincide con la imagen original. Usa otra carpeta con --output-dir.")
    overlay = draw_skeleton(image, poses)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    overlay.save(overlay_path)
    print(f"Personas detectadas: {len(poses)}")
    if not poses:
        print("No se detectó un cuerpo: el JSON contiene poses=[] y la imagen no lleva esqueleto.")
    print(f"JSON: {json_path}\nImagen: {overlay_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
