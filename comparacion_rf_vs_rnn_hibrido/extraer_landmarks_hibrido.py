import cv2
import numpy as np
import os
import json
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATASET_LSCH_DIR = os.path.join(ROOT_DIR, "dataset_lsch")
REPORTE_OVERLAP_PATH = os.path.join(ROOT_DIR, "data", "asl", "reporte_overlapping.json")
HAND_TASK_PATH = os.path.join(ROOT_DIR, "modelos", "hand_landmarker.task")
OUTPUT_NPZ = os.path.join(BASE_DIR, "datos_hibrido_preparados.npz")

FRAMES_POR_SECUENCIA = 10
NUM_FEATURES = 42  # 21 puntos * (x, y) normalizados respecto a la muñeca


def crear_detector_mano():
    if not os.path.exists(HAND_TASK_PATH):
        raise FileNotFoundError(f"No se encontró el modelo de MediaPipe en {HAND_TASK_PATH}")
    base_options = mp_python.BaseOptions(model_asset_path=HAND_TASK_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def normalizar_puntos_mano(mano_landmarks):
    coords = np.array([[lm.x, lm.y] for lm in mano_landmarks], dtype=np.float32)  # (21, 2)
    muneca = coords[0].copy()  # (2,)
    relativos = coords[1:] - muneca  # (20, 2)
    max_dist = np.max(np.linalg.norm(relativos, axis=1))
    if max_dist > 1e-5:
        relativos = relativos / max_dist
    return np.concatenate([muneca, relativos.flatten()]).astype(np.float32)  # (42,)


def procesar_video(ruta_video, detector, num_frames=FRAMES_POR_SECUENCIA, es_clase_nada=False):
    cap = cv2.VideoCapture(ruta_video)
    secuencia_puntos = []

    while cap.isOpened():
        exito, frame = cap.read()
        if not exito:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        resultados = detector.detect(mp_image)

        puntos_frame = np.zeros(NUM_FEATURES, dtype=np.float32)
        if resultados.hand_landmarks:
            puntos_frame = normalizar_puntos_mano(resultados.hand_landmarks[0])

        secuencia_puntos.append(puntos_frame)

    cap.release()

    if len(secuencia_puntos) < num_frames:
        return []

    if es_clase_nada:
        frames_base = secuencia_puntos
    else:
        frames_con_mano = [p for p in secuencia_puntos if np.sum(np.abs(p)) > 0]
        frames_base = frames_con_mano if len(frames_con_mano) >= 3 else secuencia_puntos

    ventanas = []
    # 1. Muestreo uniforme de todo el gesto
    indices = np.linspace(0, len(frames_base) - 1, num_frames, dtype=int)
    ventanas.append(np.array([frames_base[i] for i in indices], dtype=np.float32))

    # 2. Ventanas deslizantes para capturar variaciones temporales
    if len(frames_base) >= num_frames:
        pasos = np.linspace(0, len(frames_base) - num_frames, min(3, len(frames_base) - num_frames + 1), dtype=int)
        for inicio in np.unique(pasos):
            sub = np.array(frames_base[inicio:inicio + num_frames], dtype=np.float32)
            ventanas.append(sub)

    return ventanas


def aumentar_secuencia(secuencia, num_variaciones=3):
    variaciones = [secuencia]
    es_vacia = np.sum(np.abs(secuencia)) == 0
    for _ in range(num_variaciones):
        if es_vacia:
            variaciones.append(secuencia.copy())
        else:
            ruido = np.random.normal(0, 0.012, secuencia.shape).astype(np.float32)
            escala = np.random.uniform(0.95, 1.05)
            mascara = (secuencia != 0).astype(np.float32)
            nueva = (secuencia * escala + ruido) * mascara
            variaciones.append(nueva.astype(np.float32))
    return variaciones


def main():
    print("=" * 70)
    print(" EXTRACCIÓN DATASET HÍBRIDO DEL PROTOTIPO (LSCh + ASL: 11 CLASES) ")
    print("=" * 70)

    # Reunir rutas por clase desde ambos orígenes
    videos_por_clase = {}

    # 1. Dataset local LSCh
    for etiqueta in sorted(os.listdir(DATASET_LSCH_DIR)):
        carpeta = os.path.join(DATASET_LSCH_DIR, etiqueta)
        if os.path.isdir(carpeta):
            rutas = sorted([
                os.path.join(carpeta, f) for f in os.listdir(carpeta)
                if f.endswith((".mp4", ".avi", ".mov"))
            ])
            if rutas:
                videos_por_clase[etiqueta] = rutas

    # 2. Videos aprobados de ASL en reporte_overlapping.json
    if os.path.exists(REPORTE_OVERLAP_PATH):
        with open(REPORTE_OVERLAP_PATH, "r", encoding="utf-8") as f:
            reporte = json.load(f)
        for v in reporte.get("videos", []):
            if v.get("aprobado_para_entrenar") and v.get("tipo") == "nueva_clase_chilena":
                clase = v["clase_lsch_asignada"]
                ruta_rel = v["ruta"]
                ruta_abs = ruta_rel if os.path.isabs(ruta_rel) else os.path.join(ROOT_DIR, ruta_rel)
                if os.path.exists(ruta_abs):
                    videos_por_clase.setdefault(clase, []).append(ruta_abs)

    clases = sorted(videos_por_clase.keys())
    print(f"Total de clases del prototipo ({len(clases)}): {clases}")

    detector = crear_detector_mano()

    X_train, y_train = [], []
    X_test, y_test = [], []
    np.random.seed(42)

    for idx_clase, clase in enumerate(clases):
        rutas = sorted(videos_por_clase[clase])
        indices_shuffled = np.random.RandomState(seed=42 + idx_clase).permutation(len(rutas))
        test_idx = set(indices_shuffled[:2])  # 2 videos inéditos para Test por clase

        rutas_train = [rutas[i] for i in range(len(rutas)) if i not in test_idx]
        rutas_test = [rutas[i] for i in range(len(rutas)) if i in test_idx]

        es_nada = (clase == "nada")
        n_train, n_test = 0, 0

        for r in rutas_train:
            ventanas = procesar_video(r, detector, es_clase_nada=es_nada)
            for v in ventanas:
                for v_aug in aumentar_secuencia(v, num_variaciones=3):
                    X_train.append(v_aug)
                    y_train.append(idx_clase)
                    n_train += 1

        for r in rutas_test:
            ventanas = procesar_video(r, detector, es_clase_nada=es_nada)
            for v in ventanas:
                X_test.append(v)
                y_test.append(idx_clase)
                n_test += 1

        print(f"  [{clase:<10}] Videos: {len(rutas_train)} Train / {len(rutas_test)} Test -> Muestras: Train={n_train}, Test={n_test}")

    detector.close()

    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int64)
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int64)

    print("\n" + "=" * 70)
    print("RESUMEN FINAL DATASET HÍBRIDO (11 CLASES):")
    print(f"  X_train shape: {X_train.shape} | y_train: {y_train.shape}")
    print(f"  X_test  shape: {X_test.shape}  | y_test:  {y_test.shape}")
    print("=" * 70)

    np.savez_compressed(
        OUTPUT_NPZ,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        clases=np.array(clases)
    )
    print(f"[OK] Datos guardados en: {OUTPUT_NPZ}")


if __name__ == "__main__":
    main()
