import cv2
import numpy as np
import os
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
PALABRAS_OBJETIVO = ["hello", "yes", "no", "eat", "drink"]
VIDEOS_DIR = os.path.join(ROOT_DIR, "data", "asl", "videos")
HAND_TASK_PATH = os.path.join(ROOT_DIR, "modelos", "hand_landmarker.task")
OUTPUT_NPZ = os.path.join(BASE_DIR, "datos_preparados.npz")

FRAMES_POR_SECUENCIA = 10
NUM_FEATURES = 42  # 21 puntos * (x, y) normalizados con respecto a la muñeca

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
    """
    Normalización consistente con el pipeline del proyecto:
    - 2 coordenadas globales de la muñeca (trayectoria espacial).
    - 40 coordenadas de las 20 articulaciones relativas a la muñeca y escaladas por la distancia máxima.
    """
    coords = np.array([[lm.x, lm.y] for lm in mano_landmarks], dtype=np.float32)  # (21, 2)
    muneca = coords[0].copy()  # (2,)
    relativos = coords[1:] - muneca  # (20, 2)
    max_dist = np.max(np.linalg.norm(relativos, axis=1))
    if max_dist > 1e-5:
        relativos = relativos / max_dist
    return np.concatenate([muneca, relativos.flatten()]).astype(np.float32)  # (42,)

def procesar_video(ruta_video, detector, num_frames=FRAMES_POR_SECUENCIA):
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

    # Filtrar solo frames donde se detectó la mano
    frames_con_mano = [p for p in secuencia_puntos if np.sum(np.abs(p)) > 0]
    if len(frames_con_mano) < 3:
        # Fallback si hubo baja detección: usar la secuencia completa si tiene frames
        if len(secuencia_puntos) >= 3:
            frames_con_mano = secuencia_puntos
        else:
            return []

    ventanas = []
    # 1. Muestreo temporal uniforme representativo del gesto completo
    indices = np.linspace(0, len(frames_con_mano) - 1, num_frames, dtype=int)
    ventanas.append(np.array([frames_con_mano[i] for i in indices], dtype=np.float32))

    # 2. Ventanas deslizantes si hay suficientes frames
    if len(frames_con_mano) >= num_frames:
        pasos = np.linspace(0, len(frames_con_mano) - num_frames, min(3, len(frames_con_mano) - num_frames + 1), dtype=int)
        for inicio in np.unique(pasos):
            sub = np.array(frames_con_mano[inicio:inicio + num_frames], dtype=np.float32)
            ventanas.append(sub)

    return ventanas

def aumentar_secuencia(secuencia, num_variaciones=4):
    """Data augmentation sobre coordenadas para enriquecer el conjunto de entrenamiento."""
    variaciones = [secuencia]
    for _ in range(num_variaciones):
        ruido = np.random.normal(0, 0.012, secuencia.shape).astype(np.float32)
        escala = np.random.uniform(0.95, 1.05)
        mascara = (secuencia != 0).astype(np.float32)
        nueva = (secuencia * escala + ruido) * mascara
        variaciones.append(nueva.astype(np.float32))
    return variaciones

def main():
    print("=" * 65)
    print(" EXTRACCIÓN DE LANDMARKS MEDIAPIPE PARA 5 SEÑAS ")
    print(f" Palabras: {PALABRAS_OBJETIVO}")
    print("=" * 65)

    detector = crear_detector_mano()

    X_train, y_train = [], []
    X_test, y_test = [], []

    np.random.seed(42)

    for idx_clase, palabra in enumerate(PALABRAS_OBJETIVO):
        dir_palabra = os.path.join(VIDEOS_DIR, palabra)
        if not os.path.exists(dir_palabra):
            print(f"[ALERTA] No se encontró el directorio {dir_palabra}")
            continue

        archivos_video = sorted([f for f in os.listdir(dir_palabra) if f.endswith(".mp4")])
        print(f"\nProcesando '{palabra}' ({len(archivos_video)} videos encontrados)...")

        # Partición a nivel de video: 8 videos para Train, 2 videos para Test (80% / 20%)
        # Mezclamos con semilla fija para reproducibilidad
        indices_shuffled = np.random.RandomState(seed=42 + idx_clase).permutation(len(archivos_video))
        test_count = max(2, int(len(archivos_video) * 0.20))
        test_idx = set(indices_shuffled[:test_count])

        videos_train = [archivos_video[i] for i in range(len(archivos_video)) if i not in test_idx]
        videos_test = [archivos_video[i] for i in range(len(archivos_video)) if i in test_idx]

        print(f"  -> Videos Train ({len(videos_train)}): {videos_train}")
        print(f"  -> Videos Test  ({len(videos_test)}): {videos_test}")

        # Extraer Train con aumento de datos
        muestras_train = 0
        for vid in videos_train:
            ruta = os.path.join(dir_palabra, vid)
            ventanas = procesar_video(ruta, detector)
            for v in ventanas:
                # Aplicamos aumentación solo al conjunto de entrenamiento
                for v_aug in aumentar_secuencia(v, num_variaciones=3):
                    X_train.append(v_aug)
                    y_train.append(idx_clase)
                    muestras_train += 1

        # Extraer Test limpio (sin aumentación, estrictamente datos reales)
        muestras_test = 0
        for vid in videos_test:
            ruta = os.path.join(dir_palabra, vid)
            ventanas = procesar_video(ruta, detector)
            for v in ventanas:
                X_test.append(v)
                y_test.append(idx_clase)
                muestras_test += 1

        print(f"  -> Muestras generadas: Train={muestras_train}, Test={muestras_test}")

    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int64)
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int64)

    print("\n" + "=" * 65)
    print(f"RESUMEN FINAL DATASET:")
    print(f"  X_train shape: {X_train.shape} | y_train: {y_train.shape}")
    print(f"  X_test  shape: {X_test.shape}  | y_test:  {y_test.shape}")
    print("=" * 65)

    np.savez_compressed(
        OUTPUT_NPZ,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        clases=np.array(PALABRAS_OBJETIVO)
    )
    print(f"[OK] Datos guardados exitosamente en: {OUTPUT_NPZ}")

if __name__ == "__main__":
    main()
