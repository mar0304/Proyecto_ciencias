import numpy as np
import os
import time
import json
import joblib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATOS_NPZ = os.path.join(BASE_DIR, "datos_preparados.npz")
DIR_MODELOS = os.path.join(BASE_DIR, "modelos")
DIR_RESULTADOS = os.path.join(BASE_DIR, "resultados")

os.makedirs(DIR_MODELOS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

# -------------------------------------------------------------
# ARQUITECTURA DE LA CNN (Convolucional 1D sobre Landmarks)
# -------------------------------------------------------------
class LandmarkCNN1D(nn.Module):
    def __init__(self, in_channels=42, num_classes=5):
        super(LandmarkCNN1D, self).__init__()
        self.conv_block = nn.Sequential(
            # Capa Conv 1: Detecta patrones locales entre frames adyacentes
            nn.Conv1d(in_channels=in_channels, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),  # seq_len: 10 -> 5

            # Capa Conv 2: Detecta correlaciones temporales de mayor orden
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  # (batch, 128, 1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x shape: (batch_size, in_channels=42, seq_len=10)
        feats = self.conv_block(x)
        feats = feats.squeeze(-1)  # (batch_size, 128)
        out = self.classifier(feats)
        return out

# -------------------------------------------------------------
# FUNCIÓN DE DIBUJADO DE MATRIZ DE CONFUSIÓN
# -------------------------------------------------------------
def graficar_matriz_confusion(cm, clases, titulo, ruta_guardado):
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation='nearest', cmap="Blues")
    plt.title(titulo, fontsize=13, fontweight='bold', pad=12)
    plt.colorbar()
    tick_marks = np.arange(len(clases))
    plt.xticks(tick_marks, clases, rotation=35, fontsize=11)
    plt.yticks(tick_marks, clases, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > thresh else "black"
            plt.text(j, i, f"{val}", horizontalalignment="center",
                     verticalalignment="center", color=color, fontsize=12, fontweight='bold')

    plt.ylabel('Etiqueta Real (Ground Truth)', fontsize=11)
    plt.xlabel('Predicción del Modelo', fontsize=11)
    plt.tight_layout()
    plt.savefig(ruta_guardado, dpi=300)
    plt.close()

# -------------------------------------------------------------
# ENTRENAMIENTO Y EVALUACIÓN PRINCIPAL
# -------------------------------------------------------------
def main():
    print("=" * 70)
    print(" EXPERIMENTO COMPARATIVO: RANDOM FOREST VS CNN (5 SEÑAS) ")
    print("=" * 70)

    # 1. Cargar Dataset
    data = np.load(DATOS_NPZ)
    X_train = data["X_train"]  # (628, 10, 42)
    y_train = data["y_train"]  # (628,)
    X_test = data["X_test"]    # (40, 10, 42)
    y_test = data["y_test"]    # (40,)
    clases = [str(c) for c in data["clases"]]

    print(f"Clases evaluadas ({len(clases)}): {clases}")
    print(f"Dimensiones de Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Dimensiones de Test:  X={X_test.shape}, y={y_test.shape}")

    # =========================================================
    # A) RANDOM FOREST
    # =========================================================
    print("\n" + "-" * 50)
    print(">>> 1. ENTRENANDO RANDOM FOREST...")
    print("-" * 50)

    # Aplanar secuencias para el modelo tabular de árboles
    X_train_rf = X_train.reshape(len(X_train), -1)  # (N, 420)
    X_test_rf = X_test.reshape(len(X_test), -1)    # (M, 420)

    rf_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        random_state=42,
        n_jobs=-1
    )

    t0_rf_train = time.time()
    rf_model.fit(X_train_rf, y_train)
    t_rf_train = time.time() - t0_rf_train

    # Inferencia y medición de latencia
    t0_rf_inf = time.time()
    y_pred_rf = rf_model.predict(X_test_rf)
    t_rf_inf_total = time.time() - t0_rf_inf
    latencia_rf_ms = (t_rf_inf_total / len(X_test_rf)) * 1000.0

    acc_rf = accuracy_score(y_test, y_pred_rf)
    f1_rf = f1_score(y_test, y_pred_rf, average='macro')
    prec_rf = precision_score(y_test, y_pred_rf, average='macro', zero_division=0)
    rec_rf = recall_score(y_test, y_pred_rf, average='macro')
    cm_rf = confusion_matrix(y_test, y_pred_rf)

    print(f"  [OK] RF entrenado en: {t_rf_train:.4f} s")
    print(f"  [OK] Latencia inferencia por muestra: {latencia_rf_ms:.3f} ms")
    print(f"  [OK] Accuracy Test: {acc_rf * 100:.2f}% | F1-Score (macro): {f1_rf:.4f}")

    # Guardar modelo RF
    ruta_modelo_rf = os.path.join(DIR_MODELOS, "random_forest_5_senas.joblib")
    joblib.dump(rf_model, ruta_modelo_rf)

    # =========================================================
    # B) CONVOLUTIONAL NEURAL NETWORK (CNN 1D)
    # =========================================================
    print("\n" + "-" * 50)
    print(">>> 2. ENTRENANDO CNN (CONV 1D SOBRE LANDMARKS)...")
    print("-" * 50)

    # Formatear tensores: (N, features=42, seq_len=10)
    X_train_cnn = torch.tensor(X_train, dtype=torch.float32).permute(0, 2, 1)
    y_train_cnn = torch.tensor(y_train, dtype=torch.long)
    X_test_cnn = torch.tensor(X_test, dtype=torch.float32).permute(0, 2, 1)
    y_test_cnn = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train_cnn, y_train_cnn)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    torch.manual_seed(42)
    cnn_model = LandmarkCNN1D(in_channels=42, num_classes=len(clases))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(cnn_model.parameters(), lr=0.002, weight_decay=1e-4)

    t0_cnn_train = time.time()
    epochs = 45
    cnn_model.train()
    for ep in range(1, epochs + 1):
        loss_total = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            salidas = cnn_model(bx)
            loss = criterion(salidas, by)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(bx)
        if ep % 10 == 0 or ep == epochs:
            print(f"  Época {ep:02d}/{epochs} - Loss: {loss_total / len(train_dataset):.4f}")

    t_cnn_train = time.time() - t0_cnn_train

    # Inferencia CNN
    cnn_model.eval()
    t0_cnn_inf = time.time()
    with torch.no_grad():
        logits_cnn = cnn_model(X_test_cnn)
        preds_cnn = torch.argmax(logits_cnn, dim=1).numpy()
    t_cnn_inf_total = time.time() - t0_cnn_inf
    latencia_cnn_ms = (t_cnn_inf_total / len(X_test_cnn)) * 1000.0

    acc_cnn = accuracy_score(y_test, preds_cnn)
    f1_cnn = f1_score(y_test, preds_cnn, average='macro')
    prec_cnn = precision_score(y_test, preds_cnn, average='macro', zero_division=0)
    rec_cnn = recall_score(y_test, preds_cnn, average='macro')
    cm_cnn = confusion_matrix(y_test, preds_cnn)

    print(f"  [OK] CNN entrenada en: {t_cnn_train:.4f} s")
    print(f"  [OK] Latencia inferencia por muestra: {latencia_cnn_ms:.3f} ms")
    print(f"  [OK] Accuracy Test: {acc_cnn * 100:.2f}% | F1-Score (macro): {f1_cnn:.4f}")

    # Guardar pesos CNN
    ruta_modelo_cnn = os.path.join(DIR_MODELOS, "cnn1d_5_senas.pth")
    torch.save({
        "model_state_dict": cnn_model.state_dict(),
        "clases": clases,
        "input_channels": 42,
        "seq_len": 10
    }, ruta_modelo_cnn)

    # =========================================================
    # C) GENERAR GRÁFICOS Y REPORTES
    # =========================================================
    print("\n" + "-" * 50)
    print(">>> 3. GENERANDO GRÁFICOS Y TABLAS COMPARATIVAS...")
    print("-" * 50)

    # 1. Matrices de Confusión
    graficar_matriz_confusion(
        cm_rf, clases,
        f"Matriz de Confusión - Random Forest (Acc: {acc_rf*100:.1f}%)",
        os.path.join(DIR_RESULTADOS, "matriz_confusion_rf.png")
    )
    graficar_matriz_confusion(
        cm_cnn, clases,
        f"Matriz de Confusión - CNN 1D (Acc: {acc_cnn*100:.1f}%)",
        os.path.join(DIR_RESULTADOS, "matriz_confusion_cnn.png")
    )

    # 2. Gráfico de Barras Comparativo
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # A) Accuracy y F1
    metricas = ['Accuracy (%)', 'F1-Score Macro (%)']
    rf_vals = [acc_rf * 100, f1_rf * 100]
    cnn_vals = [acc_cnn * 100, f1_cnn * 100]
    x = np.arange(len(metricas))
    w = 0.32

    axes[0].bar(x - w/2, rf_vals, width=w, label='Random Forest', color='#2b5c8f', edgecolor='black')
    axes[0].bar(x + w/2, cnn_vals, width=w, label='CNN 1D', color='#d95f02', edgecolor='black')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metricas, fontsize=11, fontweight='bold')
    axes[0].set_ylim(0, 105)
    axes[0].set_title('Rendimiento Predictivo en Test', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(axis='y', linestyle='--', alpha=0.6)
    for i, (rv, cv) in enumerate(zip(rf_vals, cnn_vals)):
        axes[0].text(i - w/2, rv + 2, f"{rv:.1f}%", ha='center', fontsize=10, fontweight='bold')
        axes[0].text(i + w/2, cv + 2, f"{cv:.1f}%", ha='center', fontsize=10, fontweight='bold')

    # B) Tiempo de Entrenamiento
    axes[1].bar(['Random Forest', 'CNN 1D'], [t_rf_train, t_cnn_train], color=['#2b5c8f', '#d95f02'], edgecolor='black', width=0.5)
    axes[1].set_ylabel('Segundos (s)', fontsize=11)
    axes[1].set_title('Tiempo de Entrenamiento', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', linestyle='--', alpha=0.6)
    for i, v in enumerate([t_rf_train, t_cnn_train]):
        axes[1].text(i, v + 0.05 * max(t_rf_train, t_cnn_train), f"{v:.2f} s", ha='center', fontsize=10, fontweight='bold')

    # C) Latencia de Inferencia por Muestra
    axes[2].bar(['Random Forest', 'CNN 1D'], [latencia_rf_ms, latencia_cnn_ms], color=['#2b5c8f', '#d95f02'], edgecolor='black', width=0.5)
    axes[2].set_ylabel('Milisegundos (ms / muestra)', fontsize=11)
    axes[2].set_title('Latencia de Inferencia', fontsize=12, fontweight='bold')
    axes[2].grid(axis='y', linestyle='--', alpha=0.6)
    for i, v in enumerate([latencia_rf_ms, latencia_cnn_ms]):
        axes[2].text(i, v + 0.05 * max(latencia_rf_ms, latencia_cnn_ms), f"{v:.3f} ms", ha='center', fontsize=10, fontweight='bold')

    plt.suptitle("Comparativa Científica: Random Forest vs. CNN (MediaPipe Landmarks)", fontsize=14, fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_RESULTADOS, "comparativa_metricas.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Guardar Reporte en JSON
    reporte = {
        "clases": clases,
        "muestras_train": len(X_train),
        "muestras_test": len(X_test),
        "random_forest": {
            "accuracy": float(acc_rf),
            "f1_score_macro": float(f1_rf),
            "precision_macro": float(prec_rf),
            "recall_macro": float(rec_rf),
            "tiempo_entrenamiento_s": float(t_rf_train),
            "latencia_inferencia_ms": float(latencia_rf_ms),
            "classification_report": classification_report(y_test, y_pred_rf, target_names=clases, output_dict=True)
        },
        "cnn_1d": {
            "accuracy": float(acc_cnn),
            "f1_score_macro": float(f1_cnn),
            "precision_macro": float(prec_cnn),
            "recall_macro": float(rec_cnn),
            "tiempo_entrenamiento_s": float(t_cnn_train),
            "latencia_inferencia_ms": float(latencia_cnn_ms),
            "classification_report": classification_report(y_test, preds_cnn, target_names=clases, output_dict=True)
        }
    }

    with open(os.path.join(DIR_RESULTADOS, "reporte_comparativo.json"), "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(" RESULTADOS FINALES DE LA COMPARACIÓN ")
    print("=" * 70)
    print(f"{'Métrica':<25} | {'Random Forest':<18} | {'CNN 1D':<18}")
    print("-" * 70)
    print(f"{'Accuracy Test':<25} | {acc_rf * 100:>16.2f}% | {acc_cnn * 100:>16.2f}%")
    print(f"{'F1-Score (Macro)':<25} | {f1_rf:>18.4f} | {f1_cnn:>18.4f}")
    print(f"{'Precisión (Macro)':<25} | {prec_rf:>18.4f} | {prec_cnn:>18.4f}")
    print(f"{'Recall (Macro)':<25} | {rec_rf:>18.4f} | {rec_cnn:>18.4f}")
    print(f"{'Tiempo Entrenamiento':<25} | {t_rf_train:>16.2f} s | {t_cnn_train:>16.2f} s")
    print(f"{'Latencia Inferencia':<25} | {latencia_rf_ms:>15.3f} ms | {latencia_cnn_ms:>15.3f} ms")
    print("=" * 70)
    print(f"[OK] Archivos generados en '{DIR_RESULTADOS}':")
    print("  - matriz_confusion_rf.png")
    print("  - matriz_confusion_cnn.png")
    print("  - comparativa_metricas.png")
    print("  - reporte_comparativo.json")

if __name__ == "__main__":
    main()
