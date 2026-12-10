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
DATOS_NPZ = os.path.join(BASE_DIR, "datos_hibrido_preparados.npz")
DIR_MODELOS = os.path.join(BASE_DIR, "modelos")
DIR_RESULTADOS = os.path.join(BASE_DIR, "resultados")

os.makedirs(DIR_MODELOS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)


class SignLanguageLSTM(nn.Module):
    def __init__(self, input_size=42, hidden_size=64, num_layers=2, num_classes=11):
        super(SignLanguageLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out


def graficar_matriz_confusion(cm, clases, titulo, ruta_guardado, cmap_color="Blues"):
    plt.figure(figsize=(10, 8.5))
    plt.imshow(cm, interpolation='nearest', cmap=cmap_color)
    plt.title(titulo, fontsize=13, fontweight='bold', pad=12)
    plt.colorbar()
    tick_marks = np.arange(len(clases))
    plt.xticks(tick_marks, clases, rotation=40, ha='right', fontsize=10)
    plt.yticks(tick_marks, clases, fontsize=10)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > thresh else "black"
            plt.text(j, i, f"{val}", horizontalalignment="center",
                     verticalalignment="center", color=color, fontsize=10, fontweight='bold')

    plt.ylabel('Etiqueta Real (Ground Truth)', fontsize=11)
    plt.xlabel('Predicción del Modelo', fontsize=11)
    plt.tight_layout()
    plt.savefig(ruta_guardado, dpi=300)
    plt.close()


def graficar_comparativa_barras(acc_rf, f1_rf, rec_rf, t_train_rf, lat_inf_rf,
                                acc_rnn, f1_rnn, rec_rnn, t_train_rnn, lat_inf_rnn,
                                ruta_guardado):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    metricas = ['Accuracy (%)', 'F1-Score Macro (%)', 'Recall Macro (%)']
    rf_vals = [acc_rf * 100, f1_rf * 100, rec_rf * 100]
    rnn_vals = [acc_rnn * 100, f1_rnn * 100, rec_rnn * 100]
    x = np.arange(len(metricas))
    w = 0.34

    axes[0].bar(x - w/2, rf_vals, width=w, label='Random Forest', color='#2b5c8f', edgecolor='black')
    axes[0].bar(x + w/2, rnn_vals, width=w, label='RNN (LSTM)', color='#2ca02c', edgecolor='black')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metricas, fontsize=10, fontweight='bold')
    axes[0].set_ylim(0, 108)
    axes[0].set_title('Rendimiento Predictivo (11 Clases)', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(axis='y', linestyle='--', alpha=0.6)
    for i, (rv, rnn_v) in enumerate(zip(rf_vals, rnn_vals)):
        axes[0].text(i - w/2, rv + 2, f"{rv:.1f}%", ha='center', fontsize=9, fontweight='bold')
        axes[0].text(i + w/2, rnn_v + 2, f"{rnn_v:.1f}%", ha='center', fontsize=9, fontweight='bold')

    axes[1].bar(['Random Forest', 'RNN (LSTM)'], [t_train_rf, t_train_rnn], color=['#2b5c8f', '#2ca02c'], edgecolor='black', width=0.5)
    axes[1].set_ylabel('Segundos (s)', fontsize=11)
    axes[1].set_title('Tiempo de Entrenamiento', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', linestyle='--', alpha=0.6)
    for i, v in enumerate([t_train_rf, t_train_rnn]):
        axes[1].text(i, v + 0.05 * max(t_train_rf, t_train_rnn), f"{v:.2f} s", ha='center', fontsize=10, fontweight='bold')

    axes[2].bar(['Random Forest', 'RNN (LSTM)'], [lat_inf_rf, lat_inf_rnn], color=['#2b5c8f', '#2ca02c'], edgecolor='black', width=0.5)
    axes[2].set_ylabel('Milisegundos (ms / muestra)', fontsize=11)
    axes[2].set_title('Latencia de Inferencia', fontsize=12, fontweight='bold')
    axes[2].grid(axis='y', linestyle='--', alpha=0.6)
    for i, v in enumerate([lat_inf_rf, lat_inf_rnn]):
        axes[2].text(i, v + 0.05 * max(lat_inf_rf, lat_inf_rnn), f"{v:.3f} ms", ha='center', fontsize=10, fontweight='bold')

    plt.suptitle("Comparativa en Dataset Combinado (LSCh + ASL - 11 Clases): RF vs. RNN", fontsize=14, fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
    plt.close()


def graficar_recall_macro(rec_rf, rec_rnn, rep_rf, rep_rnn, clases, ruta_guardado):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={'width_ratios': [1, 2.6]})

    # Panel 1: Recall Macro Global
    modelos = ['Random Forest', 'RNN (LSTM)']
    vals = [rec_rf * 100, rec_rnn * 100]
    bars = axes[0].bar(modelos, vals, color=['#2b5c8f', '#2ca02c'], edgecolor='black', width=0.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel('Recall Macro (%)', fontsize=11, fontweight='bold')
    axes[0].set_title('Recall Macro Global (11 Clases)', fontsize=12, fontweight='bold')
    axes[0].grid(axis='y', linestyle='--', alpha=0.6)
    for bar, v in zip(bars, vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.2f}%",
                     ha='center', fontsize=11, fontweight='bold')

    # Panel 2: Recall por cada una de las 11 señas
    rec_clases_rf = [rep_rf[c]["recall"] * 100 for c in clases]
    rec_clases_rnn = [rep_rnn[c]["recall"] * 100 for c in clases]
    x = np.arange(len(clases))
    w = 0.36

    axes[1].bar(x - w/2, rec_clases_rf, width=w, label='Random Forest', color='#2b5c8f', edgecolor='black')
    axes[1].bar(x + w/2, rec_clases_rnn, width=w, label='RNN (LSTM)', color='#2ca02c', edgecolor='black')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(clases, rotation=32, ha='right', fontsize=10, fontweight='bold')
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel('Recall por Seña (%)', fontsize=11, fontweight='bold')
    axes[1].set_title('Desglose de Recall por Clase', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(axis='y', linestyle='--', alpha=0.6)

    plt.suptitle("Comparación de Recall Macro y por Clase: Random Forest vs. RNN (LSTM)", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    print("=" * 70)
    print(" COMPARACIÓN DATASET COMBINADO (11 CLASES): RANDOM FOREST VS RNN ")
    print("=" * 70)

    data = np.load(DATOS_NPZ)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    clases = [str(c) for c in data["clases"]]

    print(f"Clases ({len(clases)}): {clases}")
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")

    # =========================================================
    # 1. RANDOM FOREST
    # =========================================================
    print("\n>>> 1. ENTRENANDO RANDOM FOREST...")
    X_train_rf = X_train.reshape(len(X_train), -1)
    X_test_rf = X_test.reshape(len(X_test), -1)

    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    t0_rf = time.time()
    rf_model.fit(X_train_rf, y_train)
    t_rf_train = time.time() - t0_rf

    t0_rf_inf = time.time()
    y_pred_rf = rf_model.predict(X_test_rf)
    latencia_rf_ms = ((time.time() - t0_rf_inf) / len(X_test_rf)) * 1000.0

    acc_rf = accuracy_score(y_test, y_pred_rf)
    f1_rf = f1_score(y_test, y_pred_rf, average='macro')
    prec_rf = precision_score(y_test, y_pred_rf, average='macro', zero_division=0)
    rec_rf = recall_score(y_test, y_pred_rf, average='macro')
    cm_rf = confusion_matrix(y_test, y_pred_rf)

    print(f"  [OK] RF entrenado en {t_rf_train:.3f} s | Latencia: {latencia_rf_ms:.3f} ms")
    print(f"  [OK] Accuracy Test: {acc_rf*100:.2f}% | F1 Macro: {f1_rf:.4f}")

    joblib.dump(rf_model, os.path.join(DIR_MODELOS, "random_forest_hibrido.joblib"))

    # =========================================================
    # 2. RNN (LSTM)
    # =========================================================
    print("\n>>> 2. ENTRENANDO RNN (LSTM)...")
    X_train_rnn = torch.tensor(X_train, dtype=torch.float32)
    y_train_rnn = torch.tensor(y_train, dtype=torch.long)
    X_test_rnn = torch.tensor(X_test, dtype=torch.float32)

    train_dataset = TensorDataset(X_train_rnn, y_train_rnn)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    torch.manual_seed(42)
    rnn_model = SignLanguageLSTM(input_size=42, hidden_size=64, num_layers=2, num_classes=len(clases))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(rnn_model.parameters(), lr=0.003, weight_decay=1e-4)

    t0_rnn = time.time()
    epochs = 60
    rnn_model.train()
    for ep in range(1, epochs + 1):
        loss_total = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            salidas = rnn_model(bx)
            loss = criterion(salidas, by)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(bx)
        if ep % 15 == 0 or ep == epochs:
            print(f"  Época {ep:02d}/{epochs} - Loss: {loss_total / len(train_dataset):.4f}")

    t_rnn_train = time.time() - t0_rnn

    rnn_model.eval()
    t0_rnn_inf = time.time()
    with torch.no_grad():
        logits_rnn = rnn_model(X_test_rnn)
        preds_rnn = torch.argmax(logits_rnn, dim=1).numpy()
    latencia_rnn_ms = ((time.time() - t0_rnn_inf) / len(X_test_rnn)) * 1000.0

    acc_rnn = accuracy_score(y_test, preds_rnn)
    f1_rnn = f1_score(y_test, preds_rnn, average='macro')
    prec_rnn = precision_score(y_test, preds_rnn, average='macro', zero_division=0)
    rec_rnn = recall_score(y_test, preds_rnn, average='macro')
    cm_rnn = confusion_matrix(y_test, preds_rnn)

    print(f"  [OK] RNN entrenada en {t_rnn_train:.3f} s | Latencia: {latencia_rnn_ms:.3f} ms")
    print(f"  [OK] Accuracy Test: {acc_rnn*100:.2f}% | F1 Macro: {f1_rnn:.4f}")

    torch.save({
        "model_state_dict": rnn_model.state_dict(),
        "clases": clases,
        "input_size": 42,
        "hidden_size": 64,
        "num_layers": 2,
        "frames_por_secuencia": 10
    }, os.path.join(DIR_MODELOS, "modelo_rnn_lstm_hibrido.pth"))

    # =========================================================
    # 3. GRÁFICOS Y REPORTE
    # =========================================================
    graficar_matriz_confusion(
        cm_rf, clases,
        f"Matriz de Confusión - RF Prototipo 11 Clases (Acc: {acc_rf*100:.1f}%)",
        os.path.join(DIR_RESULTADOS, "matriz_confusion_rf_hibrido.png"),
        cmap_color="Blues"
    )
    graficar_matriz_confusion(
        cm_rnn, clases,
        f"Matriz de Confusión - RNN LSTM Prototipo 11 Clases (Acc: {acc_rnn*100:.1f}%)",
        os.path.join(DIR_RESULTADOS, "matriz_confusion_rnn_hibrido.png"),
        cmap_color="Greens"
    )
    rep_rf = classification_report(y_test, y_pred_rf, target_names=clases, output_dict=True, zero_division=0)
    rep_rnn = classification_report(y_test, preds_rnn, target_names=clases, output_dict=True, zero_division=0)

    graficar_comparativa_barras(
        acc_rf, f1_rf, rec_rf, t_rf_train, latencia_rf_ms,
        acc_rnn, f1_rnn, rec_rnn, t_rnn_train, latencia_rnn_ms,
        os.path.join(DIR_RESULTADOS, "comparativa_metricas_hibrido.png")
    )
    graficar_recall_macro(
        rec_rf, rec_rnn, rep_rf, rep_rnn, clases,
        os.path.join(DIR_RESULTADOS, "comparativa_recall_macro_hibrido.png")
    )

    reporte = {
        "dataset": "dataset_hibrido_lsch_asl",
        "clases": clases,
        "muestras_train": int(len(X_train)),
        "muestras_test": int(len(X_test)),
        "random_forest": {
            "accuracy": float(acc_rf),
            "f1_score_macro": float(f1_rf),
            "precision_macro": float(prec_rf),
            "recall_macro": float(rec_rf),
            "tiempo_entrenamiento_s": float(t_rf_train),
            "latencia_inferencia_ms": float(latencia_rf_ms),
            "classification_report": rep_rf
        },
        "rnn_lstm": {
            "accuracy": float(acc_rnn),
            "f1_score_macro": float(f1_rnn),
            "precision_macro": float(prec_rnn),
            "recall_macro": float(rec_rnn),
            "tiempo_entrenamiento_s": float(t_rnn_train),
            "latencia_inferencia_ms": float(latencia_rnn_ms),
            "classification_report": rep_rnn
        }
    }

    with open(os.path.join(DIR_RESULTADOS, "reporte_comparativo_hibrido.json"), "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(" RESULTADOS FINALES DATASET HÍBRIDO (11 CLASES): RF VS RNN ")
    print("=" * 70)
    print(f"{'Métrica':<25} | {'Random Forest':<18} | {'RNN (LSTM)':<18}")
    print("-" * 70)
    print(f"{'Accuracy Test':<25} | {acc_rf * 100:>16.2f}% | {acc_rnn * 100:>16.2f}%")
    print(f"{'F1-Score (Macro)':<25} | {f1_rf:>18.4f} | {f1_rnn:>18.4f}")
    print(f"{'Precisión (Macro)':<25} | {prec_rf:>18.4f} | {prec_rnn:>18.4f}")
    print(f"{'Recall (Macro)':<25} | {rec_rf:>18.4f} | {rec_rnn:>18.4f}")
    print(f"{'Tiempo Entrenamiento':<25} | {t_rf_train:>16.2f} s | {t_rnn_train:>16.2f} s")
    print(f"{'Latencia Inferencia':<25} | {latencia_rf_ms:>15.3f} ms | {latencia_rnn_ms:>15.3f} ms")
    print("=" * 70)


if __name__ == "__main__":
    main()
