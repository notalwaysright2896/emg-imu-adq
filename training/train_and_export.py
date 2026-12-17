"""
Pipeline de clasificación de gestos EMG+IMU — Arduino 33 BLE Sense
===================================================================
Features: 18 EMG + 54 IMU = 72 total — todos O(N), sin FFT, sin sort

NUEVO: Umbral de activación absoluto
  Durante el entrenamiento se calcula el umbral RMS absoluto (ADC counts)
  por sujeto y global. En el firmware, si RMS de la ventana < umbral,
  no se clasifica y no se envía ningún comando a la silla.
"""

import os
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Recordings are not included. Files are named <subject>_<gesture>.txt.
DATA_DIR = os.environ.get("EMG_DATA_DIR", "data")
SUBJECTS = [f'subject_{i:02d}' for i in range(1, 11)]   # anonymized
GESTURES = ['paro', 'GiroDerecha', 'GiroIzquierda', 'extension', 'flexion']
GESTURE_LABELS = ['paro', 'giro_derecha', 'giro_izquierda', 'extension', 'flexion']
EXCLUDE_FILES = set()

SVM_C, SVM_GAMMA = 100, 0.01
RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_RANDOM_STATE = 40, 15, 42

FS, WIN_SIZE, WIN_STEP = 2000, 768, 288
N_EMG, N_IMU = 3, 6

TRIM_PERCENTILE       = 25
ACTIVATION_PERCENTILE = 40

# Margen de seguridad para el umbral: multiplica el umbral calculado
# por este factor para evitar falsos positivos en el firmware.
# 0.8 = umbral 20% por debajo del minimo activo observado
THRESHOLD_SAFETY = 0.8

CORR_PAIRS = [(0,1), (0,2), (1,2), (3,4), (3,5), (4,5)]
CORR_NAMES = ['Ax-Ay', 'Ax-Az', 'Ay-Az', 'Gx-Gy', 'Gx-Gz', 'Gy-Gz']


# ── Filtros EMG ──────────────────────────────────────────────
def build_emg_filters(fs=FS):
    b_notch, a_notch = sp_signal.iirnotch(50, Q=30, fs=fs)
    b_bp, a_bp = sp_signal.butter(4, [30, 800], btype='bandpass', fs=fs)
    return (b_notch, a_notch), (b_bp, a_bp)

EMG_FILTERS = build_emg_filters()

def build_emg_sos(fs=FS):
    """Cascada SOS idéntica a la del firmware: notch + 4 etapas Butterworth."""
    b_n, a_n = sp_signal.iirnotch(50, Q=30, fs=fs)
    sos_notch = sp_signal.tf2sos(b_n, a_n)
    sos_bp    = sp_signal.butter(4, [30, 800], btype='bandpass', fs=fs, output='sos')
    return np.vstack([sos_notch, sos_bp])

EMG_SOS = build_emg_sos()

def apply_emg_filters(emg_raw, sos=EMG_SOS):
    out = np.zeros_like(emg_raw, dtype=float)
    for ch in range(N_EMG):
        out[:, ch] = sp_signal.sosfilt(sos, emg_raw[:, ch].astype(float))
    return out
def plot_multiclass_roc(y_true, y_score, class_names, title):

        y_bin = label_binarize(y_true,classes=np.arange(len(class_names)))

        plt.figure(figsize=(8,6))

        for i in range(len(class_names)):

            fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])

            roc_auc = auc(fpr, tpr)

            plt.plot(fpr,
                    tpr,
                    lw=2,
                    label=f"{class_names[i]} (AUC={roc_auc:.3f})")

        plt.plot([0,1],[0,1],'k--')

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(title)

        plt.legend(loc="lower right")

        plt.grid(True)

        plt.show()


# ── Recorte de reposo ────────────────────────────────────────
def trim_rest(emg, imu, percentile=TRIM_PERCENTILE):
    rms_blocks = []
    for i in range(0, len(emg) - WIN_SIZE, WIN_SIZE):
        w = emg[i:i+WIN_SIZE].astype(float)
        rms_blocks.append(np.max([np.sqrt(np.mean(w[:,ch]**2)) for ch in range(N_EMG)]))
    rms_blocks = np.array(rms_blocks)
    if len(rms_blocks) == 0:
        return emg, imu, 0, 0
    thr = np.percentile(rms_blocks, percentile)
    n_inicio = 0
    for r in rms_blocks:
        if r < thr: n_inicio += 1
        else: break
    n_fin = 0
    for r in reversed(rms_blocks):
        if r < thr: n_fin += 1
        else: break
    start_s = n_inicio * WIN_SIZE
    end_s   = len(emg) - n_fin * WIN_SIZE if n_fin > 0 else len(emg)
    return emg[start_s:end_s], imu[start_s:end_s], n_inicio, n_fin


# ── Features EMG (18) ────────────────────────────────────────
def extract_emg_features(window):
    feats = []
    for ch in range(N_EMG):
        sig = window[:, ch].astype(float)
        sig_std = np.std(sig)
        if sig_std > 1e-8:
            sig_norm = (sig - np.mean(sig)) / sig_std
        else:
            sig_norm = sig
        feats.append(np.mean(np.abs(sig_norm)))
        feats.append(np.std(sig_norm))
        feats.append(np.sqrt(np.mean(sig_norm**2)))
        feats.append(np.sum(np.abs(np.diff(sig_norm))))
        feats.append(float(np.max(sig_norm) - np.min(sig_norm)))
        feats.append(float(np.sum(np.diff(np.sign(sig_norm)) != 0)))
    return feats  # 18


# ── Features IMU (54) ────────────────────────────────────────
def extract_imu_features(window):
    feats = []
    imu = window.astype(float)
    t = np.arange(WIN_SIZE, dtype=float)
    mid = WIN_SIZE // 2
    N = float(WIN_SIZE)
    sum_t  = np.sum(t)
    sum_t2 = np.sum(t**2)
    denom_t = N * sum_t2 - sum_t**2

    # Base (30)
    for ch in range(N_IMU):
        sig = imu[:, ch]
        feats.append(np.mean(np.abs(sig)))
        feats.append(np.std(sig))
        feats.append(np.sqrt(np.mean(sig**2)))
        feats.append(np.sum(np.abs(np.diff(sig))))
    for ch in range(N_IMU):
        feats.append(float(np.mean(imu[:, ch])))

    # Extra por canal (18)
    for ch in range(N_IMU):
        sig = imu[:, ch]
        feats.append(float(np.max(sig) - np.min(sig)))  # Range
        if denom_t > 1e-8:
            slope = (N * np.sum(t * sig) - sum_t * np.sum(sig)) / denom_t
        else:
            slope = 0.0
        feats.append(float(slope))                       # Slope
        e1 = np.mean(sig[:mid]**2)
        e2 = np.mean(sig[mid:]**2)
        feats.append(float(e1 / (e2 + 1e-8)))           # Ratio_half

    # Correlaciones cruzadas (6)
    for i, j in CORR_PAIRS:
        xi = imu[:, i] - np.mean(imu[:, i])
        xj = imu[:, j] - np.mean(imu[:, j])
        denom = np.std(xi) * np.std(xj)
        corr = float(np.mean(xi * xj) / denom) if denom > 1e-8 else 0.0
        feats.append(corr)

    return feats  # 54


def extract_features(emg_win, imu_win):
    return extract_emg_features(emg_win) + extract_imu_features(imu_win)  # 72


# ── Carga ────────────────────────────────────────────────────
def load_file(path):
    emg_rows, imu_rows = [], []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            parts = line.split(',')
            if len(parts) >= 10:
                try:
                    emg_rows.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    imu_rows.append([float(x) for x in parts[4:10]])
                except ValueError: continue
    if not emg_rows:
        return None, None
    return np.array(emg_rows), np.array(imu_rows)


def load_all_subjects(data_dir, subjects, gestures, exclude=EXCLUDE_FILES):
    """
    Carga todos los sujetos y además calcula el umbral de activación
    absoluto por sujeto (en ADC counts, sobre la señal filtrada).

    El umbral se define como:
      min_rms_activo × THRESHOLD_SAFETY

    donde min_rms_activo es el RMS mínimo de las ventanas que pasaron
    el filtro de activación p40. Representa el gesto más débil
    que el sujeto produjo — el firmware ignorará cualquier cosa por debajo.
    """
    X_list, y_list, subj_list, seg_list = [], [], [], []
    found_subjs = []
    seg_id = 0

    # Umbral por sujeto: guardamos el min RMS activo de cada sujeto
    subj_thresholds = {}

    for s_idx, subj in enumerate(subjects):
        found_any = False
        subj_active_rms = []  # RMS de todas las ventanas activas del sujeto

        for g_idx, gesture in enumerate(gestures):
            fname = f"{subj}_{gesture}.txt"
            if fname in exclude:
                continue
            path = os.path.join(data_dir, fname)
            if not os.path.isfile(path):
                print(f"  [WARN] No encontrado: {fname}")
                continue
            emg_raw, imu_raw = load_file(path)
            if emg_raw is None or len(emg_raw) < WIN_SIZE:
                continue

            emg_filt = apply_emg_filters(emg_raw)
            emg_filt, imu_raw, n_ini, n_fin = trim_rest(emg_filt, imu_raw)
            if len(emg_filt) < WIN_SIZE:
                continue

            rms_wins = []
            start = 0
            while start + WIN_SIZE <= len(emg_filt):
                w = emg_filt[start:start+WIN_SIZE]
                rms_wins.append(np.max([np.sqrt(np.mean(w[:,ch]**2))
                                        for ch in range(N_EMG)]))
                start += WIN_STEP
            rms_wins = np.array(rms_wins)
            thr_act = np.percentile(rms_wins, ACTIVATION_PERCENTILE)

            n_total, n_activas = 0, 0
            start = 0
            while start + WIN_SIZE <= len(emg_filt):
                if rms_wins[n_total] >= thr_act:
                    X_list.append(extract_features(emg_filt[start:start+WIN_SIZE],
                                                   imu_raw[start:start+WIN_SIZE]))
                    y_list.append(g_idx)
                    subj_list.append(s_idx)
                    seg_list.append(seg_id)
                    subj_active_rms.append(rms_wins[n_total])
                    n_activas += 1
                start += WIN_STEP
                n_total += 1

            seg_id += 1
            found_any = True
            trim_info = f"[-{n_ini}/+{n_fin}]" if (n_ini + n_fin) > 0 else ""
            print(f"  {subj:10} / {gesture:16} -> {n_activas:4d} ventanas  {trim_info}")

        if found_any:
            found_subjs.append(subj)
            # Umbral = mínimo RMS activo × factor de seguridad
            if subj_active_rms:
                min_rms = np.min(subj_active_rms)
                subj_thresholds[subj] = {
                    'min_rms_activo': float(min_rms),
                    'umbral_firmware': float(min_rms * THRESHOLD_SAFETY),
                    'p10_rms_activo': float(np.percentile(subj_active_rms, 10)),
                    'p25_rms_activo': float(np.percentile(subj_active_rms, 25)),
                    'media_rms_activo': float(np.mean(subj_active_rms)),
                }

    return (np.array(X_list), np.array(y_list),
            np.array(subj_list), np.array(seg_list),
            found_subjs, subj_thresholds)


# ── CV por segmento ──────────────────────────────────────────
def eval_cv_segment(X, y, seg_ids, model_fn, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    scores, yt, yp = [], [], []
    for tr, te in gkf.split(X, y, groups=seg_ids):
        sc = StandardScaler()
        clf = model_fn()
        clf.fit(sc.fit_transform(X[tr]), y[tr])
        preds = clf.predict(sc.transform(X[te]))
        scores.append(np.mean(preds == y[te]))
        yt.extend(y[te]); yp.extend(preds)
    return np.array(scores), np.array(yt), np.array(yp)


# ── LOSO ─────────────────────────────────────────────────────
def eval_loso(X, y, subj_ids, subj_names, model_fn):
    unique_subjs = np.unique(subj_ids)
    y_prob = []
    scores, yt, yp = [], [], []
    for test_s in unique_subjs:
        mask_train = subj_ids != test_s
        mask_test  = subj_ids == test_s
        X_train, y_train = X[mask_train], y[mask_train]
        X_test,  y_test  = X[mask_test],  y[mask_test]
        sc = StandardScaler()
        X_train_s = sc.fit_transform(X_train)
        X_test_s  = sc.transform(X_test)
        clf = model_fn()
        clf.fit(X_train_s, y_train)
        preds = clf.predict(X_test_s)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_test_s)
        else:
            probs = clf.decision_function(X_test_s)

        y_prob.extend(probs)
        score = np.mean(preds == y_test)
        scores.append(score)
        yt.extend(y_test); yp.extend(preds)
        name = subj_names[test_s] if test_s < len(subj_names) else str(test_s)
        print(f"    Test {name:10}: {score*100:.2f}%")
    return np.array(scores), np.array(yt), np.array(yp), np.array(y_prob)


# ── Resultados ───────────────────────────────────────────────
def print_results(title, scores_cv, yt_cv, yp_cv, scores_loso, yt_loso, yp_loso, labels):
    print(f"\n{'='*62}\n  {title}\n{'='*62}")
    print(f"\n  CV  por segmento : {np.mean(scores_cv)*100:.2f}% +- {np.std(scores_cv)*100:.2f}%")
    print(f"  LOSO             : {np.mean(scores_loso)*100:.2f}% +- {np.std(scores_loso)*100:.2f}%")
    print(f"\n  Reporte LOSO por gesto:")
    print(classification_report(yt_loso, yp_loso, target_names=labels,
                                 digits=3, zero_division=0))
    print(f"  Matriz de confusion LOSO:")
    cm = confusion_matrix(yt_loso, yp_loso)
    header = "".join([f"{g[:7]:>9}" for g in labels])
    print(f"  {'':15}{header}")
    for i, g in enumerate(labels):
        row = "".join([f"{cm[i,j]:>9}" for j in range(len(labels))])
        pct = cm[i,i]/cm[i].sum()*100 if cm[i].sum() > 0 else 0
        print(f"  {g[:15]:15}{row}   ({pct:.1f}%)")


# ── Reporte de umbrales ───────────────────────────────────────
def print_thresholds(subj_thresholds, found_subjs):
    print(f"\n{'='*62}")
    print("  UMBRALES DE ACTIVACION (ADC counts, señal filtrada)")
    print(f"{'='*62}")
    print(f"\n  Factor de seguridad: {THRESHOLD_SAFETY} "
          f"(umbral = min_rms_activo × {THRESHOLD_SAFETY})\n")
    print(f"  {'Sujeto':<10} {'Min RMS':>10} {'P10 RMS':>10} "
          f"{'P25 RMS':>10} {'Media':>10} {'UMBRAL FW':>12}")
    print(f"  {'-'*62}")

    all_umbrales = []
    for subj in found_subjs:
        if subj not in subj_thresholds: continue
        t = subj_thresholds[subj]
        print(f"  {subj:<10} {t['min_rms_activo']:>10.2f} "
              f"{t['p10_rms_activo']:>10.2f} "
              f"{t['p25_rms_activo']:>10.2f} "
              f"{t['media_rms_activo']:>10.2f} "
              f"{t['umbral_firmware']:>12.2f}")
        all_umbrales.append(t['umbral_firmware'])

    if all_umbrales:
        umbral_global = np.min(all_umbrales)
        umbral_conservador = np.percentile(all_umbrales, 25)
        print(f"\n  Umbral global (min de todos):    {umbral_global:.2f} ADC")
        print(f"  Umbral conservador (p25):        {umbral_conservador:.2f} ADC")
        print(f"\n  En el firmware usar:")
        print(f"    #define RMS_THRESHOLD_GLOBAL  {umbral_global:.1f}f  // ningún usuario se pierde")
        print(f"    #define RMS_THRESHOLD_P25     {umbral_conservador:.1f}f  // más restrictivo")
        print(f"\n  Logica en el micro:")
        print(f"    float rms = calcular_rms_ventana(emg_buf);")
        print(f"    if (rms < RMS_THRESHOLD_GLOBAL) return;  // ignorar, no clasificar")
        print(f"    int gesto = rf_predict(features);")
        print(f"    enviar_comando_silla(gesto);")

    print(f"\n  Nota: estos umbrales son sobre la señal filtrada (post-notch + bandpass).")
    print(f"  En el firmware aplicar el mismo filtro IIR antes de calcular el RMS.")


# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*62)
    print("  EMG+IMU — 72 features O(N) + umbral de activacion")
    print("  EMG: 18 (norm) | IMU: 54 (base+range+slope+ratio+corr)")
    print(f"  Recorte: p{TRIM_PERCENTILE} | Activacion: p{ACTIVATION_PERCENTILE}")
    print("="*62)

    print(f"\nCargando datos desde: {os.path.abspath(DATA_DIR)}\n")
    X, y, subj_ids, seg_ids, found_subjs, subj_thresholds = load_all_subjects(
        DATA_DIR, SUBJECTS, GESTURES)

    if len(X) == 0:
        print("\n[ERROR] No se encontraron datos.")
        exit(1)

    n_subj = len(np.unique(subj_ids))
    print(f"\nResumen: {len(X)} ventanas | {n_subj} sujetos | "
          f"{len(GESTURES)} gestos | {X.shape[1]} features")

    # Reporte de umbrales
    print_thresholds(subj_thresholds, found_subjs)

    make_svm = lambda: SVC(
    C=SVM_C,
    gamma=SVM_GAMMA,
    kernel='rbf',
    probability=True
    )
    make_rf  = lambda: RandomForestClassifier(n_estimators=RF_N_ESTIMATORS,
                                              max_depth=RF_MAX_DEPTH,
                                              random_state=RF_RANDOM_STATE,
                                              n_jobs=-1)

    print(f"\n{'─'*62}\n  Entrenando SVM  (C={SVM_C}, gamma={SVM_GAMMA})\n{'─'*62}")
    scv, ytcv, ypcv = eval_cv_segment(X, y, seg_ids, make_svm)
    print("\n  LOSO por sujeto:")
    sl, ytl, ypl, yprob = eval_loso(X, y, subj_ids, found_subjs, make_svm)
    plot_multiclass_roc(
    ytl,
    yprob,
    GESTURE_LABELS,
    "ROC - SVM"
    )
    print_results("SVM RBF — Resultados", scv, ytcv, ypcv, sl, ytl, ypl, GESTURE_LABELS)

    print(f"\n{'─'*62}\n  Entrenando RF  (n={RF_N_ESTIMATORS}, depth={RF_MAX_DEPTH})\n{'─'*62}")
    scv_rf, ytcv_rf, ypcv_rf = eval_cv_segment(X, y, seg_ids, make_rf)
    print("\n  LOSO por sujeto:")
    sl_rf, ytl_rf, ypl_rf, yprob_rf = eval_loso(X, y, subj_ids, found_subjs, make_rf)
    plot_multiclass_roc(
    ytl_rf,
    yprob_rf,
    GESTURE_LABELS,
    "ROC - Random Forest"
)
    print_results("Random Forest — Resultados", scv_rf, ytcv_rf, ypcv_rf,
                  sl_rf, ytl_rf, ypl_rf, GESTURE_LABELS)

    print(f"\n{'='*62}\n  COMPARATIVA FINAL\n{'='*62}")
    print(f"\n  {'Modelo':32} | {'CV%':>8} | {'LOSO%':>8}")
    print(f"  {'-'*32}-+-{'-'*8}-+-{'-'*8}")
    print(f"  {'SVM RBF (C=100, g=0.01)':32} | {np.mean(scv)*100:>7.2f}% | {np.mean(sl)*100:>7.2f}%")
    print(f"  {'Random Forest (40 arb, d=15)':32} | {np.mean(scv_rf)*100:>7.2f}% | {np.mean(sl_rf)*100:>7.2f}%")
    winner = "Random Forest" if np.mean(sl_rf) >= np.mean(sl) else "SVM"
    print(f"\n  -> Ganador por LOSO: {winner}")
    print(f"\n  Ref. 72 feat (O(N)):          RF=84.38%  SVM=80.50%")
    print(f"  Ref. 48 feat (norm):           RF=82.47%  SVM=81.58%\n")

    # ── Exportador RF + Scaler a C ───────────────────────────────
    from sklearn.tree import _tree

    def export_rf_to_c(rf, scaler, n_features, n_classes, gesture_labels,
                       h_path="rf_model.h", c_path="rf_model.c"):

        n_trees = len(rf.estimators_)
        mean  = scaler.mean_
        scale = scaler.scale_

        # ── rf_model.h ──────────────────────────────────────────
        with open(h_path, "w") as f:
            f.write("#pragma once\n")
            f.write("#include <stdint.h>\n\n")
            f.write(f"#define RF_N_TREES     {n_trees}\n")
            f.write(f"#define RF_N_FEATURES  {n_features}\n")
            f.write(f"#define RF_N_CLASSES   {n_classes}\n\n")
            f.write("typedef struct {\n")
            f.write("    int16_t  left;        // indice hijo izq (-1 = hoja)\n")
            f.write("    int16_t  right;       // indice hijo der\n")
            f.write("    uint8_t  feature;     // feature index\n")
            f.write("    float    threshold;\n")
            f.write("    uint8_t  class_label; // solo valido en hojas\n")
            f.write("} RFNode;\n\n")
            f.write("extern const float  RF_SCALER_MEAN[RF_N_FEATURES];\n")
            f.write("extern const float  RF_SCALER_SCALE[RF_N_FEATURES];\n")
            f.write("extern const RFNode* RF_TREES[RF_N_TREES];\n")
            f.write("extern const int16_t RF_TREE_SIZES[RF_N_TREES];\n\n")
            f.write("int rf_predict(const float *x);\n")

        # ── rf_model.c ──────────────────────────────────────────
        with open(c_path, "w") as f:
            f.write('#include "rf_model.h"\n\n')

            # Scaler
            f.write("const float RF_SCALER_MEAN[RF_N_FEATURES] = {\n    ")
            f.write(", ".join(f"{v:.8f}f" for v in mean))
            f.write("\n};\n\n")

            f.write("const float RF_SCALER_SCALE[RF_N_FEATURES] = {\n    ")
            f.write(", ".join(f"{v:.8f}f" for v in scale))
            f.write("\n};\n\n")

            # Arboles
            tree_names = []
            for t_idx, estimator in enumerate(rf.estimators_):
                tree = estimator.tree_
                name = f"tree_{t_idx}_nodes"
                tree_names.append(name)
                n_nodes = tree.node_count

                f.write(f"static const RFNode {name}[{n_nodes}] = {{\n")
                for i in range(n_nodes):
                    left  = tree.children_left[i]
                    right = tree.children_right[i]
                    is_leaf = (left == _tree.TREE_LEAF)
                    feat  = tree.feature[i] if not is_leaf else 0
                    thr   = tree.threshold[i] if not is_leaf else 0.0
                    cls   = int(np.argmax(tree.value[i])) if is_leaf else 0
                    f.write(f"    {{{left}, {right}, {feat}, {thr:.8f}f, {cls}}},\n")
                f.write("};\n\n")

            # Array de punteros
            f.write(f"const RFNode* RF_TREES[RF_N_TREES] = {{\n    ")
            f.write(", ".join(tree_names))
            f.write("\n};\n\n")

            f.write(f"const int16_t RF_TREE_SIZES[RF_N_TREES] = {{\n    ")
            f.write(", ".join(str(e.tree_.node_count) for e in rf.estimators_))
            f.write("\n};\n\n")

            # Funcion predict
            f.write("int rf_predict(const float *x) {\n")
            f.write("    float xs[RF_N_FEATURES];\n")
            f.write("    for (int i = 0; i < RF_N_FEATURES; i++)\n")
            f.write("        xs[i] = (x[i] - RF_SCALER_MEAN[i]) / RF_SCALER_SCALE[i];\n\n")
            f.write("    int votes[RF_N_CLASSES] = {0};\n")
            f.write("    for (int t = 0; t < RF_N_TREES; t++) {\n")
            f.write("        const RFNode *nodes = RF_TREES[t];\n")
            f.write("        int idx = 0;\n")
            f.write("        while (nodes[idx].left != -1) {\n")
            f.write("            if (xs[nodes[idx].feature] <= nodes[idx].threshold)\n")
            f.write("                idx = nodes[idx].left;\n")
            f.write("            else\n")
            f.write("                idx = nodes[idx].right;\n")
            f.write("        }\n")
            f.write("        votes[nodes[idx].class_label]++;\n")
            f.write("    }\n")
            f.write("    int best = 0;\n")
            f.write("    for (int c = 1; c < RF_N_CLASSES; c++)\n")
            f.write("        if (votes[c] > votes[best]) best = c;\n")
            f.write("    return best;\n")
            f.write("}\n")

        print(f"\n  Exportado: {h_path}  {c_path}")
        print(f"  Scaler: mean[{n_features}], scale[{n_features}]")
        print(f"  Nodos totales: {sum(e.tree_.node_count for e in rf.estimators_)}")


    # Agrega esto al final del bloque __main__, después de entrenar RF:
    # Entrenar modelo final sobre todos los datos
    sc_final = StandardScaler()
    X_scaled = sc_final.fit_transform(X)
    rf_final = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS,
                                       max_depth=RF_MAX_DEPTH,
                                       random_state=RF_RANDOM_STATE,
                                       n_jobs=-1)
    rf_final.fit(X_scaled, y)
    export_rf_to_c(rf_final, sc_final, X.shape[1], len(GESTURES),
                   GESTURE_LABELS, "rf_model.h", "rf_model.c")
    
    
    from sklearn.metrics import roc_auc_score

y_bin = label_binarize(
    ytl,
    classes=np.arange(len(GESTURE_LABELS))
)

auc_macro = roc_auc_score(
    y_bin,
    yprob,
    average='macro',
    multi_class='ovr'
)

print(f"AUC macro = {auc_macro:.4f}")

auc_macro_rf = roc_auc_score(
    label_binarize(ytl_rf,
                   classes=np.arange(len(GESTURE_LABELS))),
    yprob_rf,
    average='macro',
    multi_class='ovr'
)

print(f"AUC macro RF = {auc_macro_rf:.4f}")