import pandas as pd
import numpy as np
import warnings
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM
from pyod.models.cblof import CBLOF

# ==============================================================================
# GPU ACCELERATION (NVIDIA RAPIDS cuML + CuPy)
# Проверено на RTX 3090 + cuML 25.10 + CuPy 13.6.0
#
# ЧТО УСКОРЯЕТСЯ НА GPU:
#   1. StandardScaler     -> cuml.preprocessing.StandardScaler  (БЫСТРО на больших матрицах)
#   2. KMeans (для CBLOF) -> cuml.cluster.KMeans                (БЫСТРО: 10-50x vs CPU)
#
# ЧТО ОСТАЁТСЯ НА CPU (нет GPU-аналогов в cuML):
#   1. EllipticEnvelope (EC)    -> sklearn только
#   2. OneClassSVM (OC-SVM)     -> sklearn только (cuml.svm не имеет OneClassSVM)
#   3. numba @cuda.jit          -> не работает из-за версии nvJitLink; используем @njit
# ==============================================================================
try:
    import cupy as cp
    from cuml.preprocessing import StandardScaler as cu_StandardScaler
    from cuml.cluster import KMeans as cu_KMeans
    GPU_AVAILABLE = True
    print("🚀 [Trainer] GPU ENABLED: cuML StandardScaler + KMeans on RTX 3090")
except ImportError:
    GPU_AVAILABLE = False
    print("⚠️  [Trainer] cuML not found. Running in CPU mode (scikit-learn).")

warnings.filterwarnings('ignore')


# ==============================================================================
# ВСПОМОГАТЕЛЬНАЯ ФУНКЦИЯ: Кастомный GPU-ускоренный CBLOF
# ==============================================================================
def _build_gpu_cblof_scores(X_np: np.ndarray, n_clusters=8) -> np.ndarray:
    """
    Вручную реализуем логику CBLOF (Cluster-Based LOF), 
    используя GPU-ускоренный KMeans от cuML.
    
    Алгоритм:
    1. Запускаем cuML KMeans на GPU — он назначает каждую точку в кластер.
    2. Разделяем кластеры на "большие" (dense, нормальные) и "малые" (sparse, аномальные).
    3. Для каждой точки вычисляем CBLOF-score: дистанция до центра ближайшего
       "большого" кластера, нормированная на размер этого кластера.
    4. Точки с высоким CBLOF-score = аномалии (далеко от нормального поведения).
    
    Возвращает: numpy массив скоров (Anomaly Score), где больше = аномальнее.
    """
    # Переносим данные на GPU (CuPy)
    X_gpu = cp.array(X_np.astype('float32'))
    
    # Кластеризуем KMeans на GPU (lightning fast!)
    km = cu_KMeans(n_clusters=n_clusters, random_state=42)
    km.fit(X_gpu)
    
    # Лейблы и центры кластеров
    labels   = cp.asnumpy(km.labels_)         # cluster id для каждой точки
    centers  = cp.asnumpy(km.cluster_centers_) # координаты центров
    
    # Считаем размер каждого кластера (сколько точек в нём)
    cluster_sizes = np.bincount(labels, minlength=n_clusters)
    
    # Граница "большого" кластера: кластеры с размером >= 10% от среднего
    size_threshold = np.percentile(cluster_sizes, 50)  # медиана
    large_clusters = np.where(cluster_sizes >= size_threshold)[0]
    
    # Если все кластеры маленькие (редкий случай), считаем все большими
    if len(large_clusters) == 0:
        large_clusters = np.arange(n_clusters)
    
    # Для каждой точки находим минимальное расстояние до "большого" центра кластера
    # (нормированное на размер кластера, как в оригинальном CBLOF)
    scores = np.zeros(len(X_np))
    for i, (x, lbl) in enumerate(zip(X_np, labels)):
        # Если точка уже в большом кластере — её CBLOF = dist_to_own_center * own_size
        if lbl in large_clusters:
            dist = np.linalg.norm(x - centers[lbl])
            scores[i] = dist * cluster_sizes[lbl]
        else:
            # Если в маленьком кластере — ищем ближайший большой и считаем дистанцию
            min_dist = np.inf
            for lc in large_clusters:
                d = np.linalg.norm(x - centers[lc])
                if d < min_dist:
                    min_dist = d
            scores[i] = min_dist * cluster_sizes[lbl]  # маленький кластер * дистанция
    
    return scores


# ==============================================================================
# ОСНОВНОЙ КЛАСС ТРЕНЕРА
# ==============================================================================
class OutlierModelTrainer:
    """
    Оркестратор обучения трёх Unsupervised Outlier Detection моделей:
    EC, OC-SVM, CBLOF - по статье Letteri et al. (2025).
    
    GPU ускоряет: масштабирование (StandardScaler) и кластеризацию (KMeans для CBLOF).
    """
    def __init__(self, df_features: pd.DataFrame, train_end_date: str = '2026-01-20 23:59:59'):
        """
        Аргументы:
            df_features: Датафрейм фичей (индекс — datetime, шаг 30s).
            train_end_date: Дата/время конца Train-сегмента (включительно).
        """
        self.df = df_features.copy()
        self.train_end = pd.to_datetime(train_end_date, utc=True)
        self.X_train = None
        self.X_test  = None
        self.models = {}
        self.thresholds_tau = {}
        # Выбираем скейлер: GPU если доступен, иначе CPU
        self.scaler = cu_StandardScaler() if GPU_AVAILABLE else __import__('sklearn.preprocessing', fromlist=['StandardScaler']).StandardScaler()

    def prepare_data(self):
        """
        Train/Test сплит и нормализация признаков.
        GPU используется для StandardScaler: быстрее на больших матрицах (100k+ строк).
        Скейлер обучается ТОЛЬКО на Train чтобы не было look-ahead bias.
        """
        print(f"🔄 Сплит Train/Test (граница: {self.train_end})...")
        
        df_train = self.df[self.df.index <= self.train_end]
        df_test  = self.df[self.df.index > self.train_end]
        
        label_cols  = ['close', 'momentum', 'future_return', 'reversion_pnl', 'profitable_reversion']
        feature_cols = [c for c in self.df.columns if c not in label_cols]
        
        print(f"Признаков: {len(feature_cols)}, Train: {len(df_train)} строк, Test: {len(df_test)} строк.")
        
        if GPU_AVAILABLE:
            # Данные на GPU (cupy массив float32 — cuML требует float32)
            X_train_gpu = cp.array(df_train[feature_cols].values.astype('float32'))
            X_test_gpu  = cp.array(df_test[feature_cols].values.astype('float32'))
            # Скейлинг на GPU
            self.scaler.fit(X_train_gpu)
            X_train_scaled = cp.asnumpy(self.scaler.transform(X_train_gpu))
            X_test_scaled  = cp.asnumpy(self.scaler.transform(X_test_gpu))
        else:
            self.scaler.fit(df_train[feature_cols])
            X_train_scaled = self.scaler.transform(df_train[feature_cols])
            X_test_scaled  = self.scaler.transform(df_test[feature_cols])
        
        # Конвертируем обратно в DataFrame с временными индексами (нужно для сигналов)
        self.X_train = pd.DataFrame(X_train_scaled, index=df_train.index, columns=feature_cols)
        self.X_test  = pd.DataFrame(X_test_scaled,  index=df_test.index,  columns=feature_cols)
        print("✅ Данные готовы." + (" [GPU scaled]" if GPU_AVAILABLE else " [CPU scaled]"))

    def _calc_tau(self, scores: np.ndarray, model_name: str, p=95):
        """Вычисляет и сохраняет порог tau (95-й перцентиль скоров на Train)."""
        tau = np.percentile(scores, p)
        self.thresholds_tau[model_name] = tau
        print(f"   tau[{model_name}] = {tau:.4f} (p{p})")
        return tau

    def train_empirical_covariance(self):
        """
        Empirical Covariance (EllipticEnvelope) — лучший по PnL в статье (6.7%).
        Работает на CPU (sklearn). Нет GPU-эквивалента в cuML.
        Строит эллипс нормальных данных в n-мерном пространстве фичей.
        """
        print("\n[EC] Обучение Empirical Covariance (CPU)...")
        ec = EllipticEnvelope(contamination=0.05, random_state=42)
        ec.fit(self.X_train)
        scores = -ec.score_samples(self.X_train)
        self._calc_tau(scores, 'EC')
        self.models['EC'] = ec

    def train_oc_svm(self):
        """
        One-Class SVM (RBF kernel) — лучший PnL/сделка по статье.
        Работает на CPU (sklearn). cuML не поддерживает OneClassSVM.
        Создаёт нелинейную гиперсферу вокруг нормальных данных.
        """
        print("\n[SVM] Обучение One-Class SVM (CPU, cuML не поддерживает OneClass)...")
        svm = OneClassSVM(nu=0.05, kernel='rbf', gamma='scale')
        svm.fit(self.X_train)
        scores = -svm.score_samples(self.X_train)
        self._calc_tau(scores, 'SVM')
        self.models['SVM'] = svm

    def train_cblof(self):
        """
        CBLOF — Clustering-Based Local Outlier Factor.
        Если GPU доступен: ИСПОЛЬЗУЕМ cuML KMeans на GPU (БЫСТРО!).
        Если нет GPU: использует PyOD CBLOF (sklearn KMeans внутри).
        """
        if GPU_AVAILABLE:
            print("\n[CBLOF] GPU KMeans (cuML) — кастомный CBLOF на GPU...")
            scores = _build_gpu_cblof_scores(self.X_train.values, n_clusters=8)
            self._calc_tau(scores, 'CBLOF')
            # Сохраняем модель: нам нужны только центры кластеров для инференса
            X_gpu = cp.array(self.X_train.values.astype('float32'))
            km = cu_KMeans(n_clusters=8, random_state=42)
            km.fit(X_gpu)
            self.models['CBLOF'] = ('gpu_cblof', km)
        else:
            print("\n[CBLOF] Обучение PyOD CBLOF (CPU)...")
            cblof = CBLOF(n_clusters=8, contamination=0.05, random_state=42)
            cblof.fit(self.X_train)
            scores = cblof.decision_scores_
            self._calc_tau(scores, 'CBLOF')
            self.models['CBLOF'] = ('cpu_cblof', cblof)

    def predict_anomalies(self, X_live: pd.DataFrame) -> pd.DataFrame:
        """
        Инференс: выдаёт бинарные сигналы (1 = аномалия) по всем моделям.
        Скоры сравниваются с порогом tau, зафиксированным на Train.
        """
        signals = pd.DataFrame(index=X_live.index)
        
        if 'EC' in self.models:
            s = -self.models['EC'].score_samples(X_live)
            signals['EC_signal'] = (s > self.thresholds_tau['EC']).astype(int)
            
        if 'SVM' in self.models:
            s = -self.models['SVM'].score_samples(X_live)
            signals['SVM_signal'] = (s > self.thresholds_tau['SVM']).astype(int)
            
        if 'CBLOF' in self.models:
            mode, model = self.models['CBLOF']
            if mode == 'gpu_cblof':
                # GPU путь: кастомный CBLOF через cuML KMeans
                s = _build_gpu_cblof_scores(X_live.values, n_clusters=8)
            else:
                # CPU путь: PyOD CBLOF
                s = model.decision_function(X_live)
            signals['CBLOF_signal'] = (s > self.thresholds_tau['CBLOF']).astype(int)
            
        print(f"\n[Predict] Аномалий найдено:\n{signals.sum()}")
        return signals


if __name__ == "__main__":    
    print("=== Model Trainer Self-Test (synthetic data) ===")
    dates = pd.date_range(start='2026-01-18', end='2026-01-22', freq='30s', tz='UTC')
    df = pd.DataFrame(np.random.randn(len(dates), 10), index=dates, columns=[f"f{i}" for i in range(10)])
    # Вставляем жёсткие аномалии (2%)
    idx = np.random.choice(len(df), size=int(len(df)*0.02), replace=False)
    df.iloc[idx] *= 15

    trainer = OutlierModelTrainer(df, train_end_date='2026-01-20 23:59:59')
    trainer.prepare_data()
    trainer.train_empirical_covariance()
    trainer.train_oc_svm()
    trainer.train_cblof()
    
    sigs = trainer.predict_anomalies(trainer.X_test)
    print("\nSample signals:")
    print(sigs.head(10))
