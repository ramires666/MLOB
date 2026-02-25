import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import warnings

# Sklearn и PyOD для алгоритмов обнаружения аномалий
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM
from pyod.models.cblof import CBLOF

warnings.filterwarnings('ignore')

# ==============================================================================
# МОДУЛЬ ОБУЧЕНИЯ ML МОДЕЛЕЙ (UNSUPERVISED OUTLIER DETECTION)
# ==============================================================================
# Цель: Найти аномальные состояния Limit Order Book (LOB) без предварительной 
# разметки. Модель сама изучает "нормальный" профиль стакана и сделок на
# Train-сегменте, и затем флагает аномалии (Outliers) на Test-сегменте.
#
# Топ-3 модели из статьи Letteri et al. (2025):
# 1. Empirical Covariance (EC)
# 2. One-Class SVM (OC-SVM)
# 3. Clustering-Based Local Outlier Factor (CBLOF)
# ==============================================================================

class OutlierModelTrainer:
    """
    Класс-оркестратор для подготовки признаков, разделения на Train/Test 
    и обучения моделей поиска аномалий.
    """
    def __init__(self, df_features: pd.DataFrame, train_end_date: str = '2026-01-20 23:59:59'):
        """
        Инициализация с загруженным датафреймом признаков.
        
        Аргументы:
            df_features: Входной DataFrame после feature_builder. (Индекс: Datetime).
            train_end_date: Дата и время окончания тренировочной выборки.
                            Все, что <= этой даты пойдет в Train.
                            Все, что > пойдет в Validation/Test (Live Simulation).
        """
        self.df = df_features.copy()
        
        # Переводим строку даты отсечения в UTC datetime для сравнения с индексом
        self.train_end = pd.to_datetime(train_end_date, utc=True)
        
        # Переменные-контейнеры для данных
        self.X_train = None
        self.X_test = None
        
        # Объект для масштабирования (Скалирования) фичей. Обязателен для SVM и дистанций.
        self.scaler = StandardScaler()
        
        # Словарь для хранения обученных моделей
        self.models = {}
        
        # Словарь для хранения динамических порогов (Tau) 
        # рассчитанных по 95-му перцентилю स्कोरов на Train.
        self.thresholds_tau = {}
        
    def prepare_data(self):
        """
        Разделяет сырые данные на Train (Обучение) и Test (Тест) на основе даты, 
        и применяет Стандартизацию (Z-score normalization).
        
        КРИТИЧЕСКОЕ ПРАВИЛО ML:
        Скейлер всегда должен обучаться (fit) ТОЛЬКО на Train выборке. 
        Затем он применяется (transform) и к Train, и к Test.
        Это предотвращает утечку заглядывания в будущее (Look-ahead bias) 
        в статистике (среднее и дисперсия).
        """
        print(f"🔄 Сплит датасета (Граница Train/Test: {self.train_end})...")
        
        # Разделяем по времени
        df_train = self.df[self.df.index <= self.train_end].copy()
        df_test  = self.df[self.df.index > self.train_end].copy()
        
        # Исключаем колонки, которые не являются признаками (labels из labeler и т.д., если они есть)
        feature_cols = [c for c in self.df.columns if c not in ['close', 'momentum', 'future_return', 'reversion_pnl', 'profitable_reversion']]
        
        print(f"Используемые признаки ({len(feature_cols)} шт): {feature_cols}")
        
        # 1. Обучаем Scaler только на Train
        # Векторизованно вычитаем среднее и делим на стд. отклонение.
        self.scaler.fit(df_train[feature_cols])
        
        # 2. Трансформируем Train и Test 
        # (возвращает numpy массивы, переводим обратно в DataFrame для сохранения индексов времени)
        self.X_train = pd.DataFrame(
            self.scaler.transform(df_train[feature_cols]), 
            index=df_train.index, 
            columns=feature_cols
        )
        
        self.X_test = pd.DataFrame(
            self.scaler.transform(df_test[feature_cols]), 
            index=df_test.index, 
            columns=feature_cols
        )
        
        print(f"Данные готовы! Train: {len(self.X_train)} строк, Test: {len(self.X_test)} строк.")
        
    def _calculate_dynamic_threshold(self, anomaly_scores: np.ndarray, model_name: str, percentile=95) -> float:
        """
        Рассчитывает динамический порог tau для обрезания аномалий.
        По статье, все что выше 95-го перцентиля скоров на обучающей
        выборке, считается истинной аномалией (Outlier).
        """
        tau = np.percentile(anomaly_scores, percentile)
        self.thresholds_tau[model_name] = tau
        print(f"📈 [{model_name}] Динамический порог tau ({percentile}-й перцентиль): {tau:.4f}")
        return tau
        
    def train_empirical_covariance(self):
        """
        Обучение алгоритма Empirical Covariance (EC / EllipticEnvelope).
        Лучший статистический метод по статье (высокий PnL).
        Строит многомерный эллипс нормальных данных на основе ковариационной матрицы.
        Все, что лежит за пределами (Махаланобисово расстояние велико) - аномалия.
        """
        print("\n🚀 Обучение Empirical Covariance (EC)...")
        # contamination - ожидаемая доля аномалий (5%). Нужна для внутренних эвристик.
        ec_model = EllipticEnvelope(contamination=0.05, random_state=42)
        
        # Обучаем модель (строим эллипс)
        ec_model.fit(self.X_train)
        
        # Для EC anomaly_score пропорционален расстоянию Махаланобиса.
        # Метод score_samples выдает отрицательные значения (меньше - сильнее аномалия),
        # поэтому инвертируем знак для консистентности (чем больше, тем сильнее аномалия).
        train_scores = -ec_model.score_samples(self.X_train)
        
        # Определяем порог по 95% 
        self._calculate_dynamic_threshold(train_scores, 'EC', 95)
        self.models['EC'] = ec_model

    def train_oc_svm(self):
        """
        Обучение One-Class SVM (OC-SVM).
        Использует RBF ядро (радиальная базисная функция) для создания 
        нелинейной границы (сферы) вокруг нормальных данных в гиперпространстве.
        """
        print("\n🚀 Обучение One-Class SVM...")
        # nu = 0.05 идентично contamination 5% (верхняя граница тренировочных ошибок)
        svm_model = OneClassSVM(nu=0.05, kernel='rbf', gamma='scale')
        
        # Обучаем
        svm_model.fit(self.X_train)
        
        # SVM score_samples() выдает плотность (дистанцию до гиперплоскости).
        # Как и в EC, инвертируем: меньшая плотность -> отрицательный скор -> 
        # при инверсии (-) становится большим положительным значением (высший скор аномалии).
        train_scores = -svm_model.score_samples(self.X_train)
        self._calculate_dynamic_threshold(train_scores, 'SVM', 95)
        self.models['SVM'] = svm_model

    def train_cblof(self):
        """
        Обучение Clustering-Based Local Outlier Factor (CBLOF).
        Сначала делает кластеризацию (K-Means), а затем измеряет 
        дистанцию от точки до центра ближайшего 'большого' кластера 
        с учетом плотности этого кластера. Отличный Machine Learning подход.
        """
        print("\n🚀 Обучение CBLOF (Clustering-Based LOF)...")
        # n_clusters=8 взяты эмпирически как баланс скорости и разрешения LOB.
        cblof_model = CBLOF(n_clusters=8, contamination=0.05, random_state=42)
        
        # PyOD модели имеют удобный sklearn API
        cblof_model.fit(self.X_train)
        
        # PyOD всегда выдает скоры где (Высокий скор = Аномалия). Ничего инвертировать не надо.
        train_scores = cblof_model.decision_scores_
        self._calculate_dynamic_threshold(train_scores, 'CBLOF', 95)
        self.models['CBLOF'] = cblof_model

    def predict_anomalies(self, X_live: pd.DataFrame) -> pd.DataFrame:
        """
        Делает inference (предсказание) на новых/валидационных данных X_live.
        Возвращает DataFrame с булевыми сигналами (1 = Outlier, 0 = Normal) для всех моделей.
        """
        signals_df = pd.DataFrame(index=X_live.index)
        
        # 1. EC 
        if 'EC' in self.models:
            ec_scores = -self.models['EC'].score_samples(X_live)
            # Если скор выше динамического 95% порога, зафиксированного на Train, то это аномалия (1).
            signals_df['EC_signal'] = (ec_scores > self.thresholds_tau['EC']).astype(int)
            
        # 2. SVM
        if 'SVM' in self.models:
            svm_scores = -self.models['SVM'].score_samples(X_live)
            signals_df['SVM_signal'] = (svm_scores > self.thresholds_tau['SVM']).astype(int)
            
        # 3. CBLOF
        if 'CBLOF' in self.models:
            cblof_scores = self.models['CBLOF'].decision_function(X_live)
            signals_df['CBLOF_signal'] = (cblof_scores > self.thresholds_tau['CBLOF']).astype(int)
            
        print(f"\n🔮 [Inference] Predict complete. Anomaly counts:")
        print(signals_df.sum())
        return signals_df

if __name__ == "__main__":
    # Локальный блок тестирования. 
    # В реальности данные будут грузиться сразу за целый месяц из data_loader, 
    # обогащаться фичами и подаваться сюда.
    
    # Эмуляция пайплайна на малом объеме сгенерированных случайных данных для проверки логики
    print("Running Model Trainer test on synthetic data...")
    # Генерим временной ряд 10 дней (30s интервалы)
    dates = pd.date_range(start='2026-01-18', end='2026-01-22', freq='30S', tz='UTC')
    # Генерим 10 фичей случайного распределения
    df_dummy = pd.DataFrame(np.random.normal(0, 1, size=(len(dates), 10)), index=dates, columns=[f"feature_{i}" for i in range(10)])
    
    # Добавляем 2% жестких аномалий
    anomaly_idx = np.random.choice(len(df_dummy), size=int(len(df_dummy)*0.02), replace=False)
    df_dummy.iloc[anomaly_idx] *= 15 
    
    trainer = OutlierModelTrainer(df_dummy, train_end_date='2026-01-20 23:59:59')
    trainer.prepare_data()
    
    # Тренируем
    trainer.train_empirical_covariance()
    trainer.train_oc_svm()
    trainer.train_cblof()
    
    # Инференс (Test / Validation set)
    signals = trainer.predict_anomalies(trainer.X_test)
    print("\nSample Signals:")
    print(signals.head(10))
