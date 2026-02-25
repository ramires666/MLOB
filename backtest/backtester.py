import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# ==============================================================================
# МОДУЛЬ ВЕКТОРИЗОВАННОГО БЭКТЕСТИРОВАНИЯ (SIMULATION)
# ==============================================================================
# Симуляция торговли на основе сигналов, сгенерированных ML-моделями 
# (Empirical Covariance, OC-SVM, CBLOF). 
# 
# Базовая стратегия (Mean-reversion):
# 1. Ждем сигнала аномалии (Outlier Score > Threshold).
# 2. Смотрим на прошлый тренд (Price Momentum). 
# 3. Если тренд был вверх (рост) -> Аномалия = Кульминация покупок -> Встаем в SHORT.
# 4. Если тренд был вниз (падение) -> Аномалия = Паникселл -> Встаем в LONG.
# 5. Удержание позиции $K$ минут (согласно Future Return из labeler).
#
# Запрограммировано с использованием высокопроизводительного pandas векторинга.
# ==============================================================================

class OutlierBacktester:
    """
    Класс для оценки качества торговых сигналов ML-моделей.
    """
    def __init__(self, df_labels: pd.DataFrame, df_signals: pd.DataFrame, taker_fee_pct=0.04):
        """
        Инициализация бэктестера.
        
        Аргументы:
            df_labels: DataFrame от labeler.py, содержащий 'momentum', 'future_return', 'close'.
            df_signals: DataFrame от model_trainer.py, содержащий колонки '{model}_signal' (1 или 0).
            taker_fee_pct: Комиссия за рыночный ордер в процентах (по умолчанию 0.04% как на Binance VIP0).
        """
        self.df = df_labels.copy()
        
        # Джойним сигналы ML-моделей
        for col in df_signals.columns:
            self.df[col] = df_signals[col]
            
        # Учитываем, что полный цикл сделки (Вход Taker + Выход Taker) = двойная комиссия
        self.total_cycle_fee = (taker_fee_pct * 2) / 100.0
        
        # Словарь для хранения отчетов по каждой модели (PnL, Win Rate и тд)
        self.results = {}
        
    def run_backtest(self):
        """
        Векторизованно прогоняет бэктест для всех колонок сигналов (EC_signal, SVM_signal и т.д.).
        """
        print("\n🚀 Запуск векторного бэктеста симуляции торгов...")
        
        # Находим все колонки, которые являются сигналами
        signal_cols = [c for c in self.df.columns if c.endswith('_signal')]
        
        if not signal_cols:
            print("❌ Ошибка: Не найдено колонок с сигналами (префикс _signal).")
            return
            
        for model_col in signal_cols:
            model_name = model_col.replace('_signal', '')
            print(f"Обработка модели: {model_name}...")
            
            # 1. Извлекаем только те моменты времени, где модель выдала аномалию (Сигнал = 1)
            # В эти моменты мы входим в позицию.
            trade_mask = self.df[model_col] == 1
            df_trades = self.df[trade_mask].copy()
            
            num_trades = len(df_trades)
            if num_trades == 0:
                print(f"⚠️ Модель {model_name} не сгенерировала ни одного сигнала.")
                continue
                
            # 2. Вычисляем Gross PnL для каждой совершенной сделки.
            # Направление сделки = -sign(momentum). Gross PnL = Направление * future_return
            df_trades['trade_gross_pnl'] = df_trades['future_return'] * (-np.sign(df_trades['momentum']))
            
            # 3. Вычисляем Net PnL (Чистая прибыль после вычета комиссий биржи).
            # Комиссия взимается с каждого трейда независимо от того, прибыльный он или нет.
            df_trades['trade_net_pnl'] = df_trades['trade_gross_pnl'] - self.total_cycle_fee
            
            # 4. Агрегация результатов
            total_net_pnl = df_trades['trade_net_pnl'].sum()
            total_gross_pnl = df_trades['trade_gross_pnl'].sum()
            
            # Подсчет Win Rate (процент прибыльных сделок после комиссии)
            winning_trades = (df_trades['trade_net_pnl'] > 0).sum()
            win_rate = winning_trades / num_trades if num_trades > 0 else 0
            
            # Средний профит/убыток на сделку (Expected Value)
            avg_trade = df_trades['trade_net_pnl'].mean()
            
            # Профит фактор (Сумма профитов / Сумма убытков)
            gross_profit = df_trades[df_trades['trade_net_pnl'] > 0]['trade_net_pnl'].sum()
            gross_loss = abs(df_trades[df_trades['trade_net_pnl'] <= 0]['trade_net_pnl'].sum())
            profit_factor = gross_profit / gross_loss if gross_loss != 0 else float('inf')
            
            # Сохранение статистики 
            # (Все return'ы абсолютные в дробном выражении, например 0.05 = 5%)
            self.results[model_name] = {
                'Total Trades': num_trades,
                'Net PnL (%)': round(total_net_pnl * 100, 2),
                'Gross PnL (%)': round(total_gross_pnl * 100, 2),
                'Win Rate (%)': round(win_rate * 100, 2),
                'Expected Value (%)': round(avg_trade * 100, 3),
                'Profit Factor': round(profit_factor, 2)
            }
            
    def print_report(self):
        """
        Красивый вывод отчета о результатах в консоль.
        """
        print("\n" + "="*60)
        print(" РЕЗУЛЬТАТЫ БЭКТЕСТА (ML LOB OUTLIERS)")
        print("="*60)
        
        # Конвертация словаря в DataFrame для табличного вывода
        df_report = pd.DataFrame.from_dict(self.results, orient='index')
        
        # Сортировка по Net PnL (по убыванию) - ищем лучшую модель
        if not df_report.empty:
            df_report = df_report.sort_values(by='Net PnL (%)', ascending=False)
            print(df_report.to_string())
        else:
            print("Нет данных для отчета.")
        print("="*60)

if __name__ == "__main__":
    # Локальный скрипт тестирования Бэктестера
    
    # 1. Генерируем "фейковые" данные для проверки работоспособности математики
    dates = pd.date_range(start='2026-01-21', end='2026-01-22', freq='30S')
    
    # Фейковый labeler output
    df_labels = pd.DataFrame({
        'momentum': np.random.uniform(-0.02, 0.02, size=len(dates)),
        # Допустим, стратегия "предсказывает" с небольшим положительным матожиданием
        'future_return': np.random.uniform(-0.005, 0.006, size=len(dates))
    }, index=dates)
    
    # Фейковые сигналы моделей (редкие единички, около 5%)
    df_signals = pd.DataFrame({
        'EC_signal': np.random.choice([0, 1], size=len(dates), p=[0.95, 0.05]),
        'SVM_signal': np.random.choice([0, 1], size=len(dates), p=[0.96, 0.04]),
        'CBLOF_signal': np.random.choice([0, 1], size=len(dates), p=[0.95, 0.05]),
    }, index=dates)
    
    # 2. Инициализация и запуск бэктеста
    bt = OutlierBacktester(df_labels, df_signals, taker_fee_pct=0.04)
    bt.run_backtest()
    bt.print_report()
