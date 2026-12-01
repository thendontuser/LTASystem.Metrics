import matplotlib.pyplot as plt
import seaborn as sns

# Настройка общего стиля для всех графиков (чтобы выглядело единообразно)
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

def create_cluster_plot(pdf):
    """
    Строит график кластеризации студентов (K-Means).
    :param pdf: Pandas DataFrame с колонками avg_time_on_page, acceptance_rate, total_api_requests, prediction
    :return: matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Размер круга зависит от количества API-запросов (нормализуем, чтобы не были гигантскими)
    sizes = pdf['total_api_requests'] * 2 + 30 
    
    scatter = ax.scatter(
        pdf['avg_time_on_page'], 
        pdf['acceptance_rate'], 
        c=pdf['prediction'], 
        s=sizes, 
        cmap='viridis', 
        alpha=0.7,
        edgecolors='w',
        linewidth=0.5
    )
    
    fig.colorbar(scatter, ax=ax, label='Кластер')
    ax.set_title('Кластеризация студентов: Время на странице vs Доля принятых отчетов', fontsize=14, fontweight='bold')
    ax.set_xlabel('Среднее время на странице (сек)')
    ax.set_ylabel('Доля принятых отчетов')
    fig.tight_layout()
    
    return fig

def create_api_anomalies_plot(pdf, p99_threshold):
    """
    Строит диаграмму рассеяния для поиска аномалий в API.
    :param pdf: Pandas DataFrame с колонками response_time_ms, response_status_code
    :param p99_threshold: Порог аномалии (99-й процентиль)
    :return: matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Разделяем данные по статусам для красивого цвета
    colors = {200: '#2ecc71', 400: '#f1c40f', 404: '#e67e22', 500: '#e74c3c'}
    
    for status, color in colors.items():
        subset = pdf[pdf['response_status_code'] == status]
        if not subset.empty:
            ax.scatter(
                subset['response_time_ms'], 
                subset['response_status_code'], 
                c=color, 
                label=f'HTTP {status}', 
                alpha=0.6, 
                s=15
            )
    
    # Линия порога аномалии
    ax.axvline(x=p99_threshold, color='red', linestyle='--', linewidth=2, label=f'Аномалия (p99 = {p99_threshold:.0f} мс)')
    
    ax.set_title('Логи API: Время ответа vs HTTP-статус', fontsize=14, fontweight='bold')
    ax.set_xlabel('Время ответа (мс)')
    ax.set_ylabel('HTTP Статус')
    ax.legend(loc='upper left')
    fig.tight_layout()
    
    return fig

def create_engagement_plot(daily_active_pdf):
    """
    Строит линейный график вовлеченности (DAU) по дням.
    :param daily_active_pdf: Pandas DataFrame с колонками date, dau, total_events
    :return: matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Основная линия DAU
    ax.plot(daily_active_pdf['date'], daily_active_pdf['dau'], marker='o', linestyle='-', color='#3498db', linewidth=2, label='DAU (Уникальные пользователи)')
    
    # Заливка под линией для красоты
    ax.fill_between(daily_active_pdf['date'], daily_active_pdf['dau'], alpha=0.2, color='#3498db')
    
    ax.set_title('Динамика активных пользователей (Daily Active Users) по дням', fontsize=14, fontweight='bold')
    ax.set_xlabel('Дата')
    ax.set_ylabel('Количество уникальных пользователей')
    
    # Поворачиваем даты на оси X, чтобы не наезжали друг на друга
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    
    return fig

def create_ai_effectiveness_plot(edited_count, not_edited_count):
    """
    Строит круговую диаграмму: сколько раз студенты прислушались к ИИ.
    :param edited_count: Количество отчетов, где студент внес правки после ИИ
    :param not_edited_count: Количество отчетов, где правок не было
    :return: matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(7, 7))
    
    labels = ['Внес правки (прислушался)', 'Оставил без изменений']
    sizes = [edited_count, not_edited_count]
    colors = ['#2ecc71', '#e74c3c']
    explode = (0.1, 0)  # Выделяем первый сектор
    
    # Если данных нет (0, 0), рисуем заглушку
    if sum(sizes) == 0:
        ax.text(0.5, 0.5, "Нет данных для отображения", ha='center', va='center')
        return fig

    ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%', 
           shadow=True, startangle=140, textprops={'fontsize': 12})
    
    ax.set_title('Реакция студентов на рекомендации ИИ', fontsize=14, fontweight='bold')
    fig.tight_layout()
    
    return fig

def create_bug_quality_plot(rework_rate_pdf):
    """
    Строит столбчатую диаграмму процента возвратов (Rework) для разных типов багов (UI/API).
    :param rework_rate_pdf: Pandas DataFrame с колонками report_type, rework_rate_percent
    :return: matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Строим столбцы
    bars = ax.bar(
        rework_rate_pdf['report_type'], 
        rework_rate_pdf['rework_rate_percent'], 
        color=['#3498db', '#9b59b6'], 
        width=0.5,
        edgecolor='black'
    )
    
    ax.set_title('Процент возвратов на доработку по типам багов', fontsize=14, fontweight='bold')
    ax.set_xlabel('Тип бага')
    ax.set_ylabel('Процент возвратов (%)')
    ax.set_ylim(0, 100)  # Фиксируем шкалу от 0 до 100%
    
    # Добавляем подписи значений над каждым столбцом
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # Смещение текста на 3 пункта вверх
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    
    return fig

# --- Дополнительная функция для настройки внешнего вида (опционально) ---
def set_plot_style():
    """Применяет единый стиль ко всем графикам (вызывать перед построением)."""
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12