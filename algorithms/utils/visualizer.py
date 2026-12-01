import matplotlib.pyplot as plt

def plot_clusters(pdf):
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        pdf['avg_time_on_page'], pdf['acceptance_rate'], 
        c=pdf['prediction'], s=pdf['total_api_requests']*2 + 20, 
        cmap='viridis', alpha=0.7
    )
    plt.colorbar(scatter, label='Кластер')
    plt.title('Кластеризация студентов (размер = API запросы)')
    plt.xlabel('Среднее время на странице (сек)')
    plt.ylabel('Доля принятых отчетов')
    plt.show()

def plot_api_anomalies(pdf, p99):
    plt.figure(figsize=(10, 6))
    colors = {200: 'green', 400: 'orange', 404: 'yellow', 500: 'red'}
    for status, color in colors.items():
        subset = pdf[pdf['response_status_code'] == status]
        if not subset.empty:
            plt.scatter(subset['response_time_ms'], subset['response_status_code'], 
                        c=color, label=f'HTTP {status}', alpha=0.5, s=10)
    plt.axvline(x=p99, color='red', linestyle='--', label=f'Аномалия (p99={p99:.0f} мс)')
    plt.title('Логи API: Время ответа vs Статус')
    plt.xlabel('Время ответа (мс)')
    plt.ylabel('HTTP Статус')
    plt.legend()
    plt.show()

def plot_engagement(daily_active_pdf):
    """Строит линейный график вовлеченности (DAU) по дням."""
    plt.figure(figsize=(12, 5))
    plt.plot(daily_active_pdf['date'], daily_active_pdf['dau'], marker='o', linestyle='-', color='b')
    plt.title('Динамика активных пользователей (DAU) по дням')
    plt.xlabel('Дата')
    plt.ylabel('Количество уникальных пользователей')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_ai_effectiveness(edit_stats_pdf):
    """Строит столбчатую диаграмму: сколько раз ИИ помог (были правки) vs не помог."""
    plt.figure(figsize=(6, 5))
    labels = ['Без правок', 'Студент исправил']
    sizes = [edit_stats_pdf['not_edited'].iloc[0], edit_stats_pdf['edited'].iloc[0]]
    colors = ['#ff9999','#66b3ff']
    
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.title('Реакция студентов на рекомендации ИИ')
    plt.show()

def plot_bug_quality(rework_rate_pdf):
    """Строит столбчатую диаграмму процента возвратов (Rework) для UI и API."""
    plt.figure(figsize=(8, 5))
    plt.bar(rework_rate_pdf['report_type'], rework_rate_pdf['rework_rate_percent'], color=['#4c72b0', '#dd8452'])
    plt.title('Процент возвратов на доработку по типам багов')
    plt.xlabel('Тип бага')
    plt.ylabel('Процент возвратов (%)')
    plt.ylim(0, 100)
    
    # Добавляем подписи значений над столбцами
    for i, v in enumerate(rework_rate_pdf['rework_rate_percent']):
        plt.text(i, v + 1, f"{v}%", ha='center', fontweight='bold')
        
    plt.show()