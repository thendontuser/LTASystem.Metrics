from pyspark.sql.functions import col, to_date, count, countDistinct
from pyspark.sql.window import Window
from algorithms.utils.visualizer import plot_engagement

class EngagementAnalyzer:
    """
    Анализирует вовлеченность студентов (DAU/WAU).
    Позволяет увидеть, как много уникальных студентов заходит на платформу каждый день.
    """
    def __init__(self, views_df):
        self.df = views_df

    def run(self):
        # 1. Группируем по дням и считаем уникальных пользователей (Daily Active Users)
        daily_active = self.df.withColumn("date", to_date("timestamp")) \
            .groupBy("date") \
            .agg(countDistinct("user_id").alias("dau"),
                 count("event_id").alias("total_events")) \
            .orderBy("date")

        print("[Вовлеченность] Динамика активных пользователей по дням:")
        daily_active.show(10, truncate=False)
        
        # 2. Оценка "липкости" (Stickiness) — соотношение DAU/MAU (упрощенно)
        total_users = self.df.select("user_id").distinct().count()
        avg_daily = daily_active.agg({"dau": "avg"}).collect()[0][0]
        stickiness = (avg_daily / total_users) * 100 if total_users > 0 else 0
        
        print(f"[Вовлеченность] Средний DAU: {avg_daily:.2f}. 'Липкость' (DAU/всего): {stickiness:.1f}%")

        pdf_daily = daily_active.toPandas()
        plot_engagement(pdf_daily)

        return daily_active