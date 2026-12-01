from pyspark.sql.functions import col, count, avg, sum as _sum, when, round
from algorithms.utils.visualizer import plot_bug_quality

class BugQualityAnalyzer:
    """
    Анализирует качество создаваемых баг-репортов.
    Показывает, какой процент отчетов возвращается на доработку и какие типы багов (UI/API) 
    даются студентам сложнее всего.
    """
    def __init__(self, reports_df):
        self.df = reports_df

    def run(self):
        # 1. Распределение по типам и статусам
        type_stats = self.df.groupBy("report_type", "status").agg(
            count("report_id").alias("count")
        )
        print("[Качество] Распределение отчетов по типу и статусу:")
        type_stats.show(truncate=False)

        # 2. Процент возвратов (Rework) для UI и API
        rework_rate = self.df.groupBy("report_type").agg(
            count("report_id").alias("total"),
            _sum(when(col("status") == "Rework", 1).otherwise(0)).alias("rework_count"),
            round(avg("rework_count"), 2).alias("avg_rework_attempts")
        ).withColumn(
            "rework_rate_percent", 
            round(col("rework_count") / col("total") * 100, 2)
        )
        
        print("[Качество] Процент возвратов на доработку по типам:")
        rework_rate.show(truncate=False)

        pdf_rework = rework_rate.toPandas()
        plot_bug_quality(pdf_rework)

        return rework_rate