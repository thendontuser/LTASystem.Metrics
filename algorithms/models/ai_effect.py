from pyspark.sql.functions import col, avg, sum as _sum, when, count
import pandas as pd

class AiEffectivenessAnalyzer:
    """
    Оценивает полезность ИИ-помощника.
    Сравнивает действия студентов после рекомендаций ИИ 
    и сопоставляет оценки ИИ с реальными вердиктами преподавателей.
    """
    def __init__(self, ai_feedback_df):
        self.df = ai_feedback_df

    def run(self):
        # 1. Как часто студенты исправляют отчеты после рекомендаций ИИ
        edit_stats = self.df.agg(
            count("feedback_id").alias("total_feedbacks"),
            _sum(when(col("did_student_edit_after_ai") == True, 1).otherwise(0)).alias("edited_count"),
            avg("ai_score").alias("avg_ai_score")
        ).withColumn(
            "edit_rate_percent", 
            (col("edited_count") / col("total_feedbacks") * 100).cast("decimal(5,2)")
        )
        
        print("[ИИ] Эффективность рекомендаций:")
        edit_stats.show(truncate=False)

        # 2. Сколько правок в среднем делает студент (если ИИ указал на ошибки)
        edits_after_ai = self.df.filter(col("did_student_edit_after_ai") == True) \
            .agg(avg("time_spent_editing_sec").alias("avg_edit_time"))
        
        print("[ИИ] Среднее время, потраченное на правки после ИИ (сек):")
        edits_after_ai.show()

        total = edit_stats.collect()[0]["total_feedbacks"]
        edited = edit_stats.collect()[0]["edited_count"]

        return edited, (total - edited)

    def run_for_ui(self):
        """
        Специальный метод для интерфейса (app.py).
        Возвращает два числа: (кол-во исправлений, кол-во без изменений).
        """
        # Считаем общую статистику
        stats = self.df.agg(
            count("feedback_id").alias("total"),
            _sum(when(col("did_student_edit_after_ai") == True, 1).otherwise(0)).alias("edited")
        ).collect()[0]

        total = stats["total"]
        edited = stats["edited"]
        not_edited = total - edited

        print(f"[ИИ] Всего проверок ИИ: {total}. Студенты исправили: {edited}. Оставили как есть: {not_edited}")

        return edited, not_edited
