from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col, when, avg, sum as _sum, count

class ReviewTimePredictor:
    """
    Модель 3: Прогноз времени проверки отчета преподавателем (Регрессия).
    Использует: bug_reports, ai_feedback, teacher_reviews.
    """
    def __init__(self, reports_df, ai_df, reviews_df):
        self.reports = reports_df
        self.ai = ai_df
        self.reviews = reviews_df

    def prepare_data(self):
        rep_feat = self.reports.select(
            "report_id", "time_to_create_sec",
            when(col("report_type") == "UI", 1.0).otherwise(0.0).alias("is_ui")
        )
        ai_feat = self.ai.select("report_id", "ai_score")
        rev_feat = self.reviews.select("report_id", col("time_to_review_sec").alias("label"))

        dataset = rep_feat.join(ai_feat, on="report_id", how="left") \
                          .join(rev_feat, on="report_id", how="left") \
                          .filter(col("label").isNotNull()).fillna(0)
        return dataset

    def train(self):
        df = self.prepare_data()
        feature_cols = ["is_ui", "time_to_create_sec", "ai_score"]
        
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        data = assembler.transform(df).select("features", "label")
        
        train, test = data.randomSplit([0.8, 0.2], seed=42)
        rf = RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=50)
        model = rf.fit(train)
        
        preds = model.transform(test)
        evaluator = RegressionEvaluator(labelCol="label", metricName="mae")
        mae = evaluator.evaluate(preds)
        print(f"[Модель 3] MAE: {mae:.2f} секунд")
        return model, mae, feature_cols