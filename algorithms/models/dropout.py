from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql.functions import col, when, avg, sum as _sum, count

class DropoutPredictor:
    """
    Модель 2: Прогноз вероятности дропаута студента (ухода из системы).
    Использует: page_views, ui_clicks, bug_reports.
    """
    def __init__(self, views_df, clicks_df, reports_df):
        self.views = views_df
        self.clicks = clicks_df
        self.reports = reports_df

    def prepare_data(self):
        # Признаки активности: сколько страниц смотрел, сколько кликал
        views_agg = self.views.groupBy("user_id").agg(
            count("event_id").alias("total_views"),
            avg("time_on_page_sec").alias("avg_view_time")
        )
        clicks_agg = self.clicks.groupBy("user_id").agg(
            count("click_id").alias("total_clicks")
        )
        
        # Признак "риска" (Label): если у студента есть хотя бы один Accepted, считаем его успешным (0), иначе (1) - риск дропаута
        # (В реальной задаче label формируется по датам, здесь упрощенно)
        status_agg = self.reports.groupBy("user_id").agg(
            _sum(when(col("status") == "Accepted", 1).otherwise(0)).alias("accepted_count")
        ).withColumn("label", when(col("accepted_count") > 0, 0.0).otherwise(1.0)).drop("accepted_count")
        
        status_agg = self.reports.groupBy("user_id").agg(
            _sum(when(col("status") == "Accepted", 1).otherwise(0)).alias("accepted_count")
        )
        
        dataset = views_agg.join(clicks_agg, on="user_id", how="left") \
                           .join(status_agg, on="user_id", how="left").fillna(0)
        
        # Формируем label
        dataset = dataset.withColumn(
            "label",
            when((col("total_views") == 0) | (col("total_clicks") == 0), 1.0) # Нет активности = дропаут
            .when(col("accepted_count") > 0, 0.0) # Есть Accepted = успех
            .otherwise(1.0) # Активность есть, но Accepted нет = риск
        ).drop("accepted_count")
        
        return dataset

    def train(self):
        df = self.prepare_data()
        feature_cols = ["total_views", "avg_view_time", "total_clicks"]
        
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        data = assembler.transform(df).select("features", "label")
        
        train, test = data.randomSplit([0.8, 0.2], seed=42)
        gbt = GBTClassifier(featuresCol="features", labelCol="label", maxIter=20)
        model = gbt.fit(train)
        
        preds = model.transform(test)
        evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
        auc = evaluator.evaluate(preds)
        print(f"[Модель 2] ROC-AUC: {auc:.3f}")
        return model, auc, feature_cols