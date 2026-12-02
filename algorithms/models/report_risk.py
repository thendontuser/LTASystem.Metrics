from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql.functions import col, when, avg, sum as _sum, count

class ReportRiskPredictor:
    """
    Модель 1: Прогноз риска возврата баг-репорта (Accepted vs Rework).
    Использует данные из: bug_reports, ai_feedback, swagger_usage, form_inputs.
    """
    def __init__(self, reports_df, ai_df, swagger_df, forms_df):
        self.reports = reports_df
        self.ai = ai_df
        self.swagger = swagger_df
        self.forms = forms_df

    def prepare_data(self):
        # 1. Данные из отчетов
        rep_feat = self.reports.select(
            "report_id", "user_id", "time_to_create_sec",
            when(col("report_type") == "UI", 1.0).otherwise(0.0).alias("is_ui"),
            when(col("status") == "Accepted", 1.0).otherwise(0.0).alias("label")
        ).filter(col("label").isNotNull())

        # 2. Данные ИИ
        ai_feat = self.ai.groupBy("report_id").agg(
            avg("ai_score").alias("avg_ai_score"),
            avg(when(col("did_student_edit_after_ai") == True, 1.0).otherwise(0.0)).alias("edit_after_ai")
        )

        # 3. Данные Swagger (по студенту, т.к. report_id там нет)
        swag_feat = self.swagger.groupBy("user_id").agg(
            avg("time_spent_reading_sec").alias("avg_swagger_time")
        )

        # 4. Данные форм (кол-во ошибок валидации у студента)
        form_feat = self.forms.filter(col("was_validation_error") == True).groupBy("user_id").agg(
            count("input_id").alias("validation_errors_count")
        )

        # 5. Джойн всего
        dataset = rep_feat.join(ai_feat, on="report_id", how="left") \
                          .join(swag_feat, on="user_id", how="left") \
                          .join(form_feat, on="user_id", how="left").fillna(0)
        return dataset

    def train(self):
        df = self.prepare_data()
        feature_cols = ["is_ui", "time_to_create_sec", "avg_ai_score", "edit_after_ai", "avg_swagger_time", "validation_errors_count"]
        
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        data = assembler.transform(df).select("features", "label")
        
        train, test = data.randomSplit([0.8, 0.2], seed=42)
        rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50)
        model = rf.fit(train)
        preds = model.transform(test)

        # Метрики
        evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
        auc = evaluator.evaluate(preds)
        acc_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
        acc = acc_eval.evaluate(preds)
        
        print(f"[Модель 1] ROC-AUC: {auc:.3f}, Accuracy: {acc:.3f}")
        return model, auc, feature_cols, model.featureImportances.toArray()