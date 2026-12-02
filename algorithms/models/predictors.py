from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator, RegressionEvaluator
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

        dataset = views_agg.join(clicks_agg, on="user_id", how="left") \
                           .join(status_agg, on="user_id", how="left").fillna(0)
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