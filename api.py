import os
import sys

os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pyspark.sql import SparkSession, Row
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.regression import RandomForestRegressor

# Импорты ваших классов подготовки данных
from data.loader import DataLoader
from algorithms.models.report_risk import ReportRiskPredictor
from algorithms.models.review_time import ReviewTimePredictor
from algorithms.models.dropout import DropoutPredictor
import config

app = FastAPI(title="QA Trainer Analytics API")

spark = None
models = {}

@app.on_event("startup")
def load_and_train_models():
    global spark
    print("Инициализация Spark и обучение моделей...")
    
    # ИСПОЛЬЗУЕМ local[1], ЧТОБЫ ИЗБЕЖАТЬ КОНФЛИКТА ПОТОКОВ
    spark = SparkSession.builder \
        .master("local[1]") \
        .appName("QA_API") \
        .config("spark.driver.host", "127.0.0.1") \
        .config("spark.driver.bindAddress", "127.0.0.1") \
        .config("spark.network.timeout", "600s") \
        .config("spark.python.worker.connectionTimeout", "60000") \
        .config("spark.executor.heartbeatInterval", "60s") \
        .config("spark.python.worker.timeout", "600") \
        .config("spark.python.worker.reuse", "false") \
        .getOrCreate()

    loader = DataLoader(config.DATA_PATH)
    data = loader.load_all()
    data["ai"] = loader.load_csv("ai_feedback.csv")
    data["swagger"] = loader.load_csv("swagger_usage.csv")
    data["forms"] = loader.load_csv("form_inputs.csv")
    data["reviews"] = loader.load_csv("teacher_reviews.csv")
    data["clicks"] = loader.load_csv("ui_clicks.csv")

    # === МОДЕЛЬ 1: Риск ===
    print("Обучение Модели 1 (Риск)...")
    m1 = ReportRiskPredictor(data["reports"], data["ai"], data["swagger"], data["forms"])
    df1 = m1.prepare_data()
    f1_cols = ["is_ui", "time_to_create_sec", "avg_ai_score", "edit_after_ai", "avg_swagger_time", "validation_errors_count"]
    assembler1 = VectorAssembler(inputCols=f1_cols, outputCol="features")
    train1 = assembler1.transform(df1).select("features", "label")
    model1 = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, seed=42).fit(train1)
    models["risk"] = {"model": model1, "assembler": assembler1}

    # === МОДЕЛЬ 2: Дропаут ===
    print("Обучение Модели 2 (Дропаут)...")
    m2 = DropoutPredictor(data["views"], data["clicks"], data["reports"])
    df2 = m2.prepare_data()
    f2_cols = ["total_views", "avg_view_time", "total_clicks"]
    assembler2 = VectorAssembler(inputCols=f2_cols, outputCol="features")
    train2 = assembler2.transform(df2).select("features", "label")
    model2 = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, seed=42).fit(train2)
    models["dropout"] = {"model": model2, "assembler": assembler2}

    # === МОДЕЛЬ 3: Время ===
    print("Обучение Модели 3 (Время)...")
    m3 = ReviewTimePredictor(data["reports"], data["ai"], data["reviews"])
    df3 = m3.prepare_data()
    f3_cols = ["is_ui", "time_to_create_sec", "ai_score"]
    assembler3 = VectorAssembler(inputCols=f3_cols, outputCol="features")
    train3 = assembler3.transform(df3).select("features", "label")
    model3 = RandomForestRegressor(featuresCol="features", labelCol="label", numTrees=50, seed=42).fit(train3)
    models["review_time"] = {"model": model3, "assembler": assembler3}

    print("Все модели обучены и готовы к работе!")

# --- Схемы ---
class ReportFeatures(BaseModel):
    is_ui: float
    time_to_create_sec: float
    avg_ai_score: float
    edit_after_ai: float
    avg_swagger_time: float
    validation_errors_count: float

class DropoutFeatures(BaseModel):
    total_views: float
    avg_view_time: float
    total_clicks: float

class ReviewTimeFeatures(BaseModel):
    is_ui: float
    time_to_create_sec: float
    ai_score: float

@app.get("/")
def root():
    return {"message": "QA Trainer API работает."}

@app.post("/predict/risk")
def predict_risk(features: ReportFeatures):
    try:
        row = Row(**features.dict())
        rdd = spark.sparkContext.parallelize([row])
        df = spark.createDataFrame(rdd)
        df_vec = models["risk"]["assembler"].transform(df)
        prediction = models["risk"]["model"].transform(df_vec)
        
        # ИСПРАВЛЕНИЕ: Берем вероятность класса 0 (Rework) - индекс 0
        prob_array = prediction.select("probability").collect()[0][0]
        risk_prob = float(prob_array[0]) 
        
        return {"risk_probability": round(risk_prob, 4)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/dropout")
def predict_dropout(features: DropoutFeatures):
    try:
        df = spark.createDataFrame([features.dict()])
        df_vec = models["dropout"]["assembler"].transform(df)
        prediction = models["dropout"]["model"].transform(df_vec)
        
        prob_array = prediction.select("probability").collect()[0][0]
        dropout_prob = float(prob_array[1]) # Для дропаута берем 1
        
        return {"dropout_probability": round(dropout_prob, 4)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/review_time")
def predict_review_time(features: ReviewTimeFeatures):
    try:
        df = spark.createDataFrame([features.dict()])
        df_vec = models["review_time"]["assembler"].transform(df)
        prediction = models["review_time"]["model"].transform(df_vec)
        
        pred_time = float(prediction.select("prediction").collect()[0][0])
        return {"predicted_review_time_sec": round(pred_time, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))