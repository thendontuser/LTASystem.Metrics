import config
from data.loader import DataLoader
from algorithms.features.engineer import FeatureEngineer

from algorithms.models.clustering import StudentBehaviorAnalyzer
from algorithms.models.anomaly import ApiAnomalyAnalyzer
from algorithms.models.rules import NavigationAnalyzer

from algorithms.models.engagement import EngagementAnalyzer
from algorithms.models.ai_effect import AiEffectivenessAnalyzer
from algorithms.models.quality import BugQualityAnalyzer

def main():
    print("=== Запуск аналитического пайплайна QA Trainer ===")
    
    # 1. Загрузка базовых данных
    loader = DataLoader(config.DATA_PATH)
    data = loader.load_all()

    # 2. Конструирование признаков (Feature Engineering)
    fe = FeatureEngineer(data)
    features_df = fe.build_student_features()
    print(f"Признаки сконструированы для {features_df.count()} студентов.")

    # 3. Кластеризация студентов
    print("\n--- Кластеризация студентов ---")
    cluster_model = StudentBehaviorAnalyzer(features_df, k=config.KMEANS_CLUSTERS)
    cluster_model.run()

    # 4. Анализ API-аномалий
    print("\n--- Анализ API-аномалий ---")
    api_model = ApiAnomalyAnalyzer(data["api"])
    api_model.run()

    # 5. Анализ навигационных паттернов
    print("\n--- Анализ навигационных паттернов ---")
    nav_model = NavigationAnalyzer(
        data["nav"], 
        min_support=config.FP_GROWTH_MIN_SUPPORT, 
        min_confidence=config.FP_GROWTH_MIN_CONFIDENCE
    )
    nav_model.run()

    # 6. Анализ вовлеченности студентов (Engagement)
    print("\n--- Анализ вовлеченности (DAU) ---")
    engagement_model = EngagementAnalyzer(data["views"])
    engagement_model.run()

    # 7. Анализ эффективности ИИ-помощника
    print("\n--- Анализ эффективности ИИ ---")
    ai_feedback_df = loader.load_csv("ai_feedback.csv")
    ai_model = AiEffectivenessAnalyzer(ai_feedback_df)
    ai_model.run()

    # 8. Анализ качества баг-репортов
    print("\n--- Анализ качества баг-репортов ---")
    quality_model = BugQualityAnalyzer(data["reports"])
    quality_model.run()

    print("\n=== Пайплайн успешно завершен ===")

if __name__ == "__main__":
    main()