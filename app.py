import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

from algorithms.utils import visualizer 
from algorithms.models import ai_effect, anomaly, clustering, engagement, quality, rules
from algorithms.features.engineer import FeatureEngineer

from data.loader import DataLoader

import config

# Настройка темы
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")

class AnalyticsApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("QA Trainer - Аналитика (Big Data)")
        self.geometry("1100x700")

        # Заголовок
        self.label = ctk.CTkLabel(self, text="Панель аналитики тренажера", font=("Roboto", 24, "bold"))
        self.label.pack(pady=20)

        # Скроллируемый фрейм для карточек
        self.scroll_frame = ctk.CTkScrollableFrame(self, width=1000, height=550)
        self.scroll_frame.pack(pady=10, padx=20, fill="both", expand=True)

        # Список анализов
        self.analyses = [
            {"title": "1. Кластеризация студентов", "desc": "K-Means. Разделяет студентов на группы по успеваемости и активности.", "func": self.get_cluster_fig},
            {"title": "2. Аномалии в API", "desc": "Поиск долгих запросов и ошибок 500 по 99-му процентилю.", "func": self.get_api_fig},
            {"title": "3. Вовлеченность (DAU)", "desc": "Динамика уникальных пользователей по дням.", "func": self.get_engagement_fig},
            {"title": "4. Эффективность ИИ", "desc": "Как часто студенты прислушиваются к советам нейросети.", "func": self.get_ai_fig},
            {"title": "5. Качество баг-репортов", "desc": "Процент возвратов на доработку для UI и API багов.", "func": self.get_quality_fig},
        ]

        # Загрузка данных при старте
        loader = DataLoader(config.DATA_PATH)
        self.data = loader.load_all()
        
        # Загружаем дополнительные данные, которых нет в load_all
        self.data["ai_feedback"] = loader.load_csv("ai_feedback.csv")

        fe = FeatureEngineer(self.data)
        self.features_df = fe.build_student_features()

        self.create_cards()

    def create_cards(self):
        for i, analysis in enumerate(self.analyses):
            card = ctk.CTkFrame(self.scroll_frame, corner_radius=10)
            row, col = divmod(i, 2)
            card.grid(row=row, column=col, padx=15, pady=15, sticky="nsew")
            self.scroll_frame.grid_columnconfigure(col, weight=1)

            title = ctk.CTkLabel(card, text=analysis["title"], font=("Roboto", 18, "bold"))
            title.pack(pady=(15, 5), padx=15, anchor="w")

            desc = ctk.CTkLabel(card, text=analysis["desc"], wraplength=400, justify="left")
            desc.pack(pady=5, padx=15, anchor="w")

            btn = ctk.CTkButton(card, text="Открыть график", 
                                command=lambda a=analysis: self.open_plot_window(a))
            btn.pack(pady=15, padx=15, anchor="e")

    def open_plot_window(self, analysis):
        top = ctk.CTkToplevel(self)
        top.title(analysis["title"])
        top.geometry("900x700")
        top.transient(self)

        # Получаем фигуру (график)
        fig = analysis["func"]()

        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    # --- ФУНКЦИИ ГЕНЕРАЦИИ ГРАФИКОВ ---

    def get_cluster_fig(self):
        sba = clustering.StudentBehaviorAnalyzer(self.features_df)
        pdf = sba.run() # run() теперь возвращает Pandas DataFrame
        fig = visualizer.create_cluster_plot(pdf) # Убрали ", ax"
        return fig

    def get_api_fig(self):
        api = anomaly.ApiAnomalyAnalyzer(self.data["api"])
        # run() возвращает статистику. Нам нужно достать p99 и данные для графика.
        # Придется немного изменить ApiAnomalyAnalyzer, чтобы он возвращал pdf и p99
        # (См. примечание ниже)
        error_stats, pdf, p99 = api.run_for_ui() 
        fig = visualizer.create_api_anomalies_plot(pdf, p99)
        return fig

    def get_engagement_fig(self):
        eng = engagement.EngagementAnalyzer(self.data["views"])
        pdf = eng.run() # run() должен возвращать Pandas DataFrame с датами
        fig = visualizer.create_engagement_plot(pdf)
        return fig

    def get_ai_fig(self):
        ai = ai_effect.AiEffectivenessAnalyzer(self.data["ai_feedback"])
        edited, not_edited = ai.run_for_ui() # Возвращает два числа
        fig = visualizer.create_ai_effectiveness_plot(edited, not_edited)
        return fig

    def get_quality_fig(self):
        qa = quality.BugQualityAnalyzer(self.data["reports"])
        pdf = qa.run() # run() должен возвращать Pandas DataFrame
        fig = visualizer.create_bug_quality_plot(pdf)
        return fig

if __name__ == "__main__":
    app = AnalyticsApp()
    app.mainloop()