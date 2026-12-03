import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="QA Trainer Analytics", layout="wide")
st.title("Аналитика и прогнозирование (QA Trainer)")

API_URL = "http://127.0.0.1:8000"

# Навигация
st.sidebar.header("Меню")
page = st.sidebar.radio("Выберите раздел:", [
    "Обзорный дашборд",
    "Прогноз риска баг-репорта",
    "Прогноз дропаута студента",
    "Прогноз времени проверки"
])

if page == "Обзорный дашборд":
    st.header("Сводная аналитика ML-моделей")
    st.write("Данный дашборд отображает качество обученных моделей и их ключевые признаки.")
    
    try:
        res = requests.get(f"{API_URL}/metrics").json()
        
        # 1. Метрики в виде карточек (KPI)
        st.subheader("Ключевые метрики качества")
        col1, col2, col3 = st.columns(3)
        
        col1.metric("ROC-AUC (Риск возврата)", f"{res['risk']['auc']:.2f}", help="Чем ближе к 1.0, тем лучше")
        col2.metric("ROC-AUC (Дропаут)", f"{res['dropout']['auc']:.2f}", help="Чем ближе к 1.0, тем лучше")
        col3.metric("MAE (Время проверки)", f"{res['review_time']['mae']:.1f} сек", help="Средняя ошибка в секундах")
        
        st.divider()

        # 2. Важность признаков (Feature Importance)
        st.subheader("Что больше всего влияет на риск возврата отчета?")
        st.write("График показывает, какие факторы модель считает самыми важными при выставлении прогноза.")
        
        importances = res['risk']['importance']
        features = res['risk']['features']
        
        df_imp = pd.DataFrame({
            'Признак': features,
            'Вес': importances
        }).sort_values(by='Вес', ascending=True)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=df_imp, x='Вес', y='Признак', palette='viridis', ax=ax)
        ax.set_title('Важность признаков (Модель риска возврата)')
        ax.set_xlabel('Вес признака')
        st.pyplot(fig)
        
        # 3. Сравнение моделей (столбчатая диаграмма)
        st.subheader("Сравнение моделей по точности")
        # Для сравнения возьмем метрику Accuracy (если она есть) или ROC-AUC
        model_names = ['Риск (Risk)', 'Дропаут (Dropout)']
        accuracies = [res['risk'].get('accuracy', 0), res['dropout'].get('accuracy', 0)]
        
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        bars = ax2.bar(model_names, accuracies, color=['#3498db', '#e74c3c'])
        ax2.set_ylim(0, 1.15)
        ax2.set_ylabel('Accuracy (Доля правильных ответов)')
        ax2.set_title('Сравнение Accuracy двух классификаторов')
        
        # Подписи над столбцами
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom')
        st.pyplot(fig2)

    except Exception as e:
        st.error(f"Ошибка подключения к API: {e}. Убедитесь, что api.py запущен.")

elif page == "Прогноз риска баг-репорта":
    st.header("Вернут ли баг-репорт на доработку?")
    st.write("Модель анализирует поведение студента и предсказывает вероятность возврата.")
    
    with st.form("risk_form"):
        col1, col2 = st.columns(2)
        with col1:
            is_ui = st.selectbox("Тип бага", ["UI", "API"])
            time_to_create = st.slider("Время написания отчета (сек)", 10, 3600, 300)
            avg_ai_score = st.slider("Оценка от ИИ (0-100)", 0, 100, 50)
        with col2:
            edit_after_ai = st.checkbox("Студент исправил отчет после ИИ")
            avg_swagger = st.slider("Время чтения Swagger (сек)", 0, 200, 30)
            val_errors = st.number_input("Ошибок валидации при вводе", 0, 100, 0)
        
        submit = st.form_submit_button("Сделать прогноз")
        
        if submit:
            payload = {
                "is_ui": 1.0 if is_ui == "UI" else 0.0,
                "time_to_create_sec": float(time_to_create),
                "avg_ai_score": float(avg_ai_score),
                "edit_after_ai": 1.0 if edit_after_ai else 0.0,
                "avg_swagger_time": float(avg_swagger),
                "validation_errors_count": float(val_errors)
            }
            try:
                response = requests.post(f"{API_URL}/predict/risk", json=payload)
                if response.status_code != 200:
                    st.error(f"Ошибка API (код {response.status_code}): {response.text}")
                else:
                    res = response.json()
                    prob = res.get('risk_probability', 0)
                    
                    st.divider()
                    if prob > 0.7:
                        st.error(f"Высокий риск возврата: {prob*100:.1f}%")
                    elif prob > 0.4:
                        st.warning(f"Средний риск: {prob*100:.1f}%")
                    else:
                        st.success(f"Низкий риск: {prob*100:.1f}%. Отчет выглядит хорошо!")
            except Exception as e:
                st.error(f"Не удалось соединиться с API: {e}")

elif page == "Прогноз дропаута студента":
    st.header("Бросит ли студент обучение?")
    st.write("Прогноз вероятности того, что студент перестанет выполнять задания.")
    
    with st.form("dropout_form"):
        total_views = st.number_input("Всего просмотров страниц", 0, 10000, 500)
        avg_view_time = st.slider("Среднее время на странице (сек)", 0, 600, 120)
        total_clicks = st.number_input("Всего кликов", 0, 50000, 1500)
        
        submit = st.form_submit_button("Сделать прогноз")
        
        if submit:
            payload = {
                "total_views": float(total_views),
                "avg_view_time": float(avg_view_time),
                "total_clicks": float(total_clicks)
            }
            try:
                res = requests.post(f"{API_URL}/predict/dropout", json=payload).json()
                prob = res.get('dropout_probability', 0)
                
                st.divider()
                if prob > 0.7:
                    st.error(f"Высокий риск дропаута: {prob*100:.1f}%")
                    st.write("Студент теряет активность. Рекомендуется написать ему.")
                else:
                    st.success(f"Низкий риск дропаута: {prob*100:.1f}%")
            except Exception as e:
                st.error(f"Ошибка API: {e}")

elif page == "Прогноз времени проверки":
    st.header("Сколько времени займет проверка отчета?")
    st.write("Прогноз времени, которое преподаватель потратит на проверку.")
    
    with st.form("time_form"):
        is_ui = st.selectbox("Тип бага", ["UI", "API"])
        time_to_create = st.slider("Время написания отчета (сек)", 10, 3600, 300)
        ai_score = st.slider("Оценка от ИИ (0-100)", 0, 100, 50)
        
        submit = st.form_submit_button("Сделать прогноз")
        
        if submit:
            payload = {
                "is_ui": 1.0 if is_ui == "UI" else 0.0,
                "time_to_create_sec": float(time_to_create),
                "ai_score": float(ai_score)
            }
            try:
                res = requests.post(f"{API_URL}/predict/review_time", json=payload).json()
                time_sec = res.get('predicted_review_time_sec', 0)
                
                st.divider()
                st.info(f"Прогнозируемое время проверки: **{time_sec:.1f} сек** (около {time_sec/60:.1f} мин)")
            except Exception as e:
                st.error(f"Ошибка API: {e}")