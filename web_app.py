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
    "1. Прогноз риска баг-репорта",
    "2. Прогноз дропаута студента",
    "3. Прогноз времени проверки"
])

if page == "1. Прогноз риска баг-репорта":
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

elif page == "2. Прогноз дропаута студента":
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

elif page == "3. Прогноз времени проверки":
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