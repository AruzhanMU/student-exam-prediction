# приложение streamlit: прогноз, сдаст ли студент итоговый экзамен
# модель обучена в training.ipynb и сохранена в model.pkl
# запуск из папки проекта: streamlit run app.py

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# путь к модели беру относительно app.py, чтобы приложение запускалось из любой папки
MODEL_PATH = Path(__file__).parent / "model.pkl"

# варианты формата подготовки, точно такие же как в датасете
STUDY_MODES = ["Self-study", "Group", "Tutor"]

# min и max каждого числового признака в моем датасете (из df.describe() в лабе 1)
DATASET_RANGES = {
    "attendance_rate": (42.0, 98.5),
    "study_hours_per_week": (1.5, 19.0),
    "previous_gpa": (1.65, 3.95),
    "assignments_completed": (2, 10),
}


@st.cache_resource
def load_model():
    # модель загружается один раз, а не при каждом нажатии на кнопку
    return joblib.load(MODEL_PATH)


def validate_input(attendance, hours, gpa, assignments):
    # собираю все ошибки в список, чтобы показать их пользователю сразу
    errors = []

    # проверка 0: все поля должны быть заполнены
    if None in (attendance, hours, gpa, assignments):
        errors.append("All fields must be filled in.")
        return errors

    # проверка 1: посещаемость это проценты, значит от 0 до 100
    if attendance < 0 or attendance > 100:
        errors.append(f"Attendance rate must be between 0 and 100 %. You entered {attendance:g}.")

    # проверка 2: часы не бывают отрицательными, а больше 60 часов в неделю на один предмет нереально
    if hours < 0 or hours > 60:
        errors.append(f"Self-study hours per week must be between 0 and 60. You entered {hours:g}.")

    # проверка 3: gpa считается по шкале 4.0
    if gpa < 0 or gpa > 4:
        errors.append(f"GPA must be between 0.00 and 4.00. You entered {gpa:g}.")

    # проверка 4: всего по курсу 10 заданий
    if assignments < 0 or assignments > 10:
        errors.append(f"Completed assignments must be between 0 and 10. You entered {assignments}.")

    return errors


def find_values_outside_dataset(record):
    # значения правильные, но модель таких не видела при обучении, поэтому просто предупреждаю
    notes = []
    for feature, (low, high) in DATASET_RANGES.items():
        value = record[feature]
        if value < low or value > high:
            notes.append(f"`{feature}` = {value:g} (in my dataset it was from {low:g} to {high:g})")
    return notes


# ---------- страница ----------

st.set_page_config(page_title="Student Exam Prediction", layout="centered")

st.title("Student Exam Result Prediction")
st.write(
    "Enter information about a student's activity during the semester, "
    "and the trained model will predict whether this student will pass the final exam."
)

# боковая панель с информацией о модели и правилами ввода
with st.sidebar:
    st.header("About the model")
    st.markdown(
        """
- **Task:** binary classification (1 = pass, 0 = fail)
- **Model:** Random Forest (100 trees, max depth 4) inside a scikit-learn Pipeline
- **Trained on:** 41 students from my own dataset (Labs 1-5)
- **Test F1-score:** 1.00 (11 test students)
- **Cross-validation F1-score:** 0.991
"""
    )
    st.header("Input rules")
    st.markdown(
        """
- Attendance rate: from 0 to 100 %
- Self-study hours per week: from 0 to 60
- GPA: from 0.00 to 4.00
- Completed assignments: from 0 to 10
"""
    )
    st.caption(
        "This is an educational prototype. The dataset has only 52 students, "
        "so the prediction should not be used for real decisions about students."
    )

# загружаю модель, если файла нет, то показываю понятную ошибку
try:
    model = load_model()
except FileNotFoundError:
    st.error("The file model.pkl was not found. Please run training.ipynb first, it saves the model.")
    st.stop()

# ---------- поля ввода ----------

st.subheader("Student information")

col1, col2 = st.columns(2)

with col1:
    attendance_rate = st.number_input(
        "Attendance rate (%)",
        value=75.0,
        step=0.5,
        format="%.1f",
        help="Percent of lectures and practice classes the student attended this semester. Allowed: 0 to 100.",
        key="attendance_rate",
    )
    previous_gpa = st.number_input(
        "GPA in the previous semester",
        value=2.80,
        step=0.05,
        format="%.2f",
        help="Grade point average on the 4.0 scale. Allowed: 0.00 to 4.00.",
        key="previous_gpa",
    )

with col2:
    study_hours_per_week = st.number_input(
        "Self-study hours per week",
        value=8.0,
        step=0.5,
        format="%.1f",
        help="Average number of hours the student studies alone for this course in one week. Allowed: 0 to 60.",
        key="study_hours_per_week",
    )
    assignments_completed = st.number_input(
        "Completed assignments (out of 10)",
        value=7,
        step=1,
        help="How many labs and homeworks the student has submitted. Allowed: 0 to 10.",
        key="assignments_completed",
    )

study_mode = st.selectbox(
    "Main way of studying",
    STUDY_MODES,
    index=1,
    help="Self-study = alone, Group = with classmates, Tutor = with a tutor.",
    key="study_mode",
)

# ---------- прогноз ----------

if st.button("Predict", type="primary", key="predict", width="stretch"):

    errors = validate_input(attendance_rate, study_hours_per_week, previous_gpa, assignments_completed)

    if errors:
        # если есть ошибки, модель вообще не вызываю
        error_list = "\n".join(f"- {error}" for error in errors)
        st.error(f"**Invalid input, the prediction was not made.** Please fix these values:\n\n{error_list}")

    else:
        # собираю одну новую запись с теми же названиями столбцов, что были при обучении
        new_data = pd.DataFrame([{
            "attendance_rate": float(attendance_rate),
            "study_hours_per_week": float(study_hours_per_week),
            "previous_gpa": float(previous_gpa),
            "assignments_completed": int(assignments_completed),
            "study_mode": study_mode,
        }])

        # прогноз делает обученная модель, pipeline сам заполняет пропуски и кодирует study_mode
        prediction = int(model.predict(new_data)[0])
        # вероятность класса 1, то есть что студент сдаст
        class_index = list(model.classes_).index(1)
        pass_probability = float(model.predict_proba(new_data)[0][class_index])

        st.subheader("Result")

        if prediction == 1:
            st.success("**Prediction: PASS.** The model predicts that this student will pass the final exam (class 1).")
        else:
            st.warning("**Prediction: FAIL.** The model predicts that this student will not pass the final exam (class 0).")

        st.metric("Probability of passing", f"{pass_probability:.0%}")
        st.progress(pass_probability)
        st.caption("The probability is the average answer of the 100 decision trees inside the Random Forest.")

        # если какие-то значения за пределами моего датасета, честно об этом пишу
        notes = find_values_outside_dataset(new_data.iloc[0])
        if notes:
            notes_list = "\n".join(f"- {note}" for note in notes)
            st.info(
                "**Note:** these values are correct, but they are outside the range of my training data, "
                f"so the prediction is less reliable:\n\n{notes_list}"
            )

        # показываю, какая именно запись ушла в модель
        with st.expander("Record that was sent to the model"):
            st.dataframe(new_data, hide_index=True)
