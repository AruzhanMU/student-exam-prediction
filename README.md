# Student Exam Result Prediction (Prediction Application)

**Student:** Uzbekbayeva Aruzhan

**Online app:** https://student-exam-prediction-aruzhan.streamlit.app/

A small Streamlit application that predicts whether a student will **pass the final exam** or not.
It uses the **Random Forest** model that I trained in Lab Work 3-5 on my own dataset from Lab Work 1.
The full work (training, model selection, saving, tests, screenshots and conclusion) is in `training.ipynb`.

## Files

| File | What it is |
|---|---|
| `dataset.csv` | my dataset from Lab Work 1 (55 rows, the same data as `Aruzhan.csv`) |
| `training.ipynb` | notebook with training, evaluation, model selection, saving, tests and conclusion |
| `training.pdf` | the same notebook saved as PDF (easy to open on a phone) |
| `model.pkl` | the saved final model (scikit-learn Pipeline: preprocessing + Random Forest) |
| `app.py` | the Streamlit application |
| `test_results.csv` | results of the 8 application test cases |
| `screenshots/` | 4 screenshots: main page, PASS prediction, FAIL prediction, invalid input |
| `requirements.txt` | libraries with the versions I used (Python 3.14) |

## How to run the application

The easiest way is to open the online version: https://student-exam-prediction-aruzhan.streamlit.app/
(if the app was sleeping, click the button to wake it up and wait about 30 seconds).

To run it on your own computer, open a terminal in this folder and run:

```
pip install -r requirements.txt
streamlit run app.py
```

If the `streamlit` command is not found, use `python -m streamlit run app.py`.
The browser opens the app at `http://localhost:8501`.

Then:
1. enter the values of a new student (attendance, self-study hours, GPA, completed assignments, way of studying);
2. click **Predict**;
3. the app shows the prediction of the saved model (PASS or FAIL) and the probability of passing.

The model is **not trained again** when the app starts, the app only loads `model.pkl`.

If `model.pkl` can't be loaded (for example, because of a different scikit-learn version), open
`training.ipynb` and run all cells. The notebook trains the same model again (with the same random seed)
and saves a new `model.pkl`.

## Selected model

| | |
|---|---|
| Selected model | Random Forest (`n_estimators=100, max_depth=4, random_state=42`) |
| Task | Classification (1 = pass, 0 = fail) |
| Main metric | F1-score |
| Test F1-score | 1.00 (11 test students) |
| Cross-validation F1-score | 0.991 ± 0.034 (5 folds x 10 repeats on the training set) |
| Reason | the highest F1-score on the test set (shared with three other models), and among these four models the highest and most stable F1-score in cross-validation |

## Validation rules in the app

1. Attendance rate must be from 0 to 100.
2. Self-study hours per week must be from 0 to 60.
3. GPA must be from 0.00 to 4.00.
4. Completed assignments must be from 0 to 10.

If a rule is broken, the app shows an error and does not call the model.

## Test cases

| Test | Input case | Prediction / system response | Comment |
|---|---|---|---|
| 1 | Typical strong student: 91.5, 13.5 h, GPA 3.55, 9 assignments, Tutor | PASS, 100% | expected |
| 2 | Typical weak student: 52.0, 3.5 h, GPA 2.00, 3 assignments, Self-study | FAIL, 0% | expected |
| 3 | Borderline student: 72.0, 7.5 h, GPA 2.70, 6 assignments, Group | PASS, 81% | the model is less sure, as expected for middle values |
| 4 | Mixed: 45.0, 15.0 h, GPA 3.80, 4 assignments, Group | FAIL, 43% | low attendance pulls down, high GPA pulls up, the model is unsure |
| 5 | Upper boundary: 100, 25 h, GPA 4.00, 10 assignments, Tutor | PASS, 100% + note | allowed values, but outside the dataset range, so the app warns |
| 6 | Lower boundary: 0, 0 h, GPA 0.00, 0 assignments, Self-study | FAIL, 0% + note | allowed values, the app warns about the dataset range |
| 7 | Invalid: attendance 120, hours -5 | rejected, 2 error messages | validation works |
| 8 | Invalid: GPA 4.50, 12 assignments | rejected, 2 error messages | validation works |

All 8 test cases worked as expected. More details are in section 8 of `training.ipynb`.

## Conclusion

My Streamlit application predicts whether a student will pass the final exam (class 1) or fail it (class 0).
It uses the Random Forest model that I trained in Lab Work 3-5. I chose it because of the evaluation results:
it had the best F1-score on the test set (1.00, together with three other models) and the highest and most
stable F1-score in cross-validation among them (0.991). The user enters five values: attendance rate,
self-study hours per week, GPA from the previous semester, the number of completed assignments and the main
way of studying. After clicking Predict, the app returns PASS or FAIL and the probability of passing.
All eight test cases worked as expected: six valid inputs got a prediction, and two invalid inputs were
rejected with clear error messages. The main limitation is the very small dataset (52 students, only 11 in
the test set), so the perfect test score does not prove that the model will work well for real students,
especially for values outside my data.

**Note:** because the dataset has only about 50 observations, this application is an **educational prototype**.
It should not be used for real decisions about students.
