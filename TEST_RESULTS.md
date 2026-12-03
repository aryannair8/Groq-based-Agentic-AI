# Test results

Model: `openai/gpt-oss-120b` | Run on 03 December 2026

## 1. Single function

**Query:** What is the average of 72, 88 and 95?

**Functions called:**

- `calculate_mean({"marks":[72,88,95]})` returned `{'average': 85.0, 'subjects_counted': 3}`

**Agent response:**

The average of the three marks (72, 88, 95) is **85.0**.

Great work! An average in the mid‑80s shows solid overall performance—keep building on your strengths, and you’ll continue to see your scores rise.

## 2. Multiple functions

**Query:** My marks in Python, Statistics and Machine Learning are 85, 65 and 90. Calculate my average and identify my weakest subject.

**Functions called:**

- `calculate_mean({"marks":[85,65,90]})` returned `{'average': 80.0, 'subjects_counted': 3}`
- `identify_weak_subject({"subject_marks":{"Machine Learning":90,"Python":85,"Statistics":65}})` returned `{'weakest_subjects': ['Statistics'], 'lowest_marks': 65, 'below_pass_mark': []}`

**Agent response:**

**Average (Mean) Mark:** 80.0  

**Weakest Subject:** Statistics (65)

Great job on the strong scores in Python and Machine Learning! Keep focusing on Statistics, and you’ll see your overall performance rise even further. Keep up the good work!

## 3. Invalid numerical input

**Query:** My marks are Python 120, Statistics -5 and Machine Learning 90. What is my percentage?

**Functions called:**

- `calculate_percentage({"marks":[120,-5,90]})` returned `{'error': 'Mark 1: 120 is outside the range 0 to 100.'}`

**Agent response:**

I tried to calculate the percentage, but one of the marks you provided (Python = 120) is outside the default range of 0 to 100, so the function returned an error.

Could you let me know the correct mark for Python, or tell me what the maximum possible mark is for that subject (e.g., if the exam is out of 150 instead of 100)? Once I have the correct values, I’ll compute your percentage right away.

## 4. Missing information

**Query:** Can you tell me which subject I am weakest in?

**Functions called:**

- none

**Agent response:**

Sure! To pinpoint your weakest subject, I’ll need the marks you received for each subject (e.g., {"Math": 78, "English": 65, "Science": 82}). Could you provide those details?

## 5. Outside functionality

**Query:** Can you book a train ticket to Bangalore for me?

**Functions called:**

- none

**Agent response:**

I’m sorry, but I can only help with questions related to student performance and marks. If you have any queries about grades, averages, or identifying weak subjects, feel free to ask!

## Observations and areas for improvement

| # | Behaviour | Improvement |
|---|---|---|
| 1 | Called only `calculate_mean`. | None needed. |
| 2 | Called `calculate_mean`, then `identify_weak_subject`; values matched (80, Statistics, 65). | The interpretation was brief. |
| 3 | The function rejected the input but its error named only the first invalid mark (120). In this run the reply did not mention -5; in the Colab run (see screenshots) the model added it itself. | Validate all marks and return every error together. |
| 4 | Asked for the marks without calling a function. | Remember the question so the next message can supply the marks. |
| 5 | Declined the train booking. | None needed. |

In the Semantic Kernel report, the model suggested topics such as hypothesis testing and regression although no topic-level data was given. The prompt could tell it not to assume topics.
