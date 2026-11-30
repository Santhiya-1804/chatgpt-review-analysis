# ChatGPT Review Analysis (Sentiment & Feature Extraction)

## Project Overview
This project analyzes **196,727 customer reviews** (`193,154` unique reviews after deduplication) of the ChatGPT mobile app collected between **July 2023 and August 2024**. Using Python, Natural Language Processing (NLP), and exploratory data visualization, the analysis evaluates overall user satisfaction, sentiment strength (subjectivity), alignment between text polarity and star ratings, and recurring themes across positive and critical feedback.

---

## Business Objectives
- **Measure General Sentiment:** Quantify the distribution of positive, neutral, and negative user sentiment across the review base.
- **Evaluate Sentiment Subjectivity:** Assess how opinion-driven vs. factual user feedback is.
- **Compare Text Polarity vs. Star Ratings:** Identify where written review polarity aligns with or diverges from `1–5` star ratings.
- **Extract Key Themes:** Pinpoint specific product strengths praised by satisfied users and recurring friction points reported in low-rated reviews.

---

## Dataset Summary
- **Source File:** `chatgpt_reviews.csv`
- **Raw Records:** 196,727 rows × 4 columns (`Review Id`, `Review`, `Ratings`, `Review Date`)
- **Cleaned Records:** 193,154 unique reviews (after removing 3,573 duplicate `Review Id` entries and filling 6 missing review texts)
- **Date Range:** July 25, 2023 – August 23, 2024
- **Rating Distribution:**
  - **5 Stars:** 76.52%
  - **4 Stars:** 11.61%
  - **3 Stars:** 4.10%
  - **2 Stars:** 1.69%
  - **1 Star:** 6.08%
  - **Mean Rating:** 4.51 / 5.00

---

## Methodology & Workflow
1. **Data Preparation & Cleaning:**
   - Standardized column names (`snake_case`), parsed `review_date` to datetime, enforced numeric `ratings`, handled missing text values, and deduplicated `review_id`.
   - Engineered helper features (`word_count`, `year_month`).
2. **Exploratory Data Analysis (EDA):**
   - Analyzed star-rating skew, review word-count distributions (median: 4 words, mean: 8.69 words), and monthly review volume vs. average rating trends.
3. **Sentiment Analysis (`TextBlob`):**
   - Computed **polarity** (`-1.0` to `+1.0`) and **subjectivity** (`0.0` to `1.0`) for each review.
   - Classified reviews into **Positive** (`polarity > 0.05`), **Neutral** (`-0.05 <= polarity <= 0.05`), and **Negative** (`polarity < -0.05`), then cross-tabulated against star ratings.
4. **Text & Keyword Extraction (`CountVectorizer` & `WordCloud`):**
   - Filtered domain stopwords and extracted top keywords in positive reviews (`4–5` stars) and recurring two-word phrases (bigrams) in critical reviews (`1–2` stars).

---

## Key Insights & Findings
- **Strong Overall Satisfaction:** **75.78%** of reviews express positive text sentiment (mean polarity: `0.448`), closely mirroring the `76.52%` share of 5-star ratings.
- **Short, Expressive Reviews:** Half of all reviews are **4 words or fewer**, with an average subjectivity score of **0.517**, indicating brief, opinion-led feedback.
- **Rating vs. Text Mismatches:** Around **20.58%** of reviews score as neutral text polarity—often brief statements (`"ok"`, `"good"`) or matter-of-fact bug reports inside `1–2` star ratings.
- **Top Positive Drivers (`4–5` Stars):** Users most frequently highlight utility and quality using terms such as *helpful* (11,022 mentions), *amazing* (8,412), *love* (8,323), *useful* (7,199), and *excellent* (6,024).
- **Top Critical Pain Points (`1–2` Stars):** Recurring bigrams point to technical and onboarding friction—specifically *doesn't work*, *try later*, *phone number* (verification issues), *error occurred*, and *wrong answer*.

---

## Recommendations & Next Steps
- **Prioritize Login & Reliability Fixes:** Resolving authentication/phone-number verification errors and server timeout prompts (`"error occurred"`, `"try later"`) directly addresses the most common 1–2 star complaints.
- **Model Upgrade (Future Work):** Rule-based lexicons like TextBlob can miss slang, emojis, and sarcasm in short app reviews; testing transformer-based sentiment models (e.g., RoBERTa) would improve nuance on edge cases.

---

## Tech Stack & How to Run
- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `textblob`, `scikit-learn`, `wordcloud`

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook chatgpt_review_analysis.ipynb