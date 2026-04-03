# Problem understanding — Bank Marketing (term deposit)

## Business problem (plain language)

A Portuguese bank runs **telephone marketing campaigns** to sell **term deposits** (fixed-term savings products). Each row in the dataset is one **contact** with a client. The bank wants to know **which clients are likely to subscribe** so it can **prioritize calls**, **reduce costs**, and **improve conversion** without contacting everyone blindly.

## Objective

Build a **binary classifier** that predicts whether the client will subscribe to a term deposit (`y` = **yes** / **no**), using client demographics, account flags, and campaign history.

## Problem statement

- **Input:** Features describing the client and the current (and past) campaign(s).
- **Output:** Probability and/or class label for **subscription (yes)** vs **non-subscription (no)**.
- **Type:** Supervised classification with **imbalanced** classes (typically many more “no” than “yes”).

## Success metrics

| Metric | What it measures | Why it matters here |
|--------|------------------|---------------------|
| **Accuracy** | Share of correct predictions | Easy to interpret; can be misleading if classes are imbalanced. |
| **Precision** | Of predicted “yes”, how many are truly “yes” | Important if **false positives** (predicting subscribe when they won’t) waste call center time. |
| **Recall** | Of actual “yes”, how many we catch | Important if **missing** a real subscriber means **lost revenue**. |
| **F1-score** | Harmonic mean of precision and recall | Single score when you need balance between the two. |
| **ROC-AUC** | Ability to rank positives above negatives across thresholds | Good for **comparing models** and **threshold tuning** independent of a single cutoff. |

For imbalanced marketing data, **ROC-AUC** and **F1** (with **precision/recall** reported together) are usually more informative than accuracy alone.

## Key column semantics (especially campaign fields)

- **`pdays`:** Number of days since the client was contacted in a **previous** campaign. **`999` in some UCI variants** means “not previously contacted”; **this dataset uses `-1`** for that meaning (check your file’s dictionary). It encodes **recency of prior engagement**.
- **`previous`:** How many times the client was contacted **before** this campaign. Captures **prior exposure / persistence**.
- **`poutcome`:** Outcome of the **previous** campaign (e.g. failure, success, unknown). Captures **past responsiveness**.
- **`y`:** **Target** — whether the client subscribed to a term deposit (**yes** / **no**).

---

*This document aligns with the UCI “Bank Marketing” dataset description and the preprocessing in this repository.*
