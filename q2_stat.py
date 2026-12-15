#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, chi2_contingency
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score



def mcnemar_test(file_a, file_b):
    a = pd.read_csv(file_a).iloc[:, 0].values == y_true
    b = pd.read_csv(file_b).iloc[:, 0].values == y_true
    table = [[np.sum(a & b),  np.sum(a & ~b)],
             [np.sum(~a & b), np.sum(~a & ~b)]]
    res = mcnemar(table, exact=False, correction=True)
    return table, res.statistic, res.pvalue



def table_to_latex(result, name_a, name_b):
    """Return the 2x2 table as a LaTeX tabular for the report."""
    return (
        "\\begin{tabular}{lcc}\n"
        "\\toprule\n"
        f" & {name_b} correct & {name_b} wrong \\\\\n"
        "\\midrule\n"
        f"{name_a} correct & {result['n11']} & {result['n10']} \\\\\n"
        f"{name_a} wrong & {result['n01']} & {result['n00']} \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}"
    )

def load_pred(path):
    pred = pd.read_csv(path).iloc[:, 0].values  
    assert len(pred) == len(y_true)
    return pred

if __name__ == "__main__":
    # True labels come from the saved test split; predictions were made in the same row order.
    test_df = pd.read_csv("test.csv")
    y_true = test_df['source'].values
    sentiment = test_df['Sentiment'].values



    for other in ["rf", "gb_ct"]:
        table, stat, p = mcnemar_test("data/y_pred_ct.csv", f"data/y_pred_{other}.csv")
        print(f"tree vs {other}: {table}, chi2 = {stat:.3f}, p = {p:.4g}, significant at 0.01: {p < 0.01}")


    correct = load_pred('data/y_pred_rf.csv') == y_true
    tab =pd.crosstab(pd.Series(sentiment, name="sentiment"), pd.Series(correct, name="correct"))
    print(tab)
    print(tab.div(tab.sum(axis=1), axis=0))   

    chi2, p, dof, _ = chi2_contingency(tab)
    print(f"chi2 = {chi2:.3f}, p = {p:.4g}, significant at 0.01: {p < 0.01}")


    pred = load_pred('data/y_pred_rf.csv')
    for sent in ['POS', 'NEG']:
        m = sentiment == sent
        print(sent, m.sum(), round(accuracy_score(y_true[m], pred[m]), 3),
          round(precision_score(y_true[m], pred[m]), 3),
          round(recall_score(y_true[m], pred[m]), 3),
          round(f1_score(y_true[m], pred[m]), 3))


# In[ ]:




