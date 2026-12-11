import numpy as np
from scipy import stats


def discount_spend_difference_test(cursor, alpha=0.05):
    cursor.execute("SELECT total_spend, discount_applied FROM Orders")
    rows = cursor.fetchall()

    if not rows:
        raise ValueError("No data found!")

    discount_spend = np.array([spend for spend, discount in rows if discount == 1])
    without_discount_spend = np.array([spend for spend, discount in rows if discount == 0])

    discount_mean = discount_spend.mean()
    without_discount_mean = without_discount_spend.mean()

    _, p_levene = stats.levene(discount_spend, without_discount_spend)
    has_equal_var = p_levene >= alpha
    t_stat, p_value = stats.ttest_ind(discount_spend, without_discount_spend, equal_var=has_equal_var)

    h0_rejected = bool(p_value < alpha)
    print("----- HYPOTHESIS TEST RESULTS -----")
    print("H0: Spend means are the same")
    print("H1: Spend means are different")
    if h0_rejected:
        comment = "Reject null hypothesis.\nThere is a significant difference between the mean spend of customers with and without a discount."
    else:
        comment = "Fail to reject null hypothesis.\nThere is no significant difference between the mean spend of customers with and without a discount."

    return {
        "Customers with discount mean": round(float(discount_mean), 2),
        "Customers without discount mean": round(float(without_discount_mean), 2),
        "t-statistic": round(float(t_stat), 4),
        "p-value": float(p_value),
        "p_levene": float(p_levene),
        "h0_rejected": h0_rejected,
        "Comment": comment
    }
