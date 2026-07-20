"""
C4RM Class 07 Homework
UNI: zy2775

All required homework functions are contained in this single file.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


# Question 1: qSLR1
def MyLM(formula, data):
    """
    Fit an ordinary least squares regression using Wilkinson formula notation.

    Parameters
    ----------
    formula : str
        A statsmodels formula such as "y ~ x".
    data : pandas.DataFrame
        Data containing the variables used in the formula.

    Returns
    -------
    statsmodels regression results
        The fitted OLS model.
    """
    fit = smf.ols(formula=formula, data=data).fit()
    return fit


# Question 2: qSLR2
def PlotSLRCI(fit, data):
    """
    Plot a simple linear regression and its 95% confidence interval.

    Parameters
    ----------
    fit : statsmodels regression results
        A fitted simple linear regression model.
    data : pandas.DataFrame
        The data used to fit the model.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the scatterplot, fitted line, and confidence limits.
    """
    y_name = fit.model.endog_names
    x_names = [name for name in fit.model.exog_names if name != "Intercept"]

    if len(x_names) != 1:
        raise ValueError("PlotSLRCI requires a simple regression with one predictor.")

    x_name = x_names[0]

    if x_name not in data.columns or y_name not in data.columns:
        raise ValueError(
            "The dependent and independent variables must be columns in data."
        )

    clean_data = data[[x_name, y_name]].dropna().sort_values(x_name)
    x_grid = np.linspace(
        clean_data[x_name].min(),
        clean_data[x_name].max(),
        200,
    )
    prediction_data = pd.DataFrame({x_name: x_grid})
    prediction = fit.get_prediction(prediction_data).summary_frame(alpha=0.05)

    fig, ax = plt.subplots()
    ax.scatter(
        clean_data[x_name],
        clean_data[y_name],
        label="Observed data",
    )
    ax.plot(
        x_grid,
        prediction["mean"],
        label="Fitted regression line",
    )
    ax.plot(
        x_grid,
        prediction["mean_ci_lower"],
        linestyle="--",
        label="Lower 95% confidence interval",
    )
    ax.plot(
        x_grid,
        prediction["mean_ci_upper"],
        linestyle="--",
        label="Upper 95% confidence interval",
    )
    ax.fill_between(
        x_grid,
        prediction["mean_ci_lower"].to_numpy(),
        prediction["mean_ci_upper"].to_numpy(),
        alpha=0.15,
    )

    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title("Simple Linear Regression with 95% Confidence Interval")
    ax.legend()
    plt.show()

    return ax


# Question 3: qTMat1
def TMAT1(vec1, vec2):
    """
    Create a row-normalized transition matrix from two state vectors.

    vec1 contains the starting states and vec2 contains the ending states.
    Rows represent starting states and columns represent ending states.
    """
    start = np.asarray(vec1).reshape(-1)
    end = np.asarray(vec2).reshape(-1)

    if len(start) != len(end):
        raise ValueError("vec1 and vec2 must have the same length.")

    states = np.union1d(start, end)
    mat = np.zeros((len(states), len(states)), dtype=float)

    for row_index, start_state in enumerate(states):
        row_mask = start == start_state
        row_total = np.sum(row_mask)

        if row_total == 0:
            continue

        for column_index, end_state in enumerate(states):
            mat[row_index, column_index] = (
                np.sum(row_mask & (end == end_state)) / row_total
            )

    return mat


# Question 4: qTMat2
def Forecast_nPeriod(vec, tmat, n):
    """
    Forecast a state vector n periods ahead using a transition matrix.
    """
    n_integer = int(n)
    if n_integer != n or n_integer < 0:
        raise ValueError("n must be a nonnegative integer.")

    state_vector = np.asarray(vec, dtype=float)
    transition_matrix = np.asarray(tmat, dtype=float)

    out = state_vector @ np.linalg.matrix_power(transition_matrix, n_integer)
    return out


# Question 5: qTMat2Bonus
def Forecast_nPeriod_Recursive(vec, mat, n):
    """
    Recursively forecast a state vector n periods ahead.
    """
    n_integer = int(n)
    if n_integer != n or n_integer < 0:
        raise ValueError("n must be a nonnegative integer.")

    state_vector = np.asarray(vec, dtype=float)
    transition_matrix = np.asarray(mat, dtype=float)

    if n_integer == 0:
        return state_vector

    return Forecast_nPeriod_Recursive(
        state_vector @ transition_matrix,
        transition_matrix,
        n_integer - 1,
    )


# Question 6: qBondDuration
def getBondDuration(y, face, couponRate, m, ppy=1):
    """
    Calculate the Macaulay duration of a coupon-paying bond.

    Parameters
    ----------
    y : float
        Annual yield to maturity.
    face : float
        Face value of the bond.
    couponRate : float
        Annual coupon rate.
    m : float
        Maturity in years.
    ppy : int, default 1
        Coupon payments per year.
    """
    ppy_integer = int(ppy)
    if ppy_integer != ppy or ppy_integer <= 0:
        raise ValueError("ppy must be a positive integer.")

    periods_float = m * ppy_integer
    periods = int(round(periods_float))
    if not np.isclose(periods_float, periods) or periods <= 0:
        raise ValueError("m * ppy must be a positive integer.")

    times_in_periods = np.arange(1, periods + 1)
    times_in_years = times_in_periods / ppy_integer

    coupon_payment = face * couponRate / ppy_integer
    cash_flows = np.full(periods, coupon_payment, dtype=float)
    cash_flows[-1] += face

    discount_factors = (1 + y / ppy_integer) ** times_in_periods
    present_values = cash_flows / discount_factors
    bond_price = np.sum(present_values)

    duration = np.sum(times_in_years * present_values) / bond_price
    return float(duration)


# Question 7: qGetReturnsLag
def getReturns(pricevec, lag=1):
    """
    Calculate simple returns using the selected lag.

    Return_t = Price_t / Price_(t-lag) - 1
    """
    lag_integer = int(lag)
    if lag_integer != lag or lag_integer <= 0:
        raise ValueError("lag must be a positive integer.")

    prices = np.asarray(pricevec, dtype=float).reshape(-1)

    if lag_integer >= len(prices):
        return np.array([], dtype=float)

    returns = prices[lag_integer:] / prices[:-lag_integer] - 1
    return returns


# Question 8: qVaR
def PercentVaR(r, alpha):
    """
    Return the positively stated historical percentage VaR and display a histogram.

    alpha is the confidence/risk level, such as 0.99.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    returns = np.asarray(r, dtype=float).reshape(-1)
    returns = returns[np.isfinite(returns)]

    if returns.size == 0:
        raise ValueError("r must contain at least one finite return.")

    plt.hist(returns, bins=50)
    plt.xlabel("Return")
    plt.ylabel("Frequency")
    plt.title("Histogram of Returns")
    plt.show()

    lower_tail_value = np.quantile(returns, 1 - alpha)
    out = abs(lower_tail_value)
    return float(out)


# Question 9: qES
def ES(losses, alpha=None, VaR=None):
    """
    Calculate Expected Shortfall from positively stated loss values.

    Supply either alpha (for example, 0.99) or a VaR threshold.
    """
    loss_values = np.asarray(losses, dtype=float).reshape(-1)
    loss_values = loss_values[np.isfinite(loss_values)]

    if loss_values.size == 0:
        raise ValueError("losses must contain at least one finite value.")

    if VaR is None:
        if alpha is None:
            raise ValueError("Either alpha or VaR must be provided.")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1.")

        VaR = np.quantile(loss_values, alpha)

    tail_losses = loss_values[loss_values >= VaR]

    if tail_losses.size == 0:
        return np.nan

    out = tail_losses.mean()
    return float(out)
