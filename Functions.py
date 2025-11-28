import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import vectorbt as vbt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore')

####### ---------------- Fetch Data from Tiingo FX API ---------------- #######
def fetch_chunk(API_KEY, TICKER, START_DATE, END_DATE):
    """
    Fetch a chunk of 1-minute interval data for a given ticker symbol from the Tiingo FX API.

    Parameters
    ----------
    API_KEY : str
        Your Tiingo API access token.
    TICKER : str
        The ticker symbol for the currency pair or asset (e.g., 'btcusd').
    START_DATE : str
        The start date for data retrieval in 'YYYY-MM-DD' format.
    END_DATE : str
        The end date for data retrieval in 'YYYY-MM-DD' format.

    Returns
    -------
    list
        A list of JSON objects, each representing a 1-minute bar of FX price data between START_DATE and END_DATE.
    """
    url = f"https://api.tiingo.com/tiingo/fx/{TICKER}/prices"
    params = {
        "token": API_KEY,
        "startDate": START_DATE,
        "endDate": END_DATE,
        "resampleFreq": "15min"
    }
    r = requests.get(url, params=params)
    return r.json()

####### ---------------- Plot Walk Forward Analysis ---------------- #######
def plot_flow_bar(data, lookback_bars, validation_bars, testing_bars, step_size=None, fig_width=850):
    """
    Plot walk-forward analysis windows using Plotly as horizontal bars (Gantt-style).
    Steps by testing_bars by default to ensure no gaps between test windows.

    Parameters:
    -----------
    data : pd.DataFrame or pd.Series
        The time series data with datetime index
    lookback_bars : int
        Number of bars for training window
    validation_bars : int
        Number of bars for validation window
    testing_bars : int
        Number of bars for testing window
    step_size : int, optional
        Step size between folds. If None, uses testing_bars to ensure non-overlapping test sets.
    """
    # Default: step by testing window size to avoid gaps
    if step_size is None:
        step_size = testing_bars

    # Calculate how many folds we can fit
    # Allow the last fold to extend to the end, so we only need validation_bars minimum
    max_start = len(data) - validation_bars + 1

    # Generate fold start positions
    fold_starts = list(range(lookback_bars, max_start, step_size))

    if len(fold_starts) == 0:
        print("Warning: No valid folds can be created with the given parameters.")
        return None

    fig = go.Figure()
    data_index = data.index

    # Add invisible trace to set up axes
    fig.add_trace(go.Scatter(
        x=[data_index[0], data_index[-1]],
        y=[-1, len(fold_starts) + 1],
        mode='markers',
        marker=dict(size=0, opacity=0),
        showlegend=False,
        hoverinfo='skip'
    ))

    for i, val_start_idx in enumerate(fold_starts):
        fold_num = len(fold_starts) - i
        y_center = fold_num
        y_bottom = fold_num - 0.5
        y_top = fold_num + 0.5

        # Training
        train_start_idx = val_start_idx - lookback_bars
        train_end_idx = val_start_idx

        if train_start_idx >= 0 and train_end_idx > train_start_idx:
            train_x0 = data_index[train_start_idx]
            train_x1 = data_index[train_end_idx - 1]

            fig.add_shape(
                type="rect",
                x0=train_x0,
                y0=y_bottom,
                x1=train_x1,
                y1=y_top,
                fillcolor='rgba(0, 128, 0, 0.7)',
                line=dict(color='black', width=0.5),
                layer='below'
            )

            train_x_center = train_x0 + (train_x1 - train_x0) / 2
            fig.add_trace(go.Scatter(
                x=[train_x_center],
                y=[y_center],
                mode='markers',
                marker=dict(size=0, opacity=0),
                showlegend=False,
                hovertemplate=f'<b>Fold {fold_num} - Training</b><br>' +
                            f'Start: {train_x0}<br>' +
                            f'End: {train_x1}<br>' +
                            f'Duration: {train_end_idx - train_start_idx} bars<extra></extra>',
                hoverinfo='text'
            ))

        # Validation
        val_end_idx = val_start_idx + validation_bars
        if val_end_idx <= len(data_index) and val_end_idx > val_start_idx:
            val_x0 = data_index[val_start_idx]
            val_x1 = data_index[val_end_idx - 1]

            fig.add_shape(
                type="rect",
                x0=val_x0,
                y0=y_bottom,
                x1=val_x1,
                y1=y_top,
                fillcolor='rgba(255, 255, 0, 0.7)',
                line=dict(color='black', width=0.5),
                layer='below'
            )

            val_x_center = val_x0 + (val_x1 - val_x0) / 2
            fig.add_trace(go.Scatter(
                x=[val_x_center],
                y=[y_center],
                mode='markers',
                marker=dict(size=0, opacity=0),
                showlegend=False,
                hovertemplate=f'<b>Fold {fold_num} - Validation</b><br>' +
                            f'Start: {val_x0}<br>' +
                            f'End: {val_x1}<br>' +
                            f'Duration: {val_end_idx - val_start_idx} bars<extra></extra>',
                hoverinfo='text'
            ))

        # Testing
        test_start_idx = val_end_idx
        # For the last fold, extend testing to the end of the dataframe
        is_last_fold = (i == len(fold_starts) - 1)
        if is_last_fold:
            test_end_idx = len(data_index)  # Extend to end of dataframe
        else:
            test_end_idx = val_end_idx + testing_bars

        if test_end_idx <= len(data_index) and test_end_idx > test_start_idx:
            test_x0 = data_index[test_start_idx]
            test_x1 = data_index[test_end_idx - 1]

            fig.add_shape(
                type="rect",
                x0=test_x0,
                y0=y_bottom,
                x1=test_x1,
                y1=y_top,
                fillcolor='rgba(255, 0, 0, 0.7)',
                line=dict(color='black', width=0.5),
                layer='below'
            )

            test_x_center = test_x0 + (test_x1 - test_x0) / 2
            fig.add_trace(go.Scatter(
                x=[test_x_center],
                y=[y_center],
                mode='markers',
                marker=dict(size=0, opacity=0),
                showlegend=False,
                hovertemplate=f'<b>Fold {fold_num} - Testing</b><br>' +
                            f'Start: {test_x0}<br>' +
                            f'End: {test_x1}<br>' +
                            f'Duration: {test_end_idx - test_start_idx} bars<extra></extra>',
                hoverinfo='text'
            ))

    # Why does the long test bar start at the start of validation not test?
    # Because we're summarizing the total "out-of-training" period: validation+test.
    # If you want the bottom bar to show only all the concatenated test periods (strictly the union of test windows),
    # you must start from the first test_start_idx, not first validation.
    # 
    # So, we should reimplement this part. Let's clarify:

    if len(fold_starts) > 0:
        # The first test window always starts right after first validation: first_test_start_idx = fold_starts[0] + validation_bars
        first_test_start_idx = fold_starts[0] + validation_bars
        # Last test window extends to the end of the dataframe
        last_test_end_idx = len(data_index)

        if last_test_end_idx <= len(data_index) and first_test_start_idx < len(data_index):
            bottom_bar_x0 = data_index[first_test_start_idx]
            bottom_bar_x1 = data_index[last_test_end_idx - 1]

            fig.add_shape(
                type="rect",
                x0=bottom_bar_x0,
                y0=-0.5,
                x1=bottom_bar_x1,
                y1=0.5,
                fillcolor='rgba(139, 0, 0, 0.7)',
                line=dict(color='white', width=0.5),
                layer='below'
            )

            # Calculate center value of the test-only bar for hover
            center_idx = first_test_start_idx + (last_test_end_idx - first_test_start_idx) // 2
            if center_idx >= len(data_index):
                center_idx = len(data_index) - 1
            bottom_x_center = data_index[center_idx]

            fig.add_trace(go.Scatter(
                x=[bottom_x_center],
                y=[0],
                mode='markers',
                marker=dict(size=0, opacity=0),
                showlegend=False,
                hovertemplate=f'<b>Testing Period (All Folds)</b><br>' +
                            f'Start: {bottom_bar_x0}<br>' +
                            f'End: {bottom_bar_x1}<br>' +
                            f'Total Duration: {last_test_end_idx - first_test_start_idx} bars<extra></extra>',
                hoverinfo='text'
            ))

    fig.update_layout(
        title='Walk-Forward Analysis Windows',
        xaxis_title='Time',
        yaxis_title='Fold Number',
        height=max(400, len(fold_starts) * 60),
        width=fig_width,
        hovermode='closest',
        template='plotly_dark',
        yaxis=dict(
            tickmode='linear',
            tick0=1,
            dtick=1,
            range=[-1, len(fold_starts) + 1],  # Include bottom bar at y=-0.5 to 0.5
            showgrid=True,
            gridcolor='rgba(255, 255, 255, 0.1)',
            gridwidth=0.5
        ),
        xaxis=dict(
            type='date',
            showgrid=True,
            gridcolor='rgba(255, 255, 255, 0.1)',
            gridwidth=0.5
        ),
        showlegend=False
    )

    fig.add_annotation(
        x=0.98, y=0.98,
        xref='paper', yref='paper',
        text='<b>Legend:</b><br>🟢 Training<br>🟡 Validation<br>🔴 Testing',
        showarrow=False,
        align='right',
        bgcolor='rgba(0, 0, 0, 0.7)',
        bordercolor='white',
        borderwidth=1
    )

    print(f"Number of folds created: {len(fold_starts)}")
    print(f"Fold starts: {fold_starts}")
    return fig

####### ---------------- Walk Forward Split ---------------- #######
def walk_forward_split(data, lookback_bars, validation_bars, testing_bars, step_size=None):
    """
    Generator function that yields training, validation, and testing indices for walk-forward analysis.
    
    Parameters:
    -----------
    data : pd.DataFrame or pd.Series
        The time series data with datetime index
    lookback_bars : int
        Number of bars for training window
    validation_bars : int
        Number of bars for validation window
    testing_bars : int
        Number of bars for testing window
    step_size : int, optional
        Step size between folds. If None, uses testing_bars to ensure non-overlapping test sets.
    
    Yields:
    -------
    fold_num : int
        Fold number (starting from 1)
    train_idx : slice or array
        Indices for training data
    val_idx : slice or array
        Indices for validation data
    test_idx : slice or array
        Indices for testing data
    train_data : pd.DataFrame or pd.Series
        Training data subset
    val_data : pd.DataFrame or pd.Series
        Validation data subset
    test_data : pd.DataFrame or pd.Series
        Testing data subset
    """
    # Default: step by testing window size to avoid gaps
    if step_size is None:
        step_size = testing_bars
    
    # Calculate how many folds we can fit
    # Allow the last fold to extend to the end, so we only need validation_bars minimum
    max_start = len(data) - validation_bars + 1
    
    # Generate fold start positions - step by step_size (testing_bars by default)
    # start_idx represents where validation begins (after training)
    fold_starts = list(range(lookback_bars, max_start, step_size))
    
    if len(fold_starts) == 0:
        print("Warning: No valid folds can be created with the given parameters.")
        return
    
    # Yield each fold
    for fold_num, val_start_idx in enumerate(fold_starts, start=1):
        # Training window (before validation)
        train_start_idx = val_start_idx - lookback_bars
        train_end_idx = val_start_idx
        
        # Validation window (between training and testing)
        val_end_idx = val_start_idx + validation_bars
        
        # Testing window (after validation)
        test_start_idx = val_end_idx
        
        # For the last fold, extend testing to the end of the dataframe
        is_last_fold = (fold_num == len(fold_starts))
        if is_last_fold:
            test_end_idx = len(data)  # Extend to end of dataframe
        else:
            test_end_idx = val_end_idx + testing_bars
        
        # Create index slices
        train_idx = slice(train_start_idx, train_end_idx)
        val_idx = slice(val_start_idx, val_end_idx)
        test_idx = slice(test_start_idx, test_end_idx)
        
        # Extract data subsets
        train_data = data.iloc[train_idx]
        val_data = data.iloc[val_idx]
        test_data = data.iloc[test_idx]
        
        yield fold_num, train_idx, val_idx, test_idx, train_data, val_data, test_data

####### ---------------- Build Features ---------------- #######
def build_features(df):
    """
    Build feature matrix from PLN/USD data (using columns of df_combined) and
    append feature columns to original dataframe, keeping all original columns.

    Features Added:
    - 1, 3, 5-bar log returns (close_US)
    - SMA diff (20 vs 100) on close_US
    - Rolling volatility (20) on close_US
    - RSI (7, 14, 21) and their various MA/DIFFs on close_US and close
    - 1-bar log return for close (PLN)
    - ATR (14): (high - low) / close, rolling mean for PLN
    - MA diff (20 vs 100) for close (PLN)
    - Rolling volatility (20) on close (PLN)
    - Rolling beta/residual between PLN returns and USD returns

    Returns:
    --------
    pd.DataFrame with all original columns and feature columns, same index as df.
    """
    df = df.copy()  # keep original columns

    def calc_rsi(series, window):
        delta = series.diff()
        up = delta.clip(lower=0)
        down = -delta.clip(upper=0)
        ma_up = up.rolling(window=window, min_periods=window).mean()
        ma_down = down.rolling(window=window, min_periods=window).mean()
        rs = ma_up / (ma_down + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    rsi_windows = [7, 14, 21]

    # USD features (from *_US columns)
    usd_close = df['close_US']
    usd_log_ret = np.log(usd_close / usd_close.shift(1))
    df['usd_ret_1'] = usd_log_ret
    df['usd_ret_3'] = usd_log_ret.rolling(3).sum()
    df['usd_ret_5'] = usd_log_ret.rolling(5).sum()
    sma_20_usd = usd_close.rolling(20).mean()
    sma_100_usd = usd_close.rolling(100).mean()
    df['usd_sma_diff'] = (sma_20_usd - sma_100_usd) / sma_100_usd
    df['usd_vol'] = usd_log_ret.rolling(20).std()

    # RSI for close_US
    for win in rsi_windows:
        rsi_name = f'usd_rsi_{win}'
        df[rsi_name] = calc_rsi(usd_close, win)
    # RSI MA diff/ratios for close_US
    df['usd_rsi_7_14_diff'] = df['usd_rsi_7'] - df['usd_rsi_14']
    df['usd_rsi_7_21_diff'] = df['usd_rsi_7'] - df['usd_rsi_21']
    df['usd_rsi_14_21_diff'] = df['usd_rsi_14'] - df['usd_rsi_21']
    df['usd_rsi_7_14_ratio'] = df['usd_rsi_7'] / (df['usd_rsi_14'] + 1e-8)
    df['usd_rsi_7_21_ratio'] = df['usd_rsi_7'] / (df['usd_rsi_21'] + 1e-8)
    df['usd_rsi_14_21_ratio'] = df['usd_rsi_14'] / (df['usd_rsi_21'] + 1e-8)

    # PLN features
    pln_close = df['close']
    pln_log_ret = np.log(pln_close / pln_close.shift(1))
    df['pln_ret_1'] = pln_log_ret
    if 'high' in df.columns and 'low' in df.columns:
        atr = (df['high'] - df['low']).rolling(14).mean()
        df['pln_atr'] = atr / pln_close
    else:
        df['pln_atr'] = pln_log_ret.rolling(14).std()
    sma_20_pln = pln_close.rolling(20).mean()
    sma_100_pln = pln_close.rolling(100).mean()
    df['pln_sma_diff'] = (sma_20_pln - sma_100_pln) / sma_100_pln
    df['pln_vol'] = pln_log_ret.rolling(20).std()

    # RSI for close
    for win in rsi_windows:
        rsi_name = f'pln_rsi_{win}'
        df[rsi_name] = calc_rsi(pln_close, win)
    # RSI MA diff/ratios for close
    df['pln_rsi_7_14_diff'] = df['pln_rsi_7'] - df['pln_rsi_14']
    df['pln_rsi_7_21_diff'] = df['pln_rsi_7'] - df['pln_rsi_21']
    df['pln_rsi_14_21_diff'] = df['pln_rsi_14'] - df['pln_rsi_21']
    df['pln_rsi_7_14_ratio'] = df['pln_rsi_7'] / (df['pln_rsi_14'] + 1e-8)
    df['pln_rsi_7_21_ratio'] = df['pln_rsi_7'] / (df['pln_rsi_21'] + 1e-8)
    df['pln_rsi_14_21_ratio'] = df['pln_rsi_14'] / (df['pln_rsi_21'] + 1e-8)

    # Rolling regression: PLN returns on USD returns
    window = 60
    beta = pd.Series(index=df.index, dtype=float)
    residual = pd.Series(index=df.index, dtype=float)
    for i in range(window, len(df)):
        y = pln_log_ret.iloc[i-window:i].values
        x = usd_log_ret.iloc[i-window:i].values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() > 10:
            x_clean = x[mask]
            y_clean = y[mask]
            if len(x_clean) > 0 and x_clean.std() > 1e-8:
                beta_val = np.cov(y_clean, x_clean)[0,1] / np.var(x_clean)
                alpha = y_clean.mean() - beta_val * x_clean.mean()
                beta.iloc[i] = beta_val
                if not np.isnan(usd_log_ret.iloc[i]):
                    residual.iloc[i] = pln_log_ret.iloc[i] - (alpha + beta_val * usd_log_ret.iloc[i])
    df['beta'] = beta
    df['residual'] = residual
    df['residual_zscore'] = residual.rolling(window).apply(
        lambda x: (x.iloc[-1] - x.mean()) / x.std() if x.std() > 1e-8 else 0
    )
    return df

####### ---------------- Build Target ---------------- #######
def build_target(df_eur_pln, threshold):
    """
    Build 3-class target based on forward-looking log return and threshold.
    
    Target at time t is based on log return from t to t+1:
    - +1 if log_ret_{t+1} > +threshold (long)
    - -1 if log_ret_{t+1} < -threshold (short)
    - 0 if |log_ret_{t+1}| <= threshold (flat)
    
    Parameters:
    -----------
    df_eur_pln : pd.DataFrame
        EUR/PLN data with 'close' column
    threshold : float
        Threshold for classification
    
    Returns:
    --------
    pd.Series with target values (-1, 0, +1), aligned with input index
    """
    close = df_eur_pln['close']
    # Forward return: log(close_{t+1} / close_t)
    log_ret_fwd = np.log(close.shift(-1) / close)
    
    # Classify based on threshold
    target = pd.Series(0, index=close.index, dtype=int)
    target[log_ret_fwd > threshold] = 1
    target[log_ret_fwd < -threshold] = -1
    
    # Last row will be NaN (no forward return), set to 0
    target.iloc[-1] = 0
    
    return target

####### ---------------- Prepare Training Data ---------------- #######
def prepare_training_data(data, target, selected_features, allowed_trading_mask):
    """
    Prepare training data by filtering, removing NaNs, and scaling.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Full dataframe with features
    target : pd.Series
        Target values
    selected_features : list
        List of feature column names to use
    allowed_trading_mask : pd.Series or array
        Boolean mask for allowed trading periods
    
    Returns:
    --------
    X : np.ndarray
        Scaled feature matrix
    y : np.ndarray
        Target array
    indices : pd.Index
        Valid indices after filtering
    scaler : StandardScaler
        Fitted scaler
    numeric_features : list
        List of numeric feature column names actually used
    """
    # Filter to allowed trading periods
    mask = allowed_trading_mask.values if hasattr(allowed_trading_mask, 'values') else allowed_trading_mask
    
    # Filter out non-numeric columns (like 'allowed_trading' which is boolean)
    numeric_features = [col for col in selected_features if col != 'allowed_trading' and data[col].dtype in ['float64', 'float32', 'int64', 'int32']]
    
    if len(numeric_features) == 0:
        return None, None, None, None, []
    
    # Get features and targets
    X = data[numeric_features].values[mask].astype(np.float64)
    y = target.values[mask].astype(np.float64)
    
    # Remove rows with NaN
    valid = ~(np.isnan(y) | np.isnan(X).any(axis=1))
    X = X[valid]
    y = y[valid]
    
    if len(X) == 0:
        return None, None, None, None, numeric_features
    
    # Check if we have at least 2 classes
    if len(np.unique(y)) < 2:
        return None, None, None, None, numeric_features
    
    # Get valid indices
    indices = data.index[mask][valid]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, indices, scaler, numeric_features

####### ---------------- Calculate Strategy Returns ---------------- #######
def calculate_strategy_returns(predictions, trade_indices, close_prices):
    """
    Calculate strategy returns from predictions.
    
    Parameters:
    -----------
    predictions : np.ndarray
        Model predictions (-1, 0, +1)
    trade_indices : pd.Index
        Indices where trading is allowed
    close_prices : pd.Series
        Close prices aligned with trade_indices
    
    Returns:
    --------
    strategy_returns : pd.Series
        Strategy returns
    total_return : float
        Total cumulative return
    """
    # Create signals
    signals = pd.Series(0, index=trade_indices)
    signals[predictions == 1] = 1
    signals[predictions == -1] = -1
    
    # Calculate forward returns: return from t to t+1
    close = close_prices.loc[trade_indices]
    forward_returns = (close.shift(-1) / close - 1).fillna(0)
    
    # Apply signals: signal at time t applies to return from t to t+1
    strategy_returns = signals * forward_returns
    
    # Calculate total return
    total_return = (1 + strategy_returns).prod() - 1
    
    # Check for valid return
    if np.isnan(total_return) or np.isinf(total_return):
        return None, None
    
    return strategy_returns, total_return

####### ---------------- Calculate Strategy Returns with VectorBT ---------------- #######
def calculate_strategy_returns_vbt(predictions, trade_indices, close_prices, init_cash=100000):
    """
    Calculate strategy returns using vectorbt.
    
    Parameters:
    -----------
    predictions : np.ndarray
        Model predictions (-1, 0, +1)
    trade_indices : pd.Index
        Indices where trading is allowed
    close_prices : pd.Series
        Close prices aligned with trade_indices
    init_cash : float
        Initial capital
    
    Returns:
    --------
    pf : vbt.Portfolio
        VectorBT portfolio object with all metrics
    """
    # Create signals series
    signals = pd.Series(predictions, index=trade_indices)
    close = close_prices.loc[trade_indices]
    
    # Create entry/exit signals for vectorbt
    # Long entries: signal changes to +1
    # Long exits: signal changes from +1 to something else
    # Short entries: signal changes to -1
    # Short exits: signal changes from -1 to something else
    
    long_entries = (signals == 1) & (signals.shift(1) != 1)
    long_exits = (signals != 1) & (signals.shift(1) == 1)
    short_entries = (signals == -1) & (signals.shift(1) != -1)
    short_exits = (signals != -1) & (signals.shift(1) == -1)
    
    # Create portfolio using vectorbt
    pf = vbt.Portfolio.from_signals(
        close=close,
        entries=long_entries,
        exits=long_exits,
        short_entries=short_entries,
        short_exits=short_exits,
        init_cash=init_cash,
        freq='15min',
        sl_stop=None,
        tp_stop=None
    )
    
    return pf

####### ---------------- Train and Evaluate Model ---------------- #######
def train_and_evaluate_model(train_data, val_data, selected_features, threshold, 
                             penalty='l2', C=1.0, l1_ratio=None, verbose=False):
    """
    Train a logistic regression model and evaluate it on train and validation sets.
    
    Parameters:
    -----------
    train_data : pd.DataFrame
        Training data
    val_data : pd.DataFrame
        Validation data
    selected_features : list
        List of feature column names
    threshold : float
        Target threshold
    penalty : str
        Regularization penalty ('l1', 'l2', 'elasticnet')
    C : float
        Regularization strength
    l1_ratio : float, optional
        L1 ratio for elasticnet (required if penalty='elasticnet')
    verbose : bool
        Whether to print debug information
    
    Returns:
    --------
    dict with keys: 'train_return', 'val_return', 'score', 'success'
    """
    try:
        # Build targets
        train_target = build_target(train_data, threshold)
        val_target = build_target(val_data, threshold)
        
        # Prepare training data (returns scaled features and numeric_features)
        X_train_scaled, y_train, train_indices, scaler, numeric_features = prepare_training_data(
            train_data, train_target, selected_features, train_data['allowed_trading']
        )
        
        if X_train_scaled is None:
            if verbose:
                print(f"      Failed: No valid training data")
            return {'success': False, 'reason': 'no_train_data'}
        
        # Prepare validation data - need to use training scaler and same features
        val_mask = val_data['allowed_trading'].values
        
        X_val_raw = val_data[numeric_features].values[val_mask].astype(np.float64)
        y_val_raw = val_target.values[val_mask].astype(np.float64)
        
        # Remove rows with NaN
        val_valid = ~(np.isnan(y_val_raw) | np.isnan(X_val_raw).any(axis=1))
        X_val_raw = X_val_raw[val_valid]
        y_val = y_val_raw[val_valid]
        
        if len(X_val_raw) == 0:
            if verbose:
                print(f"      Failed: No valid validation data")
            return {'success': False, 'reason': 'no_val_data'}
        
        # Check if we have at least 2 classes
        if len(np.unique(y_val)) < 2:
            if verbose:
                print(f"      Failed: Insufficient classes in validation")
            return {'success': False, 'reason': 'insufficient_val_classes'}
        
        # Get valid indices
        val_indices = val_data.index[val_mask][val_valid]
        
        # Scale validation data using training scaler
        X_val_scaled = scaler.transform(X_val_raw)
        
        # Train model
        solver = 'saga' if penalty in ['l1', 'elasticnet'] else 'lbfgs'
        lr_params = {
            'penalty': penalty,
            'C': C,
            'solver': solver,
            'max_iter': 1000,
            'random_state': 42,
            'multi_class': 'multinomial'
        }
        
        if penalty == 'elasticnet':
            if l1_ratio is None:
                return {'success': False, 'reason': 'missing_l1_ratio'}
            lr_params['l1_ratio'] = l1_ratio
        
        lr = LogisticRegression(**lr_params)
        lr.fit(X_train_scaled, y_train)
        
        # Get predictions
        train_pred = lr.predict(X_train_scaled)
        val_pred = lr.predict(X_val_scaled)
        
        # Calculate returns
        train_returns, train_total_return = calculate_strategy_returns(
            train_pred, train_indices, train_data['close']
        )
        
        if train_returns is None:
            if verbose:
                print(f"      Failed: Invalid train returns")
            return {'success': False, 'reason': 'invalid_train_returns'}
        
        val_returns, val_total_return = calculate_strategy_returns(
            val_pred, val_indices, val_data['close']
        )
        
        if val_returns is None:
            if verbose:
                print(f"      Failed: Invalid val returns")
            return {'success': False, 'reason': 'invalid_val_returns'}
        
        # Calculate score
        if train_total_return > 0 and val_total_return > 0:
            diff = abs(val_total_return - train_total_return)
            score = val_total_return - diff  # Reward high val return and low diff
        elif train_total_return > 0 and val_total_return <= 0:
            score = train_total_return - abs(val_total_return)  # Penalize negative val
        elif train_total_return <= 0 and val_total_return > 0:
            score = val_total_return  # Prefer positive val even if train negative
        else:
            score = max(train_total_return, val_total_return) - abs(val_total_return - train_total_return)
        
        return {
            'success': True,
            'train_return': train_total_return,
            'val_return': val_total_return,
            'score': score,
            'model': lr,
            'scaler': scaler
        }
        
    except Exception as e:
        if verbose:
            print(f"      Exception: {type(e).__name__}: {str(e)[:100]}")
        return {'success': False, 'reason': f'exception: {type(e).__name__}'}

####### ---------------- Run Walk-Forward Optimization ---------------- #######
def run_walk_forward_optimization(
    df_data,
    main_cols,
    feature_subsets,
    target_thresholds,
    lr_penalties,
    lr_c_values,
    lr_l1_ratios,
    training_bars,
    validation_bars,
    testing_bars,
    step_size=None,
    transaction_cost=0.0,
    verbose=True
):
    """
    Run walk-forward optimization for logistic regression trading strategy.
    
    Parameters:
    -----------
    df_data : pd.DataFrame
        Data with features, 'close', 'allowed_trading', 'close_position' columns
    main_cols : list
        Base columns to always include
    feature_subsets : dict
        Dictionary of feature subset names to feature lists
    target_thresholds : list
        List of threshold values for target building
    lr_penalties : list
        List of regularization penalties ('l1', 'l2', 'elasticnet')
    lr_c_values : list
        List of C values for logistic regression
    transaction_cost : float
        Transaction cost as a fraction (e.g., 0.00008 for 0.008%)
    lr_l1_ratios : list
        List of l1_ratio values for elasticnet
    training_bars : int
        Number of bars for training window
    validation_bars : int
        Number of bars for validation window
    testing_bars : int
        Number of bars for testing window
    step_size : int, optional
        Step size between folds (default: testing_bars)
    verbose : bool
        Whether to print progress
    
    Returns:
    --------
    list of dict
        Results for each fold with keys:
        - fold, params, total_return, sharpe, win_rate, num_trades
        - bh_return, test_signals, test_returns, test_bh_returns, test_indices
    """
    fold_results = []
    
    # Calculate total combinations
    if isinstance(feature_subsets, dict):
        num_feature_subsets = len(feature_subsets)
    else:
        num_feature_subsets = 1
        feature_subsets = {'all_features': feature_subsets}
    
    non_elasticnet_penalties = [p for p in lr_penalties if p != 'elasticnet']
    non_elasticnet_combinations = num_feature_subsets * len(target_thresholds) * len(non_elasticnet_penalties) * len(lr_c_values)
    elasticnet_combinations = num_feature_subsets * len(target_thresholds) * len(lr_l1_ratios) * len(lr_c_values) if 'elasticnet' in lr_penalties else 0
    total_combinations = non_elasticnet_combinations + elasticnet_combinations
    
    for fold_num, train_idx, val_idx, test_idx, train_data, val_data, test_data in \
        walk_forward_split(df_data, training_bars, validation_bars, testing_bars, step_size):
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"Fold {fold_num}:")
            print(f"  Train: {df_data.index[train_idx.start]} to {df_data.index[train_idx.stop-1]} ({len(train_data)} bars)")
            print(f"  Val:   {df_data.index[val_idx.start]} to {df_data.index[val_idx.stop-1]} ({len(val_data)} bars)")
            print(f"  Test:  {df_data.index[test_idx.start]} to {df_data.index[test_idx.stop-1]} ({len(test_data)} bars)")
            print(f"{'='*80}")
        
        # Hyperparameter search
        best_score = -np.inf
        best_params = None
        best_train_return = None
        best_val_return = None
        
        if verbose:
            print(f"  Searching {total_combinations} hyperparameter combinations...")
            train_allowed_count = train_data['allowed_trading'].sum()
            val_allowed_count = val_data['allowed_trading'].sum()
            print(f"  Debug: Train allowed trading bars: {train_allowed_count}/{len(train_data)}")
            print(f"  Debug: Val allowed trading bars: {val_allowed_count}/{len(val_data)}")
        
        combination_count = 0
        successful_count = 0
        
        for feat_name, feat_cols in feature_subsets.items():
            selected_features = main_cols + feat_cols
            selected_features = [col for col in selected_features if col in train_data.columns]
            
            for threshold in target_thresholds:
                for penalty in lr_penalties:
                    for C in lr_c_values:
                        if penalty == 'elasticnet':
                            for l1_ratio in lr_l1_ratios:
                                combination_count += 1
                                debug = verbose and (combination_count <= 3)
                                
                                result = train_and_evaluate_model(
                                    train_data, val_data, selected_features, threshold,
                                    penalty=penalty, C=C, l1_ratio=l1_ratio, verbose=debug
                                )
                                
                                if result['success'] and result['score'] > best_score:
                                    best_score = result['score']
                                    best_params = {
                                        'features': feat_name,
                                        'threshold': threshold,
                                        'penalty': penalty,
                                        'C': C,
                                        'l1_ratio': l1_ratio
                                    }
                                    best_train_return = result['train_return']
                                    best_val_return = result['val_return']
                                    successful_count += 1
                        else:
                            combination_count += 1
                            debug = verbose and (combination_count <= 3)
                            
                            result = train_and_evaluate_model(
                                train_data, val_data, selected_features, threshold,
                                penalty=penalty, C=C, l1_ratio=None, verbose=debug
                            )
                            
                            if result['success'] and result['score'] > best_score:
                                best_score = result['score']
                                best_params = {
                                    'features': feat_name,
                                    'threshold': threshold,
                                    'penalty': penalty,
                                    'C': C,
                                    'l1_ratio': None
                                }
                                best_train_return = result['train_return']
                                best_val_return = result['val_return']
                                successful_count += 1
        
        if verbose:
            print(f"  Tried {combination_count} combinations, {successful_count} successful evaluations")
        
        if best_params is None:
            if verbose:
                print(f"  WARNING: No valid hyperparameters found for fold {fold_num}. Skipping.")
            continue
        
        if verbose:
            print(f"  Best params: {best_params}")
            print(f"  Train return: {best_train_return:.6f}, Val return: {best_val_return:.6f}")
        
        # Train final model on train+val combined
        train_val_combined = pd.concat([train_data, val_data])
        selected_features = main_cols + feature_subsets[best_params['features']]
        selected_features = [col for col in selected_features if col in train_val_combined.columns]
        
        combined_target = build_target(train_val_combined, best_params['threshold'])
        combined_mask = train_val_combined['allowed_trading'].values
        
        numeric_features = [col for col in selected_features 
                          if col != 'allowed_trading' 
                          and train_val_combined[col].dtype in ['float64', 'float32', 'int64', 'int32']]
        
        X_combined_raw = train_val_combined[numeric_features].values[combined_mask].astype(np.float64)
        y_combined_raw = combined_target.values[combined_mask].astype(np.float64)
        
        combined_valid = ~(np.isnan(y_combined_raw) | np.isnan(X_combined_raw).any(axis=1))
        X_combined_raw = X_combined_raw[combined_valid]
        y_combined = y_combined_raw[combined_valid]
        
        if len(X_combined_raw) == 0:
            if verbose:
                print(f"  ERROR: No valid combined data")
            continue
        
        final_scaler = StandardScaler()
        X_combined_scaled = final_scaler.fit_transform(X_combined_raw)
        
        solver = 'saga' if best_params['penalty'] in ['l1', 'elasticnet'] else 'lbfgs'
        lr_params = {
            'penalty': best_params['penalty'],
            'C': best_params['C'],
            'solver': solver,
            'max_iter': 1000,
            'random_state': 42,
            'multi_class': 'multinomial'
        }
        if best_params['penalty'] == 'elasticnet':
            lr_params['l1_ratio'] = best_params['l1_ratio']
        
        final_model = LogisticRegression(**lr_params)
        final_model.fit(X_combined_scaled, y_combined)
        
        # Test on test_data
        test_target = build_target(test_data, best_params['threshold'])
        test_mask = test_data['allowed_trading'].values
        
        X_test_raw = test_data[numeric_features].values[test_mask].astype(np.float64)
        y_test_raw = test_target.values[test_mask].astype(np.float64)
        
        test_valid = ~(np.isnan(y_test_raw) | np.isnan(X_test_raw).any(axis=1))
        X_test_raw = X_test_raw[test_valid]
        
        if len(X_test_raw) == 0:
            if verbose:
                print(f"  ERROR: No valid test data")
            continue
        
        test_indices = test_data.index[test_mask][test_valid]
        X_test_scaled = final_scaler.transform(X_test_raw)
        test_pred = final_model.predict(X_test_scaled)
        
        # Create signals and apply close_position constraint
        close_pos_mask = test_data.loc[test_indices, 'close_position'].values
        test_signals = pd.Series(0, index=test_indices)
        test_signals[test_pred == 1] = 1
        test_signals[test_pred == -1] = -1
        test_signals[close_pos_mask] = 0
        
        # Calculate returns
        test_close = test_data.loc[test_indices, 'close']
        test_forward_returns = (test_close.shift(-1) / test_close - 1).fillna(0)
        test_strategy_returns = test_signals * test_forward_returns
        
        # Apply transaction costs (when position changes)
        position_changes = test_signals.diff().abs().fillna(0)
        # Each position change of 1 unit costs transaction_cost (entry + exit = 2x on round trip)
        transaction_costs = position_changes * transaction_cost
        test_strategy_returns = test_strategy_returns - transaction_costs
        
        test_total_return = (1 + test_strategy_returns).prod() - 1
        
        # Calculate metrics
        bars_per_year = 36 * 252
        test_sharpe = np.sqrt(bars_per_year) * test_strategy_returns.mean() / (test_strategy_returns.std() + 1e-8)
        
        # Count actual trades (position changes)
        trades = (position_changes > 0).sum()
        num_trades = int(trades)
        
        # Win rate based on profitable bars
        profitable_bars = test_strategy_returns[test_strategy_returns != 0]
        win_rate = (profitable_bars > 0).sum() / len(profitable_bars) if len(profitable_bars) > 0 else 0
        
        # Buy & Hold benchmark
        test_bh_returns = test_data.loc[test_indices, 'close'].pct_change().fillna(0)
        test_bh_total_return = (1 + test_bh_returns).prod() - 1
        
        # Store results
        fold_results.append({
            'fold': fold_num,
            'params': best_params,
            'total_return': test_total_return,
            'sharpe': test_sharpe,
            'win_rate': win_rate,
            'num_trades': num_trades,
            'bh_return': test_bh_total_return,
            'test_signals': test_signals.copy(),
            'test_returns': test_strategy_returns.copy(),
            'test_bh_returns': test_bh_returns.copy(),
            'test_indices': test_indices
        })
        
        if verbose:
            print(f"  Test return: {test_total_return:.6f}, Sharpe: {test_sharpe:.4f}, Win rate: {win_rate:.4f}, Trades: {num_trades}")
            print(f"  Buy & Hold return: {test_bh_total_return:.6f}")
    
    if verbose:
        print(f"\n{'='*80}")
        print("Summary:")
        print(f"{'='*80}")
        for result in fold_results:
            print(f"Fold {result['fold']}: Return={result['total_return']:.6f}, Sharpe={result['sharpe']:.4f}, "
                  f"Win Rate={result['win_rate']:.4f}, Trades={result['num_trades']}, "
                  f"BH Return={result['bh_return']:.6f}")
    
    return fold_results

####### ---------------- Plot Strategy Performance ---------------- #######
def plot_strategy_performance(fold_results, df_data, initial_capital=100000, transaction_cost=0.0):
    """
    Plot equity curves and display performance metrics using vectorbt.
    
    Parameters:
    -----------
    fold_results : list of dict
        Results from run_walk_forward_optimization
    df_data : pd.DataFrame
        Original data with 'close' column
    initial_capital : float
        Initial investment amount (default: 100000)
    transaction_cost : float
        Transaction cost as a fraction (e.g., 0.00008 for 0.008%)
    
    Returns:
    --------
    tuple
        (pf_strategy, pf_bh, performance_df) - Portfolio objects and metrics DataFrame
    """
    import plotly.graph_objects as go
    
    if len(fold_results) == 0:
        print("No fold results available. Run the trading strategy first.")
        return None, None, None
    
    # Combine all signals and close prices from all folds
    all_signals = []
    all_close = []
    
    for result in fold_results:
        signals = result['test_signals']
        indices = result['test_indices']
        close = df_data.loc[indices, 'close']
        all_signals.append(signals)
        all_close.append(close)
    
    # Concatenate and remove duplicates
    combined_signals = pd.concat(all_signals).sort_index()
    combined_close = pd.concat(all_close).sort_index()
    
    combined_signals = combined_signals[~combined_signals.index.duplicated(keep='first')]
    combined_close = combined_close[~combined_close.index.duplicated(keep='first')]
    
    # Align indices
    common_idx = combined_signals.index.intersection(combined_close.index)
    combined_signals = combined_signals.loc[common_idx]
    combined_close = combined_close.loc[common_idx]
    
    # Create entry/exit signals for vectorbt
    long_entries = (combined_signals == 1) & (combined_signals.shift(1) != 1)
    long_exits = (combined_signals != 1) & (combined_signals.shift(1) == 1)
    short_entries = (combined_signals == -1) & (combined_signals.shift(1) != -1)
    short_exits = (combined_signals != -1) & (combined_signals.shift(1) == -1)
    
    # Create Strategy Portfolio using vectorbt
    pf_strategy = vbt.Portfolio.from_signals(
        close=combined_close,
        entries=long_entries,
        exits=long_exits,
        short_entries=short_entries,
        short_exits=short_exits,
        init_cash=initial_capital,
        fees=transaction_cost,  # Transaction cost per trade
        freq='15min'
    )
    
    # Create Buy & Hold Portfolio (no transaction costs for B&H after initial entry)
    pf_bh = vbt.Portfolio.from_holding(
        close=combined_close,
        init_cash=initial_capital,
        fees=transaction_cost,  # Only applies to entry
        freq='15min'
    )
    
    # Get equity curves
    strategy_equity = pf_strategy.value()
    bh_equity = pf_bh.value()
    
    # Create Plotly figure with dark template
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=strategy_equity.index,
        y=strategy_equity.values,
        mode='lines',
        name='Strategy',
        line=dict(color='#00D4AA', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=bh_equity.index,
        y=bh_equity.values,
        mode='lines',
        name='Buy & Hold',
        line=dict(color='#FF6B6B', width=2)
    ))
    
    fig.update_layout(
        title='Strategy vs Buy & Hold Equity Curve',
        xaxis_title='Date',
        yaxis_title='Portfolio Value (USD)',
        template='plotly_dark',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99
        ),
        height=500
    )
    
    fig.show()
    
    # Performance table using vectorbt stats
    performance_df = pd.DataFrame({
        'Metric': [
            'Initial Capital',
            'Final Value',
            'Total Return (%)',
            'Sharpe Ratio',
            'Win Rate (%)',
            'Total Trades',
            'Max Drawdown (%)'
        ],
        'Strategy': [
            f"${initial_capital:,.0f}",
            f"${pf_strategy.final_value():,.2f}",
            f"{pf_strategy.total_return() * 100:+.4f}",
            f"{pf_strategy.sharpe_ratio():.4f}",
            f"{pf_strategy.trades.win_rate() * 100:.2f}" if pf_strategy.trades.count() > 0 else "-",
            f"{pf_strategy.trades.count()}",
            f"{pf_strategy.max_drawdown() * 100:.2f}"
        ],
        'Buy & Hold': [
            f"${initial_capital:,.0f}",
            f"${pf_bh.final_value():,.2f}",
            f"{pf_bh.total_return() * 100:+.4f}",
            f"{pf_bh.sharpe_ratio():.4f}",
            "-",
            "-",
            f"{pf_bh.max_drawdown() * 100:.2f}"
        ]
    })
    
    print(f"\nTest Period: {combined_close.index[0].strftime('%Y-%m-%d %H:%M')} to {combined_close.index[-1].strftime('%Y-%m-%d %H:%M')}")
    display(performance_df)
    
    return pf_strategy, pf_bh, performance_df

