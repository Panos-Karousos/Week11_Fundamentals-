import pandas as pd
from sklearn.preprocessing import StandardScaler
def select_features(
    data: pd.DataFrame, parameters: dict
) -> pd.DataFrame:
    """Selects features from the input data.

    Args:
        data: Data containing features.
        parameters: Model parameters.

    Returns:
        Selected features.
    """
    X = data[parameters["features"]]
    return X


def scale_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple:
    """Scales training and testing features.

    Args:
        X_train: Training data.
        X_test: Testing data.

    Returns:
        Scaled training and testing features.
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test),columns=X_test.columns,index=X_test.index,)
    return X_train_scaled, X_test_scaled