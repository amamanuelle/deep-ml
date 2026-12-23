import numpy as np

def gaussian_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Implements Gaussian Naive Bayes classifier.
    
    Args:
        X_train: Training features (shape: N_train x D)
        y_train: Training labels (shape: N_train)
        X_test: Test features (shape: N_test x D)
    
    Returns:
        Predicted class labels for X_test (shape: N_test)
    """
    m = {}
    classes = np.unique(y_train)
    for k in classes:
        X_k = X_train[y_train == k]

        mu_k = np.mean(X_k, axis=0)
        var_k = np.var(X_k, axis=0)
        prior_k = len(X_k) / len(X_train)
        
        m[k] = (mu_k, var_k, prior_k)

    predictions = []

    for X in X_test:

        scores = []

        for k in classes:
            mu_k, var_k, prior_k = m[k]

            const = 1 / np.sqrt(2 * np.pi * var_k)
            exp = np.exp((-0.5 * (X - mu_k) ** 2) / var_k) 
            scores.append(np.prod(const * exp, axis=0) * prior_k)

        prediction = classes[np.argmax(scores)]
        predictions.append(prediction)

    return np.array(predictions)