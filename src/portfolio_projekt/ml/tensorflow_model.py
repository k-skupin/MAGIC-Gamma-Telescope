"""Reusable TensorFlow/Keras functions for gamma/hadron classification."""

from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_model(
    n_features,
    hidden_layers,
    activation,
    l2_strength,
    model_name="keras_model",
    dropout_rate=0.0,
    use_batch_norm=False
):
    """Build a neural network for binary classification
    with optional L2, dropout and batch normalization.

    Args:
        n_features (int): Number of input features.
        hidden_layers (tuple): Number of neurons per hidden layer.
        activation (str): Activation function of hidden layers.
        l2_strength (float): L2 regularization strength.
        model_name (str): Name of the model.
        dropout_rate (float): Fraction of neurons dropped during training.
        use_batch_norm (bool): Enable batch normalization.

    Returns:
        keras.Model: Uncompiled neural network.
    """

    model = keras.Sequential(name=model_name)

    # Input layer
    model.add(keras.Input(shape=(n_features,)))

    # Hidden layers
    for units in hidden_layers:

        model.add(
            layers.Dense(
                units=units,
                activation=None if use_batch_norm else activation,
                kernel_regularizer=regularizers.L2(l2_strength)
            )
        )

        # Optional batch normalization before activation
        if use_batch_norm:
            model.add(layers.BatchNormalization())
            model.add(layers.Activation(activation))

        # Optional dropout after activation
        if dropout_rate > 0:
            model.add(layers.Dropout(rate=dropout_rate))

    # Output layer for binary classification
    model.add(
        layers.Dense(
            units=1,
            activation="sigmoid",
            kernel_regularizer=regularizers.L2(l2_strength)
        )
    )

    return model

def compile_model(
    model,
    learning_rate,
    fpr_limits,
    num_thresholds
):
    """
    Compile a Keras model for binary gamma/hadron classification.

    Parameters
    ----------
    model : keras.Model
        Uncompiled neural network.
    learning_rate : float
        Learning rate of the Adam optimizer.
    fpr_limits : list of float
        Maximum false-positive rates for sensitivity evaluation.
    num_thresholds : int
        Number of thresholds used for approximate ROC-based metrics.

    Returns
    -------
    keras.Model
        Compiled neural network.
    """

    # General classification metrics
    metrics = [
        keras.metrics.BinaryAccuracy(
            name="accuracy",
            threshold=0.5
        ),
        keras.metrics.AUC(
            name="roc_auc",
            curve="ROC",
            num_thresholds=num_thresholds
        )
    ]

    # Domain-specific metrics: maximize TPR at predefined FPR limits
    # Specificity corresponds to 1 - FPR.
    for max_fpr in fpr_limits:
        metrics.append(
            keras.metrics.SensitivityAtSpecificity(
                specificity=1 - max_fpr,
                num_thresholds=num_thresholds,
                name=f"tpr_at_fpr_{round(max_fpr * 100):03d}"
            )
        )

    # Configure optimizer, loss function and evaluation metrics
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss=keras.losses.BinaryCrossentropy(from_logits=False),
        metrics=metrics
    )

    return model

def create_callbacks(
    monitor,
    mode,
    patience,
    min_delta,
    restore_best_weights,
    verbose=1
):
    """
    Create callbacks for monitoring neural network training.

    Parameters
    ----------
    monitor : str
        Metric monitored during training.
    mode : str
        Optimization direction ("min" or "max").
    patience : int
        Number of epochs without improvement before stopping.
    min_delta : float
        Minimum change considered an improvement.
    restore_best_weights : bool
        Restore model weights from the best monitored epoch.
    verbose : int
        Verbosity level of early stopping.

    Returns
    -------
    list
        List of Keras callbacks.
    """

    # Configure early stopping according to the experiment objective
    early_stopping = keras.callbacks.EarlyStopping(
        monitor=monitor,
        mode=mode,
        patience=patience,
        min_delta=min_delta,
        restore_best_weights=restore_best_weights,
        verbose=verbose
    )

    # Terminate training if the loss becomes NaN or infinite
    terminate_on_nan = keras.callbacks.TerminateOnNaN()

    return [early_stopping, terminate_on_nan]

def train_model(
    model,
    features_train,
    target_train,
    features_val,
    target_val,
    epochs,
    batch_size,
    shuffle,
    callbacks,
    verbose=2
):
    """
    Train a compiled Keras model and record training history.

    Parameters
    ----------
    model : keras.Model
        Compiled neural network.
    features_train : array-like
        Preprocessed training features.
    target_train : array-like
        Training target values.
    features_val : array-like
        Preprocessed validation features.
    target_val : array-like
        Validation target values.
    epochs : int
        Maximum number of training epochs.
    batch_size : int
        Number of samples per batch.
    shuffle : bool
        Shuffle training samples before each epoch.
    callbacks : list
        Callbacks used during training.
    verbose : int
        Verbosity level of training output.

    Returns
    -------
    history_df : pd.DataFrame
        Recorded training and validation metrics per epoch.
    training_time : float
        Total training duration in seconds.
    """

    time_start = perf_counter()

    # Train the model and record metrics for each epoch
    history = model.fit(
        features_train,
        target_train,
        validation_data=(features_val, target_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=shuffle,
        callbacks=callbacks,
        verbose=verbose
    )

    training_time = perf_counter() - time_start

    # Convert training history into a DataFrame
    history_df = pd.DataFrame(history.history)

    # Use epoch numbers starting at 1
    history_df.index = [epoch + 1 for epoch in history.epoch]
    history_df.index.name = "Epoch"

    return history_df, training_time

def evaluate_model(
    model,
    features,
    target,
    fpr_limits
):
    """
    Evaluate a trained binary classification model using
    exact ROC-based performance metrics.

    Parameters
    ----------
    model : keras.Model
        Trained neural network.
    features : array-like
        Preprocessed input features.
    target : array-like
        True binary target values.
    fpr_limits : list of float
        Maximum false-positive rates for sensitivity evaluation.

    Returns
    -------
    pd.Series
        Accuracy, ROC-AUC and TPR at the specified FPR limits.
    """

    # Generate continuous gamma scores
    scores = model.predict(features, verbose=0).ravel()

    # Calculate the empirical ROC curve using all threshold points
    fpr, tpr, _ = roc_curve(
        target,
        scores,
        drop_intermediate=False
    )

    # Calculate general classification metrics
    results = {
        "Accuracy": accuracy_score(target, scores > 0.5),
        "ROC-AUC": roc_auc_score(target, scores)
    }

    # Determine the maximum TPR satisfying each FPR constraint
    for max_fpr in fpr_limits:
        results[f"TPR @ FPR ≤ {max_fpr:.0%}"] = np.max(
            tpr[fpr <= max_fpr]
        )

    return pd.Series(results)

def cross_validate_model(
    features,
    target,
    cv_splits,
    hidden_layers,
    activation,
    l2_strength,
    dropout_rate,
    use_batch_norm,
    learning_rate,
    fpr_limits,
    num_thresholds,
    epochs=500,
    batch_size=200,
    patience=20,
    use_adaptive_lr=False,
    seed=42,
    verbose=1
):
    """Evaluate a Keras model configuration using predefined
    cross-validation partitions.

    Feature scaling and model training are performed independently
    within each fold to prevent data leakage.

    Returns:
        pd.DataFrame: Training and evaluation metrics for each fold.
    """

    target = np.asarray(target).ravel()
    fold_results = []

    for split in cv_splits:

        fold = split["fold"]

        if verbose:
            print(f"\n========== Fold {fold} ==========")

        # Extract indices for the three data partitions
        fit_idx = split["fit_idx"]
        stop_idx = split["stop_idx"]
        eval_idx = split["eval_idx"]

        # Extract unscaled features
        features_fit = features.iloc[fit_idx]
        features_stop = features.iloc[stop_idx]
        features_eval = features.iloc[eval_idx]

        # Extract target values
        target_fit = target[fit_idx].astype(np.float32)
        target_stop = target[stop_idx].astype(np.float32)
        target_eval = target[eval_idx].astype(np.float32)

        # Fit scaler exclusively on model fitting data
        scaler = StandardScaler()

        features_fit_scaled = scaler.fit_transform(
            features_fit
        ).astype(np.float32)

        features_stop_scaled = scaler.transform(
            features_stop
        ).astype(np.float32)

        features_eval_scaled = scaler.transform(
            features_eval
        ).astype(np.float32)

        # Reset Keras state and random seeds
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed + fold)

        # Initialize a new model for each fold
        model = build_model(
            n_features=features.shape[1],
            hidden_layers=hidden_layers,
            activation=activation,
            l2_strength=l2_strength,
            model_name=f"keras_cv_fold_{fold}",
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm
        )

        # Compile model
        model = compile_model(
            model=model,
            learning_rate=learning_rate,
            fpr_limits=fpr_limits,
            num_thresholds=num_thresholds
        )

        # Create new callbacks for each fold
        callbacks = create_callbacks(
            monitor="val_loss",
            mode="min",
            patience=patience,
            min_delta=0.0,
            restore_best_weights=True,
            verbose=0
        )

        # Optional adaptive learning rate scheduling
        if use_adaptive_lr:

            reduce_lr = keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=0.5,
                patience=5,
                min_delta=1e-4,
                min_lr=1e-5,
                verbose=0
            )

            callbacks.insert(0, reduce_lr)

        # Train model using separate early stopping data
        history, training_time = train_model(
            model=model,
            features_train=features_fit_scaled,
            target_train=target_fit,
            features_val=features_stop_scaled,
            target_val=target_stop,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            callbacks=callbacks,
            verbose=0
        )

        # Evaluate restored model on training data
        metrics_train = evaluate_model(
            model=model,
            features=features_fit_scaled,
            target=target_fit,
            fpr_limits=fpr_limits
        )

        # Evaluate restored model on independent fold data
        metrics_eval = evaluate_model(
            model=model,
            features=features_eval_scaled,
            target=target_eval,
            fpr_limits=fpr_limits
        )

        # Store evaluation metrics and training information
        fold_results.append({
            "Fold": fold,
            "Completed epochs": len(history),
            "Best epoch": history["val_loss"].idxmin(),
            "Training time (s)": training_time,
            **metrics_eval.to_dict(),
            **{
                f"Training {metric}": score
                for metric, score in metrics_train.items()
            }
        })

        if verbose:

            primary_score = metrics_eval["TPR @ FPR ≤ 5%"]

            print(f"Completed epochs: {len(history)}")
            print(f"Evaluation ROC-AUC: {metrics_eval['ROC-AUC']:.4f}")
            print(f"Evaluation TPR @ FPR ≤ 5%: {primary_score:.4f}")
            print(f"Training time: {training_time:.2f} s")

        # Release fold model
        del model

    # Return results for all folds
    return pd.DataFrame(fold_results).set_index("Fold")