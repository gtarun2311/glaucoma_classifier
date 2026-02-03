"""
Training Script for Glaucoma Classification Models

Supports training all three model architectures:
- Custom CNN
- ResNet50 (transfer learning)
- EfficientNetB0 (transfer learning)
"""
import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
    CSVLogger
)
from tensorflow.keras.optimizers import Adam

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config import (
    DATA_DIR, MODELS_DIR, IMAGE_SIZE, BATCH_SIZE, 
    EPOCHS, LEARNING_RATE, VALIDATION_SPLIT, RANDOM_SEED,
    MODEL_PATHS, CLASS_NAMES
)
from models.architectures import (
    create_custom_cnn,
    create_resnet50_model,
    create_efficientnet_model
)
from utils.preprocessing import create_data_generator
from utils.metrics import (
    evaluate_model, get_classification_report,
    plot_confusion_matrix, plot_roc_curve, plot_training_history
)


def get_callbacks(model_name: str, save_dir: Path) -> list:
    """
    Create training callbacks
    """
    callbacks = [
        # Early stopping to prevent overfitting
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Save best model
        ModelCheckpoint(
            filepath=str(save_dir / f"{model_name}_best.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # TensorBoard logging
        TensorBoard(
            log_dir=str(save_dir / "logs" / model_name),
            histogram_freq=1
        ),
        
        # CSV logging
        CSVLogger(
            str(save_dir / f"{model_name}_training_log.csv"),
            separator=","
        )
    ]
    
    return callbacks


def train_model(
    model_type: str,
    data_dir: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    save_dir: str = None
):
    """
    Train a specified model
    
    Args:
        model_type: One of "custom_cnn", "resnet50", "efficientnet"
        data_dir: Directory containing training data
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Initial learning rate
        save_dir: Directory to save model and logs
    """
    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()} Model")
    print(f"{'='*60}\n")
    
    # Set random seeds for reproducibility
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # Setup save directory
    save_dir = Path(save_dir) if save_dir else MODELS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "logs").mkdir(exist_ok=True)
    
    # Create data generators
    print("Loading training data...")
    train_dataset = create_data_generator(
        data_dir,
        batch_size=batch_size,
        target_size=IMAGE_SIZE,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        augment=True,
        seed=RANDOM_SEED
    )
    
    print("Loading validation data...")
    val_dataset = create_data_generator(
        data_dir,
        batch_size=batch_size,
        target_size=IMAGE_SIZE,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        augment=False,
        seed=RANDOM_SEED
    )
    
    # Create model based on type
    print(f"\nCreating {model_type} model...")
    if model_type == "custom_cnn":
        model = create_custom_cnn()
    elif model_type == "resnet50":
        model = create_resnet50_model()
    elif model_type == "efficientnet":
        model = create_efficientnet_model()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    
    # Print model summary
    model.summary()
    
    # Get callbacks
    callbacks = get_callbacks(model_type, save_dir)
    
    # Train model
    print(f"\nStarting training for {epochs} epochs...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    final_model_path = save_dir / f"{model_type}.h5"
    model.save(str(final_model_path))
    print(f"\nModel saved to: {final_model_path}")
    
    # Save training history
    history_path = save_dir / f"{model_type}_history.json"
    with open(history_path, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f)
    print(f"Training history saved to: {history_path}")
    
    # Plot training history
    fig = plot_training_history(history.history)
    fig.savefig(str(save_dir / f"{model_type}_training_curves.png"), dpi=150)
    print(f"Training curves saved to: {save_dir / f'{model_type}_training_curves.png'}")
    
    # Evaluate on validation set
    print("\nEvaluating model on validation set...")
    y_true = []
    y_pred = []
    y_prob = []
    
    for images, labels in val_dataset:
        predictions = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))
        y_prob.extend(predictions[:, 1])
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    
    # Calculate metrics
    metrics = evaluate_model(y_true, y_pred, y_prob)
    print("\nEvaluation Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save metrics
    metrics_path = save_dir / f"{model_type}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Plot confusion matrix
    fig = plot_confusion_matrix(y_true, y_pred)
    fig.savefig(str(save_dir / f"{model_type}_confusion_matrix.png"), dpi=150)
    
    # Plot ROC curve
    fig = plot_roc_curve(y_true, y_prob)
    fig.savefig(str(save_dir / f"{model_type}_roc_curve.png"), dpi=150)
    
    # Print classification report
    print("\nClassification Report:")
    print(get_classification_report(y_true, y_pred))
    
    print(f"\n{'='*60}")
    print(f"Training complete for {model_type}!")
    print(f"{'='*60}\n")
    
    return model, history, metrics


def train_all_models(data_dir: str, **kwargs):
    """
    Train all three models
    """
    results = {}
    
    for model_type in ["custom_cnn", "resnet50", "efficientnet"]:
        model, history, metrics = train_model(model_type, data_dir, **kwargs)
        results[model_type] = {
            "metrics": metrics,
            "best_val_accuracy": max(history.history["val_accuracy"])
        }
        
        # Clear session to free memory
        tf.keras.backend.clear_session()
    
    # Print comparison
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    for model_type, result in results.items():
        print(f"\n{model_type.upper()}:")
        print(f"  Best Val Accuracy: {result['best_val_accuracy']:.4f}")
        print(f"  ROC-AUC: {result['metrics'].get('roc_auc', 'N/A'):.4f}")
        print(f"  F1-Score: {result['metrics']['f1_score']:.4f}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Glaucoma Classification Models")
    parser.add_argument(
        "--model", "-m",
        type=str,
        choices=["custom_cnn", "resnet50", "efficientnet", "all"],
        default="all",
        help="Model to train"
    )
    parser.add_argument(
        "--data-dir", "-d",
        type=str,
        default=str(DATA_DIR / "processed"),
        help="Directory containing training data"
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=EPOCHS,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=BATCH_SIZE,
        help="Batch size"
    )
    parser.add_argument(
        "--learning-rate", "-lr",
        type=float,
        default=LEARNING_RATE,
        help="Learning rate"
    )
    parser.add_argument(
        "--save-dir", "-s",
        type=str,
        default=str(MODELS_DIR),
        help="Directory to save models"
    )
    
    args = parser.parse_args()
    
    if args.model == "all":
        train_all_models(
            args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            save_dir=args.save_dir
        )
    else:
        train_model(
            args.model,
            args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            save_dir=args.save_dir
        )
