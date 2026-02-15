"""
Visualization utilities for training metrics.
"""
import os
import matplotlib.pyplot as plt


def plot_training_history(history, save_path=None):
    """
    Plot training and validation metrics.
    
    Args:
        history: Keras training history object (with history.history dict)
                 or PyTorch history dict with 'loss' and 'accuracy' keys
        save_path: Optional path to save the figure (creates directory if needed)
    """
    # Handle both Keras history object and plain dict
    if hasattr(history, 'history'):
        hist_dict = history.history
    else:
        hist_dict = history
    
    plt.figure(figsize=(12, 5))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(hist_dict['accuracy'], label='Training Accuracy')
    if 'val_accuracy' in hist_dict:
        plt.plot(hist_dict['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(hist_dict['loss'], label='Training Loss')
    if 'val_loss' in hist_dict:
        plt.plot(hist_dict['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    # plt.show()
