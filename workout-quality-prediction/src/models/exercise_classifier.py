"""
Exercise classification model architectures.

Includes:
- Baseline MLP
- Lightweight Temporal CNN (for real-time inference)
- Medium Temporal CNN (balanced accuracy/speed)
- LSTM Classifier
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class BaselineMLPClassifier(nn.Module):
    """
    Baseline MLP classifier using averaged pose features.
    """
    
    def __init__(
        self,
        input_dim: int = 132,  # 33 landmarks * 4 features
        hidden_dims: List[int] = [256, 128, 64],
        num_classes: int = 25,
        dropout: float = 0.3
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (batch, time, 33, 4) pose sequence
            
        Returns:
            (batch, num_classes) logits
        """
        # Average over time and flatten
        x = x.mean(dim=1)  # (batch, 33, 4)
        x = x.reshape(x.size(0), -1)  # (batch, 132)
        
        return self.model(x)


class LightweightTemporalCNN(nn.Module):
    """
    Lightweight Temporal CNN for real-time inference.
    Optimized for speed while maintaining reasonable accuracy.
    """
    
    def __init__(
        self,
        num_classes: int = 25,
        input_features: int = 132,  # 33 * 4
        conv_channels: List[int] = [64, 128, 128],
        kernel_sizes: List[int] = [5, 5, 3],
        pool_sizes: List[int] = [2, 2, 2],
        fc_dims: List[int] = [128, 64],
        dropout: float = 0.3,
        batch_norm: bool = True
    ):
        super().__init__()
        
        self.input_features = input_features
        
        # Convolutional layers
        conv_layers = []
        in_channels = input_features
        
        for i, (out_channels, kernel_size, pool_size) in enumerate(
            zip(conv_channels, kernel_sizes, pool_sizes)
        ):
            conv_layers.append(
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
            )
            if batch_norm:
                conv_layers.append(nn.BatchNorm1d(out_channels))
            conv_layers.append(nn.ReLU())
            conv_layers.append(nn.MaxPool1d(pool_size))
            conv_layers.append(nn.Dropout(dropout))
            
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Fully connected layers
        fc_layers = []
        prev_dim = conv_channels[-1]
        
        for fc_dim in fc_dims:
            fc_layers.extend([
                nn.Linear(prev_dim, fc_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = fc_dim
        
        fc_layers.append(nn.Linear(prev_dim, num_classes))
        
        self.fc_layers = nn.Sequential(*fc_layers)
    
    def forward(self, x):
        """
        Args:
            x: (batch, time, 33, 4) pose sequence
            
        Returns:
            (batch, num_classes) logits
        """
        batch_size = x.size(0)
        
        # Reshape to (batch, time, features)
        x = x.reshape(batch_size, x.size(1), -1)
        
        # Transpose to (batch, features, time) for Conv1d
        x = x.transpose(1, 2)
        
        # Convolutional layers
        x = self.conv_layers(x)
        
        # Global pooling
        x = self.global_pool(x)
        x = x.squeeze(-1)
        
        # Fully connected layers
        x = self.fc_layers(x)
        
        return x


class MediumTemporalCNN(nn.Module):
    """
    Medium-sized Temporal CNN for balanced accuracy and speed.
    Suitable for offline processing and GPU inference.
    """
    
    def __init__(
        self,
        num_classes: int = 25,
        input_features: int = 132,  # 33 * 4
        conv_channels: List[int] = [128, 256, 256, 512],
        kernel_sizes: List[int] = [7, 5, 5, 3],
        pool_sizes: List[int] = [2, 2, 2, 2],
        fc_dims: List[int] = [256, 128],
        dropout: float = 0.4,
        batch_norm: bool = True
    ):
        super().__init__()
        
        self.input_features = input_features
        
        # Convolutional layers
        conv_layers = []
        in_channels = input_features
        
        for i, (out_channels, kernel_size, pool_size) in enumerate(
            zip(conv_channels, kernel_sizes, pool_sizes)
        ):
            conv_layers.append(
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
            )
            if batch_norm:
                conv_layers.append(nn.BatchNorm1d(out_channels))
            conv_layers.append(nn.ReLU())
            conv_layers.append(nn.MaxPool1d(pool_size))
            conv_layers.append(nn.Dropout(dropout))
            
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Fully connected layers
        fc_layers = []
        prev_dim = conv_channels[-1]
        
        for fc_dim in fc_dims:
            fc_layers.extend([
                nn.Linear(prev_dim, fc_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = fc_dim
        
        fc_layers.append(nn.Linear(prev_dim, num_classes))
        
        self.fc_layers = nn.Sequential(*fc_layers)
    
    def forward(self, x):
        """
        Args:
            x: (batch, time, 33, 4) pose sequence
            
        Returns:
            (batch, num_classes) logits
        """
        batch_size = x.size(0)
        
        # Reshape to (batch, time, features)
        x = x.reshape(batch_size, x.size(1), -1)
        
        # Transpose to (batch, features, time) for Conv1d
        x = x.transpose(1, 2)
        
        # Convolutional layers
        x = self.conv_layers(x)
        
        # Global pooling
        x = self.global_pool(x)
        x = x.squeeze(-1)
        
        # Fully connected layers
        x = self.fc_layers(x)
        
        return x


class LSTMClassifier(nn.Module):
    """
    LSTM-based classifier for temporal sequence modeling.
    """
    
    def __init__(
        self,
        num_classes: int = 25,
        input_features: int = 132,  # 33 * 4
        hidden_size: int = 256,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        fc_dims: List[int] = [128, 64]
    ):
        super().__init__()
        
        self.input_features = input_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM
        self.lstm = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Fully connected layers
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        fc_layers = []
        prev_dim = lstm_output_size
        
        for fc_dim in fc_dims:
            fc_layers.extend([
                nn.Linear(prev_dim, fc_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = fc_dim
        
        fc_layers.append(nn.Linear(prev_dim, num_classes))
        
        self.fc_layers = nn.Sequential(*fc_layers)
    
    def forward(self, x):
        """
        Args:
            x: (batch, time, 33, 4) pose sequence
            
        Returns:
            (batch, num_classes) logits
        """
        batch_size = x.size(0)
        
        # Reshape to (batch, time, features)
        x = x.reshape(batch_size, x.size(1), -1)
        
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use last hidden state
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            h_n = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h_n = h_n[-1]
        
        # Fully connected layers
        out = self.fc_layers(h_n)
        
        return out


class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM classifier for mixed features (raw coordinates + angles).
    Optimized for real-time exercise classification with 30-frame windows.
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        input_features: int = 78,  # 22 landmarks * 3 + 12 angles
        hidden_size: int = 73,  # Optimized from research
        num_layers: int = 1,
        dropout: float = 0.2174,  # Optimized from research
        fc_dims: list = None
    ):
        super().__init__()
        
        self.input_features = input_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # BiLSTM layer
        self.bilstm = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0  # No dropout between LSTM layers since num_layers=1
        )
        
        # Dropout after BiLSTM
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers
        lstm_output_size = hidden_size * 2  # Bidirectional
        
        if fc_dims is None:
            fc_dims = [64]
        
        fc_layers = []
        prev_dim = lstm_output_size
        
        for fc_dim in fc_dims:
            fc_layers.extend([
                nn.Linear(prev_dim, fc_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = fc_dim
        
        fc_layers.append(nn.Linear(prev_dim, num_classes))
        
        self.fc_layers = nn.Sequential(*fc_layers)
    
    def forward(self, x):
        """
        Args:
            x: (batch, time, 78) mixed features sequence
            
        Returns:
            (batch, num_classes) logits
        """
        batch_size = x.size(0)
        
        # BiLSTM expects (batch, time, features)
        # x is already in correct shape: (batch, 30, 78)
        
        # BiLSTM
        lstm_out, (h_n, c_n) = self.bilstm(x)
        
        # Use last hidden state from both directions
        # h_n shape: (num_layers * 2, batch, hidden_size)
        # Concatenate forward and backward hidden states
        h_forward = h_n[-2]  # Forward direction
        h_backward = h_n[-1]  # Backward direction
        h_combined = torch.cat([h_forward, h_backward], dim=1)  # (batch, hidden_size*2)
        
        # Apply dropout
        h_combined = self.dropout(h_combined)
        
        # Fully connected layers
        out = self.fc_layers(h_combined)
        
        return out


class AttentionBiLSTMClassifier(nn.Module):
    """
    BiLSTM with self-attention pooling for exercise classification.

    Instead of using only the last hidden state, this model computes a
    learned attention weight for every timestep in the BiLSTM output and
    produces a weighted sum.  This lets the model focus on the most
    discriminative frames (e.g., the bottom of a squat).
    """

    def __init__(
        self,
        num_classes: int = 4,
        input_features: int = 78,
        hidden_size: int = 73,
        num_layers: int = 1,
        dropout: float = 0.2174,
        attention_dim: int = 64,
        fc_dims: list = None,
    ):
        super().__init__()

        self.input_features = input_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        lstm_output_size = hidden_size * 2  # bidirectional

        # BiLSTM
        self.bilstm = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )

        # Attention mechanism (Bahdanau-style)
        self.attn_W = nn.Linear(lstm_output_size, attention_dim, bias=False)
        self.attn_v = nn.Linear(attention_dim, 1, bias=False)

        self.dropout = nn.Dropout(dropout)

        # FC head
        if fc_dims is None:
            fc_dims = [64]

        fc_layers = []
        prev_dim = lstm_output_size
        for fc_dim in fc_dims:
            fc_layers.extend([
                nn.Linear(prev_dim, fc_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = fc_dim
        fc_layers.append(nn.Linear(prev_dim, num_classes))
        self.fc_layers = nn.Sequential(*fc_layers)

    def forward(self, x):
        """
        Args:
            x: (batch, time, input_features)
        Returns:
            (batch, num_classes) logits
        """
        # BiLSTM -> (batch, T, hidden*2)
        lstm_out, _ = self.bilstm(x)

        # Attention weights -> (batch, T, 1)
        energy = torch.tanh(self.attn_W(lstm_out))   # (B, T, attn_dim)
        scores = self.attn_v(energy)                  # (B, T, 1)
        attn_weights = torch.softmax(scores, dim=1)   # (B, T, 1)

        # Weighted sum -> (batch, hidden*2)
        context = (lstm_out * attn_weights).sum(dim=1)

        context = self.dropout(context)
        out = self.fc_layers(context)
        return out


def create_model(
    model_type: str,
    num_classes: int,
    config: Optional[dict] = None
) -> nn.Module:
    """
    Factory function to create models.
    
    Args:
        model_type: Type of model ('baseline', 'lightweight_cnn', 'medium_cnn',
                     'lstm', 'bilstm', 'attention_bilstm')
        num_classes: Number of exercise classes
        config: Model configuration dictionary
        
    Returns:
        PyTorch model
    """
    config = config or {}
    
    # Remove 'type' key if present (it's not a model parameter)
    model_config = {k: v for k, v in config.items() if k != 'type'}
    
    if model_type == 'baseline':
        model = BaselineMLPClassifier(num_classes=num_classes, **model_config)
    elif model_type == 'lightweight_cnn':
        model = LightweightTemporalCNN(num_classes=num_classes, **model_config)
    elif model_type == 'medium_cnn':
        model = MediumTemporalCNN(num_classes=num_classes, **model_config)
    elif model_type == 'lstm':
        model = LSTMClassifier(num_classes=num_classes, **model_config)
    elif model_type == 'bilstm':
        model = BiLSTMClassifier(num_classes=num_classes, **model_config)
    elif model_type == 'attention_bilstm':
        model = AttentionBiLSTMClassifier(num_classes=num_classes, **model_config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    logger.info(f"Created {model_type} model with {sum(p.numel() for p in model.parameters())} parameters")
    
    return model


def load_model(checkpoint_path: str, model_type: str, num_classes: int, config: Optional[dict] = None) -> nn.Module:
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model_type: Type of model
        num_classes: Number of classes
        config: Model configuration
        
    Returns:
        Loaded model
    """
    model = create_model(model_type, num_classes, config)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"Loaded model from {checkpoint_path}")
    
    return model


def save_model(model: nn.Module, path: str, config: dict, metrics: Optional[dict] = None):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        path: Save path
        config: Model configuration
        metrics: Training metrics
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config,
        'metrics': metrics or {}
    }
    
    torch.save(checkpoint, path)
    logger.info(f"Saved model to {path}")
