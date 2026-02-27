"""
Enhanced Tabular ML Model

Responsible for:
- Multiple MLP architectures with configurable depth
- Ensemble models for robust predictions
- Uncertainty estimation
- Feature importance analysis
- Model versioning and management
- Batch inference support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple, Dict, Any, Union
from dataclasses import dataclass, field
from collections import OrderedDict
import json
import hashlib

from app.core.config import settings
from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Configuration
# =====================================================

@dataclass
class TabularMLPConfig:
    """Configuration for tabular MLP model."""
    
    # Architecture
    hidden_layers: List[int] = field(default_factory=lambda: [64, 32])
    activation: str = "relu"  # relu, leaky_relu, elu, gelu
    dropout: float = 0.3
    batch_norm: bool = True
    layer_norm: bool = False
    
    # Output
    output_activation: str = "sigmoid"  # sigmoid, tanh, none
    
    # Regularization
    l1_lambda: float = 0.0
    l2_lambda: float = 0.0
    
    # Uncertainty
    predict_uncertainty: bool = False
    num_mc_dropout_samples: int = 10
    
    # Ensemble
    ensemble_size: int = 1  # 1 for single model
    
    # Feature importance
    track_importance: bool = False


# =====================================================
# Enhanced Tabular MLP Model
# =====================================================

class TabularMLPEnhanced(nn.Module):
    """
    Enhanced tabular MLP with configurable architecture and features.
    """
    
    def __init__(
        self,
        input_dim: int,
        config: Optional[TabularMLPConfig] = None
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.config = config or TabularMLPConfig()
        self.logger = get_logger(__name__)
        
        # Build network
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(self.config.hidden_layers):
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            # Activation
            if self.config.activation == "relu":
                layers.append(nn.ReLU())
            elif self.config.activation == "leaky_relu":
                layers.append(nn.LeakyReLU(0.1))
            elif self.config.activation == "elu":
                layers.append(nn.ELU())
            elif self.config.activation == "gelu":
                layers.append(nn.GELU())
            
            # Normalization
            if self.config.batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            elif self.config.layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            
            # Dropout
            if self.config.dropout > 0:
                layers.append(nn.Dropout(self.config.dropout))
            
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        
        # Output activation
        if self.config.output_activation == "sigmoid":
            layers.append(nn.Sigmoid())
        elif self.config.output_activation == "tanh":
            layers.append(nn.Tanh())
        
        self.network = nn.Sequential(*layers)
        
        # Uncertainty prediction (if enabled)
        if self.config.predict_uncertainty:
            self.uncertainty_network = nn.Sequential(
                nn.Linear(prev_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Softplus()  # Positive uncertainty
            )
        
        # Feature importance tracking
        if self.config.track_importance:
            self.feature_importance = torch.zeros(input_dim)
            self.importance_counts = 0
        
        # Initialize weights
        self._init_weights()
        
        self.logger.info(
            f"Initialized TabularMLPEnhanced with {self._count_params():,} parameters"
        )
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def _count_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(
        self,
        x: torch.Tensor,
        return_uncertainty: bool = False,
        return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, input_dim)
            return_uncertainty: Whether to return uncertainty estimates
            return_features: Whether to return intermediate features
            
        Returns:
            Predictions and optionally uncertainty/features
        """
        
        # Track feature importance during inference
        if self.config.track_importance and not self.training:
            self._update_importance(x)
        
        # Pass through network
        for i, layer in enumerate(self.network):
            x = layer(x)
            
            # Capture intermediate features if requested
            if return_features and i == len(self.network) // 2:
                features = x.detach()
        
        # Uncertainty estimation via MC Dropout
        if return_uncertainty and self.config.predict_uncertainty:
            # Enable dropout during inference
            self.train()
            
            predictions = []
            for _ in range(self.config.num_mc_dropout_samples):
                pred = self.network(x)
                predictions.append(pred)
            
            self.eval()
            
            predictions = torch.stack(predictions)
            mean = predictions.mean(dim=0)
            std = predictions.std(dim=0)
            
            return mean, std
        
        elif return_uncertainty:
            # Use dedicated uncertainty network
            # Need to get features from before output layer
            features = x
            mean = self.network(x)
            uncertainty = self.uncertainty_network(features)
            return mean, uncertainty
        
        if return_features:
            return x, features
        
        return x
    
    def _update_importance(self, x: torch.Tensor):
        """Update feature importance estimates."""
        with torch.no_grad():
            # Simple gradient-based importance
            x.requires_grad_(True)
            output = self.forward(x)
            output.sum().backward()
            
            if x.grad is not None:
                importance = x.grad.abs().mean(dim=0)
                self.feature_importance = self.feature_importance.to(x.device)
                self.feature_importance = (self.feature_importance * self.importance_counts + importance) / (self.importance_counts + 1)
                self.importance_counts += 1
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance scores."""
        if self.importance_counts > 0:
            return self.feature_importance.cpu().numpy()
        return np.zeros(self.input_dim)
    
    def reset_importance(self):
        """Reset feature importance tracking."""
        self.feature_importance = torch.zeros(self.input_dim)
        self.importance_counts = 0


# =====================================================
# Ensemble Model
# =====================================================

class TabularEnsemble(nn.Module):
    """
    Ensemble of tabular models for robust predictions.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_models: int = 5,
        config: Optional[TabularMLPConfig] = None
    ):
        super().__init__()
        
        self.models = nn.ModuleList([
            TabularMLPEnhanced(input_dim, config)
            for _ in range(num_models)
        ])
        
        self.num_models = num_models
    
    def forward(
        self,
        x: torch.Tensor,
        return_individual: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Forward pass through ensemble.
        
        Returns:
            Mean prediction, std deviation, and optionally individual predictions
        """
        
        predictions = []
        
        for model in self.models:
            pred = model(x)
            predictions.append(pred)
        
        predictions = torch.stack(predictions)
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)
        
        if return_individual:
            return mean, std, predictions
        
        return mean, std
    
    def load_models(self, model_paths: List[str]):
        """Load individual model weights."""
        for i, path in enumerate(model_paths):
            if i < len(self.models):
                state_dict = torch.load(path, map_location='cpu')
                self.models[i].load_state_dict(state_dict)


# =====================================================
# Model Management
# =====================================================

class TabularModelManager:
    """Manages tabular model loading, saving, and inference."""
    
    def __init__(self, model_dir=None):
        self.logger = get_logger(__name__)
        self.model_dir = model_dir or settings.MODEL_DIR / "tabular"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.models = {}  # Cache loaded models
        self.configs = {}  # Cache model configs
    
    def create_model(
        self,
        input_dim: int,
        config: Optional[TabularMLPConfig] = None,
        model_type: str = "enhanced"
    ) -> nn.Module:
        """Create a new model instance."""
        
        if model_type == "ensemble":
            num_models = config.ensemble_size if config else 5
            return TabularEnsemble(input_dim, num_models, config)
        else:
            return TabularMLPEnhanced(input_dim, config)
    
    def load_model(
        self,
        input_dim: int,
        model_name: str = "tabular_model",
        model_type: str = "enhanced",
        device: str = None
    ) -> nn.Module:
        """
        Load a trained model.
        
        Args:
            input_dim: Input feature dimension
            model_name: Name of the model file (without extension)
            model_type: Type of model to load
            device: Device to load model to
            
        Returns:
            Loaded model in eval mode
        """
        
        if device is None:
            device = settings.DEVICE
        
        cache_key = f"{model_name}_{model_type}"
        
        # Check cache
        if cache_key in self.models:
            return self.models[cache_key]
        
        # Load config if exists
        config_path = self.model_dir / f"{model_name}_config.json"
        config = None
        if config_path.exists():
            with open(config_path, 'r') as f:
                config_dict = json.load(f)
                config = TabularMLPConfig(**config_dict)
        
        # Create model
        model = self.create_model(input_dim, config, model_type)
        
        # Load weights
        model_path = self.model_dir / f"{model_name}.pt"
        if model_path.exists():
            self.logger.info(f"Loading model from {model_path}")
            state_dict = torch.load(model_path, map_location='cpu')
            
            # Handle ensemble models
            if model_type == "ensemble" and isinstance(model, TabularEnsemble):
                # Ensemble models might have multiple files
                for i in range(len(model.models)):
                    sub_path = self.model_dir / f"{model_name}_{i}.pt"
                    if sub_path.exists():
                        model.models[i].load_state_dict(
                            torch.load(sub_path, map_location='cpu')
                        )
            else:
                model.load_state_dict(state_dict)
        else:
            self.logger.warning(f"Model not found at {model_path}, using fresh model")
        
        # Move to device and set eval mode
        model = model.to(device)
        model.eval()
        
        # Cache
        self.models[cache_key] = model
        self.configs[cache_key] = config
        
        return model
    
    def save_model(
        self,
        model: nn.Module,
        model_name: str = "tabular_model",
        config: Optional[TabularMLPConfig] = None
    ):
        """Save model and configuration."""
        
        # Save config
        if config is None and hasattr(model, 'config'):
            config = model.config
        
        if config:
            config_path = self.model_dir / f"{model_name}_config.json"
            with open(config_path, 'w') as f:
                json.dump(config.__dict__, f, indent=2)
        
        # Save model weights
        if isinstance(model, TabularEnsemble):
            # Save each sub-model
            for i, sub_model in enumerate(model.models):
                sub_path = self.model_dir / f"{model_name}_{i}.pt"
                torch.save(sub_model.state_dict(), sub_path)
        else:
            model_path = self.model_dir / f"{model_name}.pt"
            torch.save(model.state_dict(), model_path)
        
        self.logger.info(f"Saved model to {self.model_dir}/{model_name}")
    
    def run_inference(
        self,
        feature_vector: np.ndarray,
        model_name: str = "tabular_model",
        model_type: str = "enhanced",
        return_uncertainty: bool = False,
        batch_size: Optional[int] = None
    ) -> Union[float, Tuple[float, float]]:
        """
        Run inference on a feature vector.
        
        Args:
            feature_vector: Input features
            model_name: Name of model to use
            model_type: Type of model
            return_uncertainty: Whether to return uncertainty
            batch_size: Batch size for large inputs
            
        Returns:
            Score and optionally uncertainty
        """
        
        with PerformanceLogger(self.logger, "tabular_inference"):
            
            # Handle batch input
            if feature_vector.ndim == 1:
                # Single sample
                x = torch.tensor(feature_vector, dtype=torch.float32).unsqueeze(0)
                input_dim = feature_vector.shape[0]
            else:
                # Multiple samples
                x = torch.tensor(feature_vector, dtype=torch.float32)
                input_dim = feature_vector.shape[1]
            
            # Load model
            model = self.load_model(input_dim, model_name, model_type)
            
            # Move to device
            x = x.to(settings.DEVICE)
            
            # Run inference
            with torch.no_grad():
                if return_uncertainty:
                    if isinstance(model, TabularEnsemble):
                        mean, std = model(x)
                        score = mean.squeeze().cpu().numpy()
                        uncertainty = std.squeeze().cpu().numpy()
                    else:
                        if hasattr(model, 'config') and model.config.predict_uncertainty:
                            mean, std = model(x, return_uncertainty=True)
                            score = mean.squeeze().cpu().numpy()
                            uncertainty = std.squeeze().cpu().numpy()
                        else:
                            # Use MC Dropout for uncertainty
                            model.train()  # Enable dropout
                            predictions = []
                            for _ in range(10):
                                pred = model(x)
                                predictions.append(pred)
                            model.eval()
                            
                            predictions = torch.stack(predictions)
                            score = predictions.mean(dim=0).squeeze().cpu().numpy()
                            uncertainty = predictions.std(dim=0).squeeze().cpu().numpy()
                    
                    if feature_vector.ndim == 1:
                        return float(score), float(uncertainty)
                    else:
                        return score, uncertainty
                else:
                    if isinstance(model, TabularEnsemble):
                        mean, _ = model(x)
                        score = mean.squeeze().cpu().numpy()
                    else:
                        score = model(x).squeeze().cpu().numpy()
                    
                    if feature_vector.ndim == 1:
                        return float(score)
                    else:
                        return score


# =====================================================
# Legacy Functions (for backward compatibility)
# =====================================================

def load_tabular_model(input_dim: int) -> TabularMLP:
    """Legacy function for backward compatibility."""
    model = TabularMLP(input_dim=input_dim)
    
    model_path = settings.MODEL_DIR / "tabular" / "tabular_model.pt"
    if model_path.exists():
        model.load_state_dict(
            torch.load(model_path, map_location=settings.DEVICE)
        )
    
    model.to(settings.DEVICE)
    model.eval()
    
    return model


def run_tabular_model(feature_vector: np.ndarray) -> float:
    """
    Legacy function for backward compatibility.
    
    Returns:
        float score between 0-1
    """
    manager = TabularModelManager()
    return manager.run_inference(
        feature_vector,
        model_name="tabular_model",
        model_type="legacy"
    )


# =====================================================
# Enhanced Inference Functions
# =====================================================

def run_tabular_model_enhanced(
    feature_vector: np.ndarray,
    return_uncertainty: bool = False,
    model_name: str = "tabular_model_enhanced"
) -> Union[float, Tuple[float, float]]:
    """
    Enhanced inference with uncertainty estimation.
    """
    manager = TabularModelManager()
    return manager.run_inference(
        feature_vector,
        model_name=model_name,
        model_type="enhanced",
        return_uncertainty=return_uncertainty
    )


def run_tabular_ensemble(
    feature_vector: np.ndarray,
    return_individual: bool = False
) -> Union[Tuple[float, float], Tuple[float, float, List[float]]]:
    """
    Run ensemble inference for robust predictions.
    """
    manager = TabularModelManager()
    
    x = torch.tensor(feature_vector, dtype=torch.float32).unsqueeze(0)
    x = x.to(settings.DEVICE)
    
    model = manager.load_model(
        feature_vector.shape[0],
        model_name="tabular_ensemble",
        model_type="ensemble"
    )
    
    with torch.no_grad():
        mean, std, predictions = model(x, return_individual=True)
        
        mean = mean.item()
        std = std.item()
        pred_list = predictions.squeeze().cpu().numpy().tolist()
    
    if return_individual:
        return mean, std, pred_list
    return mean, std


def batch_tabular_inference(
    feature_vectors: List[np.ndarray],
    model_name: str = "tabular_model_enhanced",
    batch_size: int = 32
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Run inference on multiple feature vectors efficiently.
    """
    manager = TabularModelManager()
    
    # Stack features
    X = np.stack(feature_vectors)
    
    # Run inference in batches
    scores = []
    uncertainties = []
    
    for i in range(0, len(X), batch_size):
        batch = X[i:i+batch_size]
        
        # Check if model supports uncertainty
        model = manager.load_model(
            batch.shape[1],
            model_name=model_name,
            model_type="enhanced"
        )
        
        if hasattr(model, 'config') and model.config.predict_uncertainty:
            score, uncertainty = manager.run_inference(
                batch,
                model_name=model_name,
                model_type="enhanced",
                return_uncertainty=True
            )
            uncertainties.extend(uncertainty)
        else:
            score = manager.run_inference(
                batch,
                model_name=model_name,
                model_type="enhanced",
                return_uncertainty=False
            )
        
        scores.extend(score)
    
    scores = np.array(scores)
    uncertainties = np.array(uncertainties) if uncertainties else None
    
    return scores, uncertainties


# =====================================================
# Singleton instance
# =====================================================

_default_manager: Optional[TabularModelManager] = None


def get_manager() -> TabularModelManager:
    """Get or create default model manager."""
    global _default_manager
    if _default_manager is None:
        _default_manager = TabularModelManager()
    return _default_manager