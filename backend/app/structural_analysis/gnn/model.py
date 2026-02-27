"""
Enhanced GNN Model for Structural UX Analysis

Features:
- Multiple GNN layer types (GCN, GAT, GraphSAGE)
- Residual connections
- Attention mechanisms
- Multiple pooling strategies
- Comprehensive regularization
- Uncertainty estimation
- Explainability features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv, GATConv, SAGEConv, 
    global_mean_pool, global_max_pool, global_add_pool,
    TopKPooling, SAGPooling,
    GINConv, GINEConv
)
from torch_geometric.nn import BatchNorm, LayerNorm
from torch_geometric.utils import dropout_edge, dropout_node

from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass

from app.core.config import settings
from app.core.logger import get_logger


# =====================================================
# Configuration
# =====================================================

@dataclass
class GNNConfig:
    """Configuration for GNN model."""
    
    # Architecture
    layer_type: str = "gcn"  # gcn, gat, sage, gin
    num_layers: int = 3
    hidden_dim: int = 128
    embedding_dim: int = 64
    
    # GAT specific
    gat_heads: int = 4
    gat_concat: bool = True
    
    # Pooling
    pooling: str = "mean"  # mean, max, add, topk, sag
    topk_ratio: float = 0.5
    
    # Regularization
    dropout: float = 0.3
    edge_dropout: float = 0.1
    node_dropout: float = 0.0
    residual: bool = True
    batch_norm: bool = True
    
    # Skip connections
    skip_connections: bool = True
    
    # Output
    output_activation: str = "sigmoid"  # sigmoid, tanh, none
    multi_task: bool = False  # Predict multiple scores
    num_tasks: int = 5  # If multi-task
    
    # Uncertainty
    predict_uncertainty: bool = False
    
    # Explainability
    return_attention: bool = False
    return_node_importance: bool = False


# =====================================================
# GNN Layer Factory
# =====================================================

def create_conv_layer(
    layer_type: str,
    in_dim: int,
    out_dim: int,
    config: GNNConfig
) -> nn.Module:
    """Create a graph convolution layer."""
    
    if layer_type == "gcn":
        return GCNConv(in_dim, out_dim)
    
    elif layer_type == "gat":
        return GATConv(
            in_dim, 
            out_dim // config.gat_heads if config.gat_concat else out_dim,
            heads=config.gat_heads,
            concat=config.gat_concat,
            dropout=config.dropout
        )
    
    elif layer_type == "sage":
        return SAGEConv(in_dim, out_dim)
    
    elif layer_type == "gin":
        mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )
        return GINConv(mlp)
    
    else:
        raise ValueError(f"Unknown layer type: {layer_type}")


# =====================================================
# Pooling Layer Factory
# =====================================================

class AdaptivePooling(nn.Module):
    """Wrapper for different pooling strategies."""
    
    def __init__(self, pooling_type: str, hidden_dim: int, topk_ratio: float = 0.5):
        super().__init__()
        self.pooling_type = pooling_type
        self.hidden_dim = hidden_dim
        self.topk_ratio = topk_ratio
        
        if pooling_type == "topk":
            self.pool = TopKPooling(hidden_dim, ratio=topk_ratio)
        elif pooling_type == "sag":
            self.pool = SAGPooling(hidden_dim, ratio=topk_ratio)
    
    def forward(self, x, edge_index, batch):
        if self.pooling_type == "mean":
            return global_mean_pool(x, batch)
        elif self.pooling_type == "max":
            return global_max_pool(x, batch)
        elif self.pooling_type == "add":
            return global_add_pool(x, batch)
        elif self.pooling_type in ["topk", "sag"]:
            x, edge_index, _, batch, _, _ = self.pool(x, edge_index, batch=batch)
            return global_mean_pool(x, batch)  # Pool again after hierarchical pooling
        else:
            return global_mean_pool(x, batch)


# =====================================================
# Enhanced GNN Model
# =====================================================

class UXGraphNetEnhanced(nn.Module):
    """
    Enhanced GNN model for structural UX analysis.
    
    Supports multiple architectures, pooling strategies,
    and advanced features like attention and uncertainty.
    """
    
    def __init__(
        self,
        input_dim: int,
        config: Optional[GNNConfig] = None
    ):
        super().__init__()
        
        self.config = config or GNNConfig()
        self.logger = get_logger(__name__)
        
        self.input_dim = input_dim
        self.hidden_dim = self.config.hidden_dim
        self.embedding_dim = self.config.embedding_dim
        self.num_layers = self.config.num_layers
        
        # Input projection (if needed)
        if input_dim != self.hidden_dim:
            self.input_proj = nn.Linear(input_dim, self.hidden_dim)
        else:
            self.input_proj = nn.Identity()
        
        # GNN layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        for i in range(self.num_layers):
            in_dim = self.hidden_dim if i > 0 else self.hidden_dim
            out_dim = self.hidden_dim
            
            # Create convolution layer
            conv = create_conv_layer(
                self.config.layer_type,
                in_dim,
                out_dim,
                self.config
            )
            self.convs.append(conv)
            
            # Normalization
            if self.config.batch_norm:
                self.norms.append(BatchNorm(out_dim))
            else:
                self.norms.append(nn.Identity())
            
            # Dropout
            self.dropouts.append(nn.Dropout(self.config.dropout))
        
        # Pooling
        self.pool = AdaptivePooling(
            self.config.pooling,
            self.hidden_dim,
            self.config.topk_ratio
        )
        
        # Embedding layer
        self.embedding_layer = nn.Sequential(
            nn.Linear(self.hidden_dim, self.embedding_dim),
            nn.ReLU(),
            nn.Dropout(self.config.dropout)
        )
        
        # Output layer(s)
        if self.config.multi_task:
            self.output_layer = nn.Linear(self.embedding_dim, self.config.num_tasks)
        else:
            self.output_layer = nn.Linear(self.embedding_dim, 1)
        
        # Uncertainty prediction (optional)
        if self.config.predict_uncertainty:
            self.uncertainty_layer = nn.Linear(self.embedding_dim, 1)
        
        # Skip connection projection
        if self.config.skip_connections:
            self.skip_proj = nn.ModuleList([
                nn.Linear(self.hidden_dim, self.hidden_dim) if i > 0 else nn.Identity()
                for i in range(self.num_layers)
            ])
        
        # Initialize weights
        self.reset_parameters()
        
        self.logger.info(
            f"Initialized UXGraphNetEnhanced with {self.num_layers} layers, "
            f"{self.config.layer_type} conv, {self.config.pooling} pooling"
        )
    
    def reset_parameters(self):
        """Initialize model parameters."""
        for conv in self.convs:
            if hasattr(conv, 'reset_parameters'):
                conv.reset_parameters()
        
        for norm in self.norms:
            if hasattr(norm, 'reset_parameters'):
                norm.reset_parameters()
        
        for module in [self.embedding_layer, self.output_layer]:
            for layer in module:
                if hasattr(layer, 'reset_parameters'):
                    layer.reset_parameters()
    
    def forward(
        self,
        data,
        return_embeddings: bool = True,
        return_attention: bool = False,
        return_node_importance: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with multiple return options.
        
        Args:
            data: PyG Data object
            return_embeddings: Whether to return graph embeddings
            return_attention: Whether to return attention weights
            return_node_importance: Whether to return node importance scores
            
        Returns:
            Dictionary with requested outputs
        """
        
        x, edge_index = data.x, data.edge_index
        
        # Handle batch dimension
        if not hasattr(data, "batch") or data.batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        else:
            batch = data.batch
        
        # Input projection
        x = self.input_proj(x)
        
        # Store for skip connections
        skip_x = x
        
        # Apply edge dropout during training
        if self.training and self.config.edge_dropout > 0:
            edge_index, edge_mask = dropout_edge(
                edge_index, 
                p=self.config.edge_dropout,
                force_undirected=True
            )
        
        # Apply node dropout during training
        if self.training and self.config.node_dropout > 0:
            x, node_mask, edge_index = dropout_node(
                x, 
                edge_index,
                p=self.config.node_dropout
            )
        
        # Graph convolution layers
        attention_weights = [] if return_attention else None
        node_importance = [] if return_node_importance else None
        
        for i, (conv, norm, dropout) in enumerate(
            zip(self.convs, self.norms, self.dropouts)
        ):
            # Apply convolution
            if self.config.layer_type == "gat" and return_attention:
                # GAT can return attention weights
                x, (attn, _) = conv(x, edge_index, return_attention_weights=True)
                attention_weights.append(attn)
            else:
                x = conv(x, edge_index)
            
            # Apply normalization
            x = norm(x)
            
            # Apply activation
            x = F.relu(x)
            
            # Apply dropout
            x = dropout(x)
            
            # Skip connection
            if self.config.skip_connections and i < len(self.skip_proj):
                x = x + self.skip_proj[i](skip_x)
                skip_x = x
        
        # Store node features for importance calculation
        if return_node_importance:
            # Simple importance based on activation magnitude
            node_importance = torch.norm(x, dim=1)
        
        # Global pooling
        x_pooled = self.pool(x, edge_index, batch)
        
        # Embedding
        embedding = self.embedding_layer(x_pooled)
        
        # Final output
        output = self.output_layer(embedding)
        
        # Apply activation
        if self.config.output_activation == "sigmoid":
            output = torch.sigmoid(output)
        elif self.config.output_activation == "tanh":
            output = torch.tanh(output)
        
        # Uncertainty (if enabled)
        uncertainty = None
        if self.config.predict_uncertainty:
            uncertainty = torch.softplus(self.uncertainty_layer(embedding))
        
        # Prepare return dictionary
        result = {
            'score': output.squeeze() if not self.config.multi_task else output,
            'embedding': embedding if return_embeddings else None,
        }
        
        if uncertainty is not None:
            result['uncertainty'] = uncertainty.squeeze()
        
        if return_attention and attention_weights:
            result['attention_weights'] = attention_weights
        
        if return_node_importance and node_importance is not None:
            result['node_importance'] = node_importance
        
        return result


# =====================================================
# Legacy Model (for backward compatibility)
# =====================================================

class UXGraphNet(nn.Module):
    """
    Legacy model for backward compatibility.
    
    Wraps the enhanced model with the original interface.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        embedding_dim: int = 64,
        dropout: float = 0.3
    ):
        super().__init__()
        
        config = GNNConfig(
            layer_type="gcn",
            num_layers=2,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            dropout=dropout,
            pooling="mean",
            skip_connections=False,
            batch_norm=False
        )
        
        self.model = UXGraphNetEnhanced(input_dim, config)
    
    def forward(self, data):
        result = self.model(data, return_embeddings=True)
        return result['score'], result['embedding']


# =====================================================
# Model Loading and Management
# =====================================================

def create_gnn_model(
    input_dim: int,
    model_type: str = "enhanced",
    **kwargs
) -> nn.Module:
    """
    Create a GNN model with specified configuration.
    
    Args:
        input_dim: Input feature dimension
        model_type: "enhanced" or "legacy"
        **kwargs: Model configuration parameters
        
    Returns:
        GNN model
    """
    
    if model_type == "legacy":
        return UXGraphNet(
            input_dim=input_dim,
            hidden_dim=kwargs.get('hidden_dim', 128),
            embedding_dim=kwargs.get('embedding_dim', 64),
            dropout=kwargs.get('dropout', 0.3)
        )
    else:
        config = GNNConfig(**kwargs)
        return UXGraphNetEnhanced(input_dim, config)


def load_gnn_model(
    input_dim: int,
    model_path: Optional[str] = None,
    model_type: str = "enhanced",
    device: str = None,
    **kwargs
) -> nn.Module:
    """
    Load a trained GNN model.
    
    Args:
        input_dim: Input feature dimension
        model_path: Path to saved model (optional)
        model_type: Type of model to load
        device: Device to load model to
        **kwargs: Additional model configuration
        
    Returns:
        Loaded model in eval mode
    """
    
    if device is None:
        device = settings.DEVICE
    
    # Create model
    model = create_gnn_model(input_dim, model_type, **kwargs)
    
    # Load weights if path provided
    if model_path is None:
        model_path = settings.MODEL_DIR / "gnn" / "gnn_model.pt"
    
    if model_path.exists():
        try:
            state_dict = torch.load(model_path, map_location='cpu')
            model.load_state_dict(state_dict)
            get_logger(__name__).info(f"Loaded model from {model_path}")
        except Exception as e:
            get_logger(__name__).warning(f"Failed to load model: {e}")
    
    # Move to device and set to eval mode
    model = model.to(device)
    model.eval()
    
    return model


# =====================================================
# Model Analysis Functions
# =====================================================

def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count trainable parameters in model."""
    
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    embeddings = sum(p.numel() for name, p in model.named_parameters() 
                     if 'embedding' in name and p.requires_grad)
    conv = sum(p.numel() for name, p in model.named_parameters() 
               if 'conv' in name and p.requires_grad)
    
    return {
        'total': total,
        'embeddings': embeddings,
        'convolution': conv,
        'other': total - embeddings - conv
    }


def get_model_summary(model: nn.Module) -> str:
    """Get a summary of model architecture."""
    
    summary = []
    summary.append("=" * 80)
    summary.append(f"Model: {model.__class__.__name__}")
    summary.append("=" * 80)
    
    # Count parameters
    param_counts = count_parameters(model)
    summary.append(f"Total parameters: {param_counts['total']:,}")
    summary.append(f"  - Embeddings: {param_counts['embeddings']:,}")
    summary.append(f"  - Convolution: {param_counts['convolution']:,}")
    summary.append(f"  - Other: {param_counts['other']:,}")
    
    # Architecture details
    summary.append("\nArchitecture:")
    
    if hasattr(model, 'config'):
        config = model.config
        summary.append(f"  - Layer type: {config.layer_type}")
        summary.append(f"  - Number of layers: {config.num_layers}")
        summary.append(f"  - Hidden dimension: {config.hidden_dim}")
        summary.append(f"  - Embedding dimension: {config.embedding_dim}")
        summary.append(f"  - Pooling: {config.pooling}")
        summary.append(f"  - Dropout: {config.dropout}")
        summary.append(f"  - Edge dropout: {config.edge_dropout}")
        summary.append(f"  - Skip connections: {config.skip_connections}")
        summary.append(f"  - Batch norm: {config.batch_norm}")
    
    summary.append("=" * 80)
    
    return "\n".join(summary)


# =====================================================
# Ensemble Model (for better predictions)
# =====================================================

class UXGraphEnsemble(nn.Module):
    """
    Ensemble of GNN models for more robust predictions.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_models: int = 5,
        model_type: str = "enhanced",
        **kwargs
    ):
        super().__init__()
        
        self.models = nn.ModuleList([
            create_gnn_model(input_dim, model_type, **kwargs)
            for _ in range(num_models)
        ])
        
        self.num_models = num_models
    
    def forward(self, data):
        """Forward pass through all models and aggregate."""
        
        scores = []
        embeddings = []
        
        for model in self.models:
            if isinstance(model, UXGraphNet):
                score, embedding = model(data)
                scores.append(score)
                embeddings.append(embedding)
            else:
                result = model(data)
                scores.append(result['score'])
                embeddings.append(result['embedding'])
        
        # Stack results
        scores = torch.stack(scores)
        embeddings = torch.stack(embeddings)
        
        # Aggregate (mean and std for uncertainty)
        mean_score = scores.mean(dim=0)
        std_score = scores.std(dim=0)
        mean_embedding = embeddings.mean(dim=0)
        
        return {
            'score': mean_score,
            'score_std': std_score,
            'embedding': mean_embedding,
            'individual_scores': scores,
            'individual_embeddings': embeddings
        }
    
    def load_models(self, model_paths: List[str]):
        """Load individual model weights."""
        for i, path in enumerate(model_paths):
            if i < len(self.models):
                state_dict = torch.load(path, map_location='cpu')
                self.models[i].load_state_dict(state_dict)


# =====================================================
# Utility Functions
# =====================================================

def get_default_config() -> GNNConfig:
    """Get default GNN configuration."""
    return GNNConfig()


def create_model_for_inference(
    input_dim: int,
    config: Optional[GNNConfig] = None
) -> UXGraphNetEnhanced:
    """Create a model optimized for inference."""
    
    if config is None:
        config = get_default_config()
    
    # Optimize for inference
    config.dropout = 0.0  # No dropout during inference
    config.edge_dropout = 0.0
    config.node_dropout = 0.0
    
    model = UXGraphNetEnhanced(input_dim, config)
    model.eval()
    
    return model