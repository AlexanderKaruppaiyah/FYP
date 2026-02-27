"""
Enhanced Fusion Inference

Responsible for:
- Multi-modal fusion of structural, tabular, and semantic features
- Multiple fusion architectures (concatenation, attention, gating)
- Uncertainty estimation and confidence scoring
- Ensemble methods for robust predictions
- Seamless fallback to adaptive weighting
- Model versioning and management
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict, Any, Union, List
from dataclasses import dataclass, field
import json

from app.core.config import settings
from app.core.logger import get_logger, PerformanceLogger
from app.services.domain_adaptation.adaptive_weighting import (
    apply_adaptive_weighting_enhanced,
    get_engine as get_weighting_engine
)


# =====================================================
# Data Classes
# =====================================================

@dataclass
class FusionResult:
    """Result of fusion inference."""
    
    final_score: float
    confidence: float
    method: str  # 'fusion_model', 'ensemble', 'weighted_fallback'
    component_scores: Dict[str, float]
    fusion_weights: Optional[Dict[str, float]] = None
    uncertainty: Optional[float] = None
    model_version: str = "unknown"
    processing_time_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)


@dataclass
class FusionConfig:
    """Configuration for fusion model."""
    
    # Architecture type
    fusion_type: str = "concat"  # 'concat', 'attention', 'gating', 'transformer'
    
    # Hidden dimensions
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.3
    use_batch_norm: bool = True
    
    # Attention mechanism
    num_attention_heads: int = 4
    
    # Gating mechanism
    use_gating: bool = True
    gate_hidden_dim: int = 64
    
    # Ensemble settings
    use_ensemble: bool = False
    num_ensemble_models: int = 3
    
    # Uncertainty
    predict_uncertainty: bool = True
    num_mc_samples: int = 10
    
    # Fallback thresholds
    confidence_threshold: float = 0.7
    fallback_on_low_confidence: bool = True
    
    # Input dimensions
    structural_dim: int = 64
    tabular_dim: int = 13  # From FEATURE_ORDER
    semantic_dim: int = 1


# =====================================================
# Enhanced Fusion Models
# =====================================================

class ConcatFusionModel(nn.Module):
    """Simple concatenation-based fusion."""
    
    def __init__(
        self,
        structural_dim: int,
        tabular_dim: int,
        semantic_dim: int,
        config: FusionConfig
    ):
        super().__init__()
        
        self.config = config
        input_dim = structural_dim + tabular_dim + semantic_dim
        
        # Feature projection
        self.input_proj = nn.Linear(input_dim, config.hidden_dims[0])
        
        # Main network
        layers = []
        prev_dim = config.hidden_dims[0]
        
        for i, hidden_dim in enumerate(config.hidden_dims[1:]):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if config.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(config.dropout))
            
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
        # Uncertainty head (optional)
        if config.predict_uncertainty:
            self.uncertainty_head = nn.Sequential(
                nn.Linear(prev_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Softplus()
            )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        structural: torch.Tensor,
        tabular: torch.Tensor,
        semantic: torch.Tensor,
        return_uncertainty: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        
        # Concatenate features
        x = torch.cat([structural, tabular, semantic], dim=1)
        
        # Project
        x = self.input_proj(x)
        x = F.relu(x)
        
        # Main network
        features = x
        for layer in self.network[:-2]:  # Skip output and activation
            features = layer(features)
        
        # Output
        output = self.network[-2](features)  # Linear
        score = self.network[-1](output)      # Sigmoid
        
        if return_uncertainty and hasattr(self, 'uncertainty_head'):
            uncertainty = self.uncertainty_head(features)
            return score, uncertainty
        
        return score


class AttentionFusionModel(nn.Module):
    """Attention-based fusion."""
    
    def __init__(
        self,
        structural_dim: int,
        tabular_dim: int,
        semantic_dim: int,
        config: FusionConfig
    ):
        super().__init__()
        
        self.config = config
        
        # Project each modality to same dimension
        self.structural_proj = nn.Linear(structural_dim, config.hidden_dims[0])
        self.tabular_proj = nn.Linear(tabular_dim, config.hidden_dims[0])
        self.semantic_proj = nn.Linear(semantic_dim, config.hidden_dims[0])
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            config.hidden_dims[0],
            config.num_attention_heads,
            dropout=config.dropout,
            batch_first=True
        )
        
        # Output network
        self.output_net = nn.Sequential(
            nn.Linear(config.hidden_dims[0], config.hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dims[1], 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        structural: torch.Tensor,
        tabular: torch.Tensor,
        semantic: torch.Tensor,
        return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        
        batch_size = structural.shape[0]
        
        # Project each modality
        struct_feat = self.structural_proj(structural).unsqueeze(1)  # [B, 1, D]
        tab_feat = self.tabular_proj(tabular).unsqueeze(1)           # [B, 1, D]
        sem_feat = self.semantic_proj(semantic).unsqueeze(1)         # [B, 1, D]
        
        # Stack for attention
        features = torch.cat([struct_feat, tab_feat, sem_feat], dim=1)  # [B, 3, D]
        
        # Self-attention
        attended, attention_weights = self.attention(
            features, features, features,
            need_weights=return_attention
        )
        
        # Pool (mean over modalities)
        pooled = attended.mean(dim=1)  # [B, D]
        
        # Output
        score = self.output_net(pooled)
        
        if return_attention:
            return score, attention_weights
        
        return score


class GatedFusionModel(nn.Module):
    """Gated fusion with modality-specific gates."""
    
    def __init__(
        self,
        structural_dim: int,
        tabular_dim: int,
        semantic_dim: int,
        config: FusionConfig
    ):
        super().__init__()
        
        self.config = config
        hidden_dim = config.hidden_dims[0]
        
        # Modality encoders
        self.structural_encoder = nn.Linear(structural_dim, hidden_dim)
        self.tabular_encoder = nn.Linear(tabular_dim, hidden_dim)
        self.semantic_encoder = nn.Linear(semantic_dim, hidden_dim)
        
        # Gates
        self.structural_gate = nn.Linear(hidden_dim, 1)
        self.tabular_gate = nn.Linear(hidden_dim, 1)
        self.semantic_gate = nn.Linear(hidden_dim, 1)
        
        # Fusion network
        self.fusion_net = nn.Sequential(
            nn.Linear(hidden_dim, config.hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dims[1], config.hidden_dims[2]),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dims[2], 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        structural: torch.Tensor,
        tabular: torch.Tensor,
        semantic: torch.Tensor,
        return_gates: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        
        # Encode each modality
        s_enc = F.relu(self.structural_encoder(structural))
        t_enc = F.relu(self.tabular_encoder(tabular))
        sem_enc = F.relu(self.semantic_encoder(semantic))
        
        # Compute gates
        s_gate = torch.sigmoid(self.structural_gate(s_enc))
        t_gate = torch.sigmoid(self.tabular_gate(t_enc))
        sem_gate = torch.sigmoid(self.semantic_gate(sem_enc))
        
        # Apply gates
        s_weighted = s_enc * s_gate
        t_weighted = t_enc * t_gate
        sem_weighted = sem_enc * sem_gate
        
        # Combine
        combined = s_weighted + t_weighted + sem_weighted
        
        # Final prediction
        score = self.fusion_net(combined)
        
        if return_gates:
            gates = torch.cat([s_gate, t_gate, sem_gate], dim=1)
            return score, gates
        
        return score


# =====================================================
# Fusion Ensemble
# =====================================================

class FusionEnsemble:
    """Ensemble of fusion models."""
    
    def __init__(
        self,
        structural_dim: int,
        tabular_dim: int,
        semantic_dim: int,
        num_models: int = 3,
        config: Optional[FusionConfig] = None
    ):
        self.models = []
        self.config = config or FusionConfig()
        
        # Create models with different fusion types
        fusion_types = ['concat', 'attention', 'gated']
        
        for i in range(num_models):
            fusion_type = fusion_types[i % len(fusion_types)]
            model_config = FusionConfig(**{**self.config.__dict__, 'fusion_type': fusion_type})
            
            model = create_fusion_model(
                structural_dim,
                tabular_dim,
                semantic_dim,
                model_config
            )
            self.models.append(model)
        
        self.num_models = num_models
        self.logger = get_logger(__name__)
    
    def to(self, device):
        for model in self.models:
            model.to(device)
        return self
    
    def eval(self):
        for model in self.models:
            model.eval()
        return self
    
    def __call__(
        self,
        structural: torch.Tensor,
        tabular: torch.Tensor,
        semantic: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        
        all_scores = []
        
        for model in self.models:
            score = model(structural, tabular, semantic)
            all_scores.append(score)
        
        all_scores = torch.stack(all_scores)
        mean_score = all_scores.mean(dim=0)
        std_score = all_scores.std(dim=0)
        
        return mean_score, std_score, all_scores


# =====================================================
# Fusion Model Factory
# =====================================================

def create_fusion_model(
    structural_dim: int,
    tabular_dim: int,
    semantic_dim: int,
    config: FusionConfig
) -> nn.Module:
    """Create fusion model based on configuration."""
    
    if config.fusion_type == "concat":
        return ConcatFusionModel(structural_dim, tabular_dim, semantic_dim, config)
    elif config.fusion_type == "attention":
        return AttentionFusionModel(structural_dim, tabular_dim, semantic_dim, config)
    elif config.fusion_type == "gated":
        return GatedFusionModel(structural_dim, tabular_dim, semantic_dim, config)
    else:
        raise ValueError(f"Unknown fusion type: {config.fusion_type}")


# =====================================================
# Fusion Inference Engine
# =====================================================

class FusionInferenceEngine:
    """Main engine for fusion inference."""
    
    def __init__(self, config: Optional[FusionConfig] = None):
        self.logger = get_logger(__name__)
        self.config = config or FusionConfig()
        self.device = settings.DEVICE
        
        # Model will be loaded on first use
        self.model = None
        self.ensemble = None
        self.model_version = self._get_model_version()
        
        self.logger.info(
            f"FusionInferenceEngine initialized with {self.config.fusion_type} fusion"
        )
    
    def _get_model_version(self) -> str:
        """Get model version."""
        model_path = settings.MODEL_DIR / "fusion" / "fusion_model.pt"
        if model_path.exists():
            # Use file modification time as version
            import time
            mtime = model_path.stat().st_mtime
            return f"fusion_v{int(mtime)}"
        return "fusion_v0"
    
    def _load_model(self):
        """Load fusion model (lazy loading)."""
        if self.model is not None or self.ensemble is not None:
            return
        
        with PerformanceLogger(self.logger, "load_fusion_model"):
            
            if self.config.use_ensemble:
                self.ensemble = FusionEnsemble(
                    self.config.structural_dim,
                    self.config.tabular_dim,
                    self.config.semantic_dim,
                    self.config.num_ensemble_models,
                    self.config
                )
                
                # Load ensemble models
                for i, model in enumerate(self.ensemble.models):
                    model_path = settings.MODEL_DIR / "fusion" / f"fusion_model_{i}.pt"
                    if model_path.exists():
                        model.load_state_dict(
                            torch.load(model_path, map_location='cpu')
                        )
                        self.logger.info(f"Loaded ensemble model {i} from {model_path}")
                
                self.ensemble = self.ensemble.to(self.device)
                self.ensemble.eval()
                self.logger.info(f"Loaded ensemble of {self.config.num_ensemble_models} models")
                
            else:
                self.model = create_fusion_model(
                    self.config.structural_dim,
                    self.config.tabular_dim,
                    self.config.semantic_dim,
                    self.config
                )
                
                model_path = settings.MODEL_DIR / "fusion" / "fusion_model.pt"
                if model_path.exists():
                    self.model.load_state_dict(
                        torch.load(model_path, map_location='cpu')
                    )
                    self.logger.info(f"Loaded fusion model from {model_path}")
                else:
                    self.logger.warning("No trained fusion model found")
                
                self.model = self.model.to(self.device)
                self.model.eval()
    
    def run(
        self,
        structural_embedding: Union[torch.Tensor, np.ndarray],
        tabular_features: Union[np.ndarray, torch.Tensor],
        semantic_score: float,
        structural_score: Optional[float] = None,
        tabular_score: Optional[float] = None,
        domain: str = "saas",
        domain_confidence: float = 1.0,
        return_details: bool = False
    ) -> Union[float, FusionResult]:
        """
        Run fusion inference.
        
        Args:
            structural_embedding: Embedding from GNN
            tabular_features: Tabular feature vector
            semantic_score: Semantic score
            structural_score: Optional structural score (for fallback)
            tabular_score: Optional tabular score (for fallback)
            domain: Predicted domain
            domain_confidence: Confidence in domain prediction
            return_details: Whether to return detailed result
            
        Returns:
            Final score or detailed result
        """
        
        with PerformanceLogger(self.logger, "fusion_inference"):
            
            warnings = []
            
            # Convert inputs to tensors
            if isinstance(structural_embedding, np.ndarray):
                structural_embedding = torch.from_numpy(structural_embedding)
            
            if isinstance(tabular_features, np.ndarray):
                tabular_features = torch.from_numpy(tabular_features)
            
            # Ensure correct dimensions
            if structural_embedding.dim() == 1:
                structural_embedding = structural_embedding.unsqueeze(0)
            if tabular_features.dim() == 1:
                tabular_features = tabular_features.unsqueeze(0)
            
            semantic_tensor = torch.tensor([[semantic_score]], dtype=torch.float32)
            
            # Move to device
            structural_embedding = structural_embedding.to(self.device)
            tabular_features = tabular_features.to(self.device)
            semantic_tensor = semantic_tensor.to(self.device)
            
            # Try model-based fusion first
            self._load_model()
            
            model_available = (self.model is not None or self.ensemble is not None)
            
            if model_available:
                try:
                    with torch.no_grad():
                        if self.ensemble:
                            mean_score, std_score, _ = self.ensemble(
                                structural_embedding,
                                tabular_features,
                                semantic_tensor
                            )
                            score = mean_score.item()
                            uncertainty = std_score.mean().item()
                            confidence = 1.0 - uncertainty
                            method = "ensemble"
                            
                        else:
                            if self.config.predict_uncertainty:
                                score_tensor, uncertainty_tensor = self.model(
                                    structural_embedding,
                                    tabular_features,
                                    semantic_tensor,
                                    return_uncertainty=True
                                )
                                score = score_tensor.item()
                                uncertainty = uncertainty_tensor.item()
                                confidence = 1.0 - uncertainty
                            else:
                                score_tensor = self.model(
                                    structural_embedding,
                                    tabular_features,
                                    semantic_tensor
                                )
                                score = score_tensor.item()
                                uncertainty = None
                                confidence = 1.0  # Default confidence
                            
                            method = f"fusion_{self.config.fusion_type}"
                    
                    # Check if confidence is high enough
                    if self.config.fallback_on_low_confidence and confidence < self.config.confidence_threshold:
                        warnings.append(f"Low confidence ({confidence:.3f}), falling back to weighting")
                        return self._fallback_to_weighting(
                            structural_score, tabular_score, semantic_score,
                            domain, domain_confidence, return_details, warnings
                        )
                    
                    self.logger.info(
                        f"Fusion score: {score:.4f} (confidence: {confidence:.3f}, method: {method})"
                    )
                    
                    if not return_details:
                        return score
                    
                    # Get fusion weights if available (for gated models)
                    fusion_weights = None
                    if hasattr(self.model, 'get_gates') and not self.ensemble:
                        _, gates = self.model(
                            structural_embedding,
                            tabular_features,
                            semantic_tensor,
                            return_gates=True
                        )
                        fusion_weights = {
                            'structural': gates[0, 0].item(),
                            'tabular': gates[0, 1].item(),
                            'semantic': gates[0, 2].item()
                        }
                    
                    return FusionResult(
                        final_score=score,
                        confidence=confidence,
                        method=method,
                        component_scores={
                            'structural': structural_score or 0.5,
                            'tabular': tabular_score or 0.5,
                            'semantic': semantic_score
                        },
                        fusion_weights=fusion_weights,
                        uncertainty=uncertainty,
                        model_version=self.model_version,
                        processing_time_ms=0.0,
                        warnings=warnings
                    )
                    
                except Exception as e:
                    self.logger.error(f"Fusion model inference failed: {e}")
                    warnings.append(f"Model error: {str(e)}")
                    # Fall through to fallback
            
            # Fallback to adaptive weighting
            return self._fallback_to_weighting(
                structural_score, tabular_score, semantic_score,
                domain, domain_confidence, return_details, warnings
            )
    
    def _fallback_to_weighting(
        self,
        structural_score: Optional[float],
        tabular_score: Optional[float],
        semantic_score: float,
        domain: str,
        domain_confidence: float,
        return_details: bool,
        warnings: List[str]
    ) -> Union[float, FusionResult]:
        """Fallback to adaptive weighting."""
        
        self.logger.info("Using adaptive weighting fallback")
        
        if structural_score is None or tabular_score is None:
            self.logger.warning("Missing component scores, using semantic score only")
            final_score = semantic_score
            confidence = 0.5
            
            if not return_details:
                return final_score
            
            return FusionResult(
                final_score=final_score,
                confidence=confidence,
                method="semantic_only",
                component_scores={
                    'structural': 0.0,
                    'tabular': 0.0,
                    'semantic': semantic_score
                },
                warnings=warnings + ["Missing component scores"]
            )
        
        # Use enhanced adaptive weighting
        weighting_engine = get_weighting_engine()
        weighted_result = weighting_engine.compute_weighted_score(
            structural_score,
            tabular_score,
            semantic_score,
            domain,
            domain_confidence,
            return_details=True
        )
        
        if not return_details:
            return weighted_result.final_score
        
        return FusionResult(
            final_score=weighted_result.final_score,
            confidence=weighted_result.confidence,
            method=f"weighted_{weighted_result.method}",
            component_scores=weighted_result.component_scores,
            fusion_weights=weighted_result.applied_weights,
            model_version="fallback",
            warnings=warnings
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the fusion model."""
        return {
            'fusion_type': self.config.fusion_type,
            'use_ensemble': self.config.use_ensemble,
            'num_ensemble_models': self.config.num_ensemble_models if self.config.use_ensemble else 1,
            'predict_uncertainty': self.config.predict_uncertainty,
            'model_version': self.model_version,
            'model_loaded': self.model is not None or self.ensemble is not None
        }


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def run_fusion_model(
    structural_embedding: torch.Tensor,
    tabular_features: np.ndarray,
    semantic_score: float,
    structural_score: float = None,
    tabular_score: float = None,
    domain: str = "saas"
) -> float:
    """
    Legacy function for backward compatibility.
    
    Returns final score only.
    """
    engine = get_engine()
    return engine.run(
        structural_embedding,
        tabular_features,
        semantic_score,
        structural_score,
        tabular_score,
        domain,
        return_details=False
    )


# =====================================================
# Enhanced Fusion Functions
# =====================================================

def run_fusion_enhanced(
    structural_embedding: Union[torch.Tensor, np.ndarray],
    tabular_features: Union[np.ndarray, torch.Tensor],
    semantic_score: float,
    structural_score: Optional[float] = None,
    tabular_score: Optional[float] = None,
    domain: str = "saas",
    domain_confidence: float = 1.0
) -> FusionResult:
    """
    Enhanced fusion with detailed results.
    """
    engine = get_engine()
    return engine.run(
        structural_embedding,
        tabular_features,
        semantic_score,
        structural_score,
        tabular_score,
        domain,
        domain_confidence,
        return_details=True
    )


def batch_fusion_inference(
    structural_embeddings: List[Union[torch.Tensor, np.ndarray]],
    tabular_features_list: List[Union[np.ndarray, torch.Tensor]],
    semantic_scores: List[float],
    structural_scores: Optional[List[float]] = None,
    tabular_scores: Optional[List[float]] = None,
    domains: Optional[List[str]] = None,
    domain_confidences: Optional[List[float]] = None
) -> List[FusionResult]:
    """
    Run fusion inference on multiple samples.
    """
    engine = get_engine()
    
    results = []
    for i, (struct_emb, tab_feat, sem_score) in enumerate(
        zip(structural_embeddings, tabular_features_list, semantic_scores)
    ):
        struct_score = structural_scores[i] if structural_scores else None
        tab_score = tabular_scores[i] if tabular_scores else None
        domain = domains[i] if domains else "saas"
        conf = domain_confidences[i] if domain_confidences else 1.0
        
        result = engine.run(
            struct_emb,
            tab_feat,
            sem_score,
            struct_score,
            tab_score,
            domain,
            conf,
            return_details=True
        )
        results.append(result)
    
    return results


# =====================================================
# Singleton instance
# =====================================================

_default_engine: Optional[FusionInferenceEngine] = None


def get_engine(config: Optional[FusionConfig] = None) -> FusionInferenceEngine:
    """Get or create default fusion engine."""
    global _default_engine
    if _default_engine is None or config is not None:
        _default_engine = FusionInferenceEngine(config)
    return _default_engine


# =====================================================
# Cleanup
# =====================================================

async def cleanup():
    """Clean up fusion engine resources."""
    global _default_engine
    _default_engine = None
    get_logger(__name__).info("Fusion engine cleaned up")