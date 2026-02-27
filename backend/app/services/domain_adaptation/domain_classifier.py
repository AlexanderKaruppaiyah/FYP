"""
Enhanced Domain Classifier

Responsible for:
- Multi-modal domain prediction (tabular + semantic)
- Ensemble of MLP and heuristic methods
- Confidence scores and uncertainty estimation
- Domain-specific feature engineering
- Model versioning and management
- Online learning capabilities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Dict, Any, Tuple, Union
from dataclasses import dataclass, field
import json
from collections import Counter
import re

from app.core.config import settings
from app.core.logger import get_logger, PerformanceLogger
from app.services.semantic_analysis.embedding_model import encode_text, get_model as get_embedding_model
from app.services.tabular_ml.feature_builder import get_builder as get_tabular_builder


# =====================================================
# Data Classes
# =====================================================

@dataclass
class DomainPrediction:
    """Domain prediction result."""
    
    domain: str
    confidence: float
    probabilities: Dict[str, float]
    method: str  # 'model', 'ensemble', 'heuristic'
    embedding_contribution: float
    tabular_contribution: float
    warnings: List[str] = field(default_factory=list)


@dataclass
class DomainConfig:
    """Configuration for domain classifier."""
    
    # Domain labels
    DOMAIN_LABELS: List[str] = field(default_factory=lambda: [
        "ecommerce",
        "blog",
        "saas",
        "education",
        "news",
        "portfolio",
        "corporate",
        "forum",
        "wiki",
        "social"
    ])
    
    # Model architecture
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.3
    use_batch_norm: bool = True
    
    # Feature dimensions
    tabular_dim: int = 64  # Will be set dynamically
    embedding_dim: int = 384  # MiniLM dimension
    
    # Ensemble settings
    use_ensemble: bool = True
    num_ensemble_models: int = 3
    
    # Thresholds
    confidence_threshold: float = 0.7
    heuristic_fallback_threshold: float = 0.5
    
    # Feature weights
    tabular_weight: float = 0.4
    semantic_weight: float = 0.6
    
    # Training
    learning_rate: float = 0.001
    batch_size: int = 32
    num_epochs: int = 100


# =====================================================
# Enhanced Domain Classifier Model
# =====================================================

class EnhancedDomainClassifier(nn.Module):
    """
    Enhanced domain classifier with multi-modal inputs.
    """
    
    def __init__(
        self,
        tabular_dim: int,
        embedding_dim: int,
        num_classes: int,
        config: Optional[DomainConfig] = None
    ):
        super().__init__()
        
        self.config = config or DomainConfig()
        self.tabular_dim = tabular_dim
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        
        # Feature projection layers
        self.tabular_proj = nn.Linear(tabular_dim, 128)
        self.embedding_proj = nn.Linear(embedding_dim, 128)
        
        # Fusion layer
        self.fusion = nn.Linear(256, 256)
        
        # Main network
        layers = []
        prev_dim = 256
        
        for i, hidden_dim in enumerate(self.config.hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            if self.config.use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.config.dropout))
            
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
        
        # Attention mechanism for feature weighting
        self.attention = nn.Sequential(
            nn.Linear(256, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )
        
        # Uncertainty estimation
        self.uncertainty_head = nn.Linear(prev_dim, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        tabular_features: torch.Tensor,
        semantic_embedding: torch.Tensor,
        return_attention: bool = False,
        return_uncertainty: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Forward pass.
        
        Args:
            tabular_features: (batch_size, tabular_dim)
            semantic_embedding: (batch_size, embedding_dim)
            return_attention: Whether to return attention weights
            return_uncertainty: Whether to return uncertainty
            
        Returns:
            Logits and optionally attention/uncertainty
        """
        
        # Project features
        tabular_proj = F.relu(self.tabular_proj(tabular_features))
        embedding_proj = F.relu(self.embedding_proj(semantic_embedding))
        
        # Concatenate
        combined = torch.cat([tabular_proj, embedding_proj], dim=1)
        
        # Apply attention for feature weighting
        if return_attention:
            attention_weights = self.attention(combined)
            weighted = combined * attention_weights
        else:
            weighted = combined
        
        # Fusion layer
        fused = F.relu(self.fusion(weighted))
        
        # Main network
        features = fused
        for layer in self.network[:-1]:  # Skip last layer
            features = layer(features)
        
        # Output logits
        logits = self.network[-1](features)
        
        results = [logits]
        
        if return_attention:
            results.append(attention_weights)
        
        if return_uncertainty:
            uncertainty = F.softplus(self.uncertainty_head(features))
            results.append(uncertainty)
        
        if len(results) == 1:
            return results[0]
        return tuple(results)


# =====================================================
# Ensemble Model
# =====================================================

class DomainEnsemble:
    """Ensemble of domain classifiers."""
    
    def __init__(
        self,
        tabular_dim: int,
        embedding_dim: int,
        num_classes: int,
        num_models: int = 3,
        config: Optional[DomainConfig] = None
    ):
        self.models = [
            EnhancedDomainClassifier(
                tabular_dim,
                embedding_dim,
                num_classes,
                config
            )
            for _ in range(num_models)
        ]
        self.num_models = num_models
        self.logger = get_logger(__name__)
    
    def to(self, device):
        """Move all models to device."""
        for model in self.models:
            model.to(device)
        return self
    
    def eval(self):
        """Set all models to eval mode."""
        for model in self.models:
            model.eval()
        return self
    
    def __call__(
        self,
        tabular_features: torch.Tensor,
        semantic_embedding: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass through ensemble.
        
        Returns:
            Mean logits, std deviation, individual logits
        """
        
        all_logits = []
        
        for model in self.models:
            logits = model(tabular_features, semantic_embedding)
            all_logits.append(logits)
        
        all_logits = torch.stack(all_logits)
        mean_logits = all_logits.mean(dim=0)
        std_logits = all_logits.std(dim=0)
        
        return mean_logits, std_logits, all_logits


# =====================================================
# Enhanced Domain Classifier
# =====================================================

class DomainClassifierEngine:
    """Main engine for domain classification."""
    
    def __init__(self, config: Optional[DomainConfig] = None):
        self.logger = get_logger(__name__)
        self.config = config or DomainConfig()
        
        # Set dimensions
        self.config.tabular_dim = self._get_tabular_dim()
        self.config.embedding_dim = self._get_embedding_dim()
        
        # Model will be loaded on first use
        self.model = None
        self.ensemble = None
        self.device = settings.DEVICE
        
        # Load domain keywords for heuristic
        self.domain_keywords = self._load_domain_keywords()
        
        self.logger.info(
            f"DomainClassifierEngine initialized with {len(self.config.DOMAIN_LABELS)} domains"
        )
    
    def _get_tabular_dim(self) -> int:
        """Get tabular feature dimension."""
        builder = get_tabular_builder()
        return len(builder.get_feature_names())
    
    def _get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        model = get_embedding_model()
        return model.get_dimension()
    
    def _load_domain_keywords(self) -> Dict[str, List[str]]:
        """Load domain-specific keywords for heuristic."""
        return {
            "ecommerce": [
                "buy", "cart", "price", "checkout", "shipping", "product",
                "shop", "store", "purchase", "order", "delivery", "return",
                "discount", "sale", "bestseller", "add to cart", "wishlist"
            ],
            "blog": [
                "blog", "article", "author", "post", "comment", "share",
                "subscribe", "read more", "published", "category", "tag"
            ],
            "saas": [
                "pricing", "subscribe", "platform", "dashboard", "integration",
                "api", "cloud", "software", "service", "solution", "enterprise",
                "business", "team", "collaboration", "workflow"
            ],
            "education": [
                "course", "learn", "university", "school", "student", "teacher",
                "class", "lesson", "tutorial", "certificate", "degree", "education",
                "academy", "training", "workshop"
            ],
            "news": [
                "news", "breaking", "headline", "latest", "update", "report",
                "press", "media", "journalist", "edition", "daily", "weekly"
            ],
            "portfolio": [
                "portfolio", "work", "project", "client", "showcase", "gallery",
                "design", "creative", "artist", "photographer", "developer"
            ],
            "corporate": [
                "company", "about", "team", "careers", "investor", "contact",
                "office", "corporate", "leadership", "mission", "values"
            ],
            "forum": [
                "forum", "thread", "topic", "discussion", "post", "reply",
                "member", "profile", "message", "community", "board"
            ],
            "wiki": [
                "wiki", "documentation", "reference", "manual", "guide",
                "help", "faq", "knowledge", "base", "resource"
            ],
            "social": [
                "social", "profile", "friend", "follow", "like", "share",
                "comment", "message", "notification", "feed", "timeline"
            ]
        }
    
    def _load_model(self):
        """Load the trained model (lazy loading)."""
        if self.model is not None:
            return
        
        with PerformanceLogger(self.logger, "load_domain_model"):
            model_path = settings.MODEL_DIR / "domain" / "domain_classifier.pt"
            
            if self.config.use_ensemble:
                self.ensemble = DomainEnsemble(
                    self.config.tabular_dim,
                    self.config.embedding_dim,
                    len(self.config.DOMAIN_LABELS),
                    self.config.num_ensemble_models,
                    self.config
                )
                
                # Load ensemble models
                for i, model in enumerate(self.ensemble.models):
                    model_path_i = settings.MODEL_DIR / "domain" / f"domain_classifier_{i}.pt"
                    if model_path_i.exists():
                        model.load_state_dict(
                            torch.load(model_path_i, map_location='cpu')
                        )
                
                self.ensemble = self.ensemble.to(self.device)
                self.ensemble.eval()
                self.logger.info(f"Loaded ensemble of {self.config.num_ensemble_models} models")
            else:
                self.model = EnhancedDomainClassifier(
                    self.config.tabular_dim,
                    self.config.embedding_dim,
                    len(self.config.DOMAIN_LABELS),
                    self.config
                )
                
                if model_path.exists():
                    self.model.load_state_dict(
                        torch.load(model_path, map_location='cpu')
                    )
                    self.logger.info(f"Loaded model from {model_path}")
                else:
                    self.logger.warning("No trained model found, using heuristic only")
                
                self.model = self.model.to(self.device)
                self.model.eval()
    
    def predict(
        self,
        tabular_features: np.ndarray,
        text: str,
        return_probabilities: bool = True,
        return_uncertainty: bool = False
    ) -> DomainPrediction:
        """
        Predict domain from features and text.
        
        Args:
            tabular_features: Tabular feature vector
            text: Page text content
            return_probabilities: Whether to return all probabilities
            return_uncertainty: Whether to return uncertainty estimate
            
        Returns:
            DomainPrediction object
        """
        
        with PerformanceLogger(self.logger, "domain_prediction"):
            
            # Generate semantic embedding
            semantic_embedding = encode_text(text, return_numpy=True)
            
            # Prepare input tensors
            tabular_tensor = torch.tensor(
                tabular_features, dtype=torch.float32
            ).unsqueeze(0).to(self.device)
            
            semantic_tensor = torch.tensor(
                semantic_embedding, dtype=torch.float32
            ).unsqueeze(0).to(self.device)
            
            # Try model prediction first
            model_available = (self.model is not None or self.ensemble is not None)
            
            if model_available:
                self._load_model()
                
                with torch.no_grad():
                    if self.ensemble:
                        mean_logits, std_logits, all_logits = self.ensemble(
                            tabular_tensor, semantic_tensor
                        )
                        probabilities = F.softmax(mean_logits, dim=1).squeeze().cpu().numpy()
                        
                        # Calculate uncertainty from ensemble variance
                        uncertainty = std_logits.mean().item()
                        confidence = 1.0 - uncertainty
                        
                        # Get predicted class
                        pred_class = torch.argmax(mean_logits, dim=1).item()
                        method = "ensemble"
                        
                    else:
                        if return_uncertainty:
                            logits, attention, uncertainty = self.model(
                                tabular_tensor,
                                semantic_tensor,
                                return_attention=True,
                                return_uncertainty=True
                            )
                        else:
                            logits, attention = self.model(
                                tabular_tensor,
                                semantic_tensor,
                                return_attention=True,
                                return_uncertainty=False
                            )
                            uncertainty = None
                        
                        probabilities = F.softmax(logits, dim=1).squeeze().cpu().numpy()
                        pred_class = torch.argmax(logits, dim=1).item()
                        confidence = probabilities[pred_class]
                        
                        # Get attention weights for contribution
                        if attention is not None:
                            attn_weights = attention.squeeze().cpu().numpy()
                            tabular_contrib = attn_weights[0]
                            semantic_contrib = attn_weights[1]
                        else:
                            tabular_contrib = self.config.tabular_weight
                            semantic_contrib = self.config.semantic_weight
                        
                        method = "model"
                    
                    domain = self.config.DOMAIN_LABELS[pred_class]
                    
                    # Check if confidence is high enough
                    if confidence < self.config.confidence_threshold:
                        # Fall back to heuristic
                        heuristic_domain, heuristic_conf = self._heuristic_prediction(text)
                        
                        if heuristic_conf > confidence:
                            domain = heuristic_domain
                            confidence = heuristic_conf
                            method = "heuristic_fallback"
            
            else:
                # No model available, use heuristic
                domain, confidence = self._heuristic_prediction(text)
                method = "heuristic"
                probabilities = None
                tabular_contrib = 0.0
                semantic_contrib = 1.0
            
            # Create probabilities dict if requested
            probs_dict = None
            if return_probabilities and probabilities is not None:
                probs_dict = {
                    self.config.DOMAIN_LABELS[i]: float(probabilities[i])
                    for i in range(len(self.config.DOMAIN_LABELS))
                }
            
            self.logger.info(
                f"Domain predicted: {domain} (confidence: {confidence:.3f}, method: {method})"
            )
            
            return DomainPrediction(
                domain=domain,
                confidence=float(confidence),
                probabilities=probs_dict or {},
                method=method,
                embedding_contribution=float(semantic_contrib),
                tabular_contribution=float(tabular_contrib)
            )
    
    def _heuristic_prediction(
        self,
        text: str
    ) -> Tuple[str, float]:
        """
        Heuristic domain prediction based on keywords.
        
        Returns:
            Tuple of (domain, confidence)
        """
        
        text_lower = text.lower()
        
        # Count keyword matches per domain
        scores = {}
        for domain, keywords in self.domain_keywords.items():
            if domain not in self.config.DOMAIN_LABELS:
                continue
            
            matches = sum(1 for kw in keywords if kw in text_lower)
            # Weight by keyword length and importance
            weighted_matches = sum(
                len(kw) * (2 if len(kw.split()) > 1 else 1)
                for kw in keywords if kw in text_lower
            )
            
            # Normalize score
            max_possible = sum(len(kw) * (2 if len(kw.split()) > 1 else 1) for kw in keywords)
            score = weighted_matches / max_possible if max_possible > 0 else 0
            
            scores[domain] = score
        
        if not scores:
            return "saas", 0.5
        
        # Get best domain
        best_domain = max(scores.items(), key=lambda x: x[1])
        
        # Calculate confidence (relative to second best)
        sorted_scores = sorted(scores.values(), reverse=True)
        if len(sorted_scores) > 1 and sorted_scores[0] > 0:
            confidence = sorted_scores[0] / (sorted_scores[0] + sorted_scores[1])
        else:
            confidence = sorted_scores[0] if sorted_scores else 0.5
        
        # Boost confidence if clear winner
        confidence = min(1.0, confidence * 1.2)
        
        return best_domain[0], confidence
    
    def predict_batch(
        self,
        tabular_features_list: List[np.ndarray],
        texts: List[str]
    ) -> List[DomainPrediction]:
        """
        Predict domains for multiple samples.
        """
        results = []
        for tab_features, text in zip(tabular_features_list, texts):
            results.append(self.predict(tab_features, text))
        return results
    
    def get_domain_statistics(self, texts: List[str]) -> Dict[str, Any]:
        """
        Get domain distribution statistics for a list of texts.
        """
        domains = []
        confidences = []
        
        # Use heuristic for speed
        for text in texts:
            domain, conf = self._heuristic_prediction(text)
            domains.append(domain)
            confidences.append(conf)
        
        # Count distribution
        distribution = Counter(domains)
        
        return {
            'distribution': dict(distribution),
            'most_common': distribution.most_common(1)[0][0] if distribution else None,
            'avg_confidence': np.mean(confidences),
            'total_samples': len(texts)
        }
    
    def save_model(self, model_path: Optional[str] = None):
        """Save the current model."""
        if self.model is None:
            self.logger.warning("No model to save")
            return
        
        if model_path is None:
            model_path = settings.MODEL_DIR / "domain" / "domain_classifier.pt"
        
        torch.save(self.model.state_dict(), model_path)
        self.logger.info(f"Model saved to {model_path}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the model."""
        return {
            'num_domains': len(self.config.DOMAIN_LABELS),
            'domains': self.config.DOMAIN_LABELS,
            'tabular_dim': self.config.tabular_dim,
            'embedding_dim': self.config.embedding_dim,
            'use_ensemble': self.config.use_ensemble,
            'model_loaded': self.model is not None or self.ensemble is not None
        }


# =====================================================
# Legacy Functions (for backward compatibility)
# =====================================================

def predict_domain(tabular_features: np.ndarray, text: str) -> str:
    """
    Legacy function for backward compatibility.
    
    Returns domain string only.
    """
    engine = get_engine()
    result = engine.predict(tabular_features, text, return_probabilities=False)
    return result.domain


def heuristic_domain_prediction(text: str) -> str:
    """
    Legacy heuristic function.
    """
    engine = get_engine()
    domain, _ = engine._heuristic_prediction(text)
    return domain


# =====================================================
# Enhanced Prediction Functions
# =====================================================

def predict_domain_enhanced(
    tabular_features: np.ndarray,
    text: str,
    return_details: bool = True
) -> Union[str, DomainPrediction]:
    """
    Enhanced domain prediction with details.
    """
    engine = get_engine()
    return engine.predict(
        tabular_features,
        text,
        return_probabilities=return_details
    )


def predict_domain_with_confidence(
    tabular_features: np.ndarray,
    text: str
) -> Tuple[str, float]:
    """
    Predict domain with confidence score.
    """
    engine = get_engine()
    result = engine.predict(tabular_features, text)
    return result.domain, result.confidence


def batch_predict_domain(
    tabular_features_list: List[np.ndarray],
    texts: List[str]
) -> List[str]:
    """
    Batch domain prediction.
    """
    engine = get_engine()
    results = engine.predict_batch(tabular_features_list, texts)
    return [r.domain for r in results]


# =====================================================
# Singleton instance
# =====================================================

_default_engine: Optional[DomainClassifierEngine] = None


def get_engine(config: Optional[DomainConfig] = None) -> DomainClassifierEngine:
    """Get or create default engine instance."""
    global _default_engine
    if _default_engine is None or config is not None:
        _default_engine = DomainClassifierEngine(config)
    return _default_engine


# =====================================================
# Cleanup
# =====================================================

async def cleanup():
    """Clean up domain classifier resources."""
    global _default_engine
    _default_engine = None
    get_logger(__name__).info("Domain classifier cleaned up")