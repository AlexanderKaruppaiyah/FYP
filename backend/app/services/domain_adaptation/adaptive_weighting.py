"""
Enhanced Adaptive Weighting

Responsible for:
- Domain-specific metric weighting
- Confidence-based weight adjustment
- Dynamic weight adaptation based on content analysis
- Multi-dimensional scoring with sub-metrics
- Weight smoothing and interpolation
- Fallback strategies for unknown domains
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import numpy as np
from collections import defaultdict

from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Data Classes
# =====================================================

@dataclass
class WeightConfig:
    """Configuration for adaptive weighting."""
    
    # Base weights by domain
    base_weights: Dict[str, Dict[str, float]]
    
    # Confidence thresholds
    confidence_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "low": 0.3,
        "medium": 0.6,
        "high": 0.8
    })
    
    # Weight adjustment factors based on confidence
    confidence_factors: Dict[str, float] = field(default_factory=lambda: {
        "low": 0.5,     # Reduce influence of low-confidence metrics
        "medium": 1.0,  # Normal influence
        "high": 1.2     # Boost high-confidence metrics
    })
    
    # Smoothing parameters
    smoothing_window: int = 3
    interpolation_method: str = "linear"  # 'linear', 'quadratic'
    
    # Fallback weights
    fallback_weights: Dict[str, float] = field(default_factory=lambda: {
        "structural": 0.33,
        "tabular": 0.33,
        "semantic": 0.34
    })


@dataclass
class WeightedResult:
    """Result of adaptive weighting."""
    
    final_score: float
    component_scores: Dict[str, float]
    applied_weights: Dict[str, float]
    domain: str
    confidence: float
    method: str  # 'domain_specific', 'confidence_adjusted', 'fallback'
    component_details: Dict[str, Dict[str, Any]] = field(default_factory=dict)


# =====================================================
# Enhanced Domain Weights
# =====================================================

# Extended domain weights with sub-metrics
DOMAIN_WEIGHTS_ENHANCED = {
    "ecommerce": {
        "structural": {
            "weight": 0.4,
            "submetrics": {
                "navigation": 0.3,
                "product_layout": 0.4,
                "checkout_flow": 0.3
            }
        },
        "tabular": {
            "weight": 0.4,
            "submetrics": {
                "interaction_density": 0.3,
                "form_complexity": 0.4,
                "visual_density": 0.3
            }
        },
        "semantic": {
            "weight": 0.2,
            "submetrics": {
                "product_descriptions": 0.5,
                "cta_clarity": 0.3,
                "trust_signals": 0.2
            }
        }
    },
    "blog": {
        "structural": {
            "weight": 0.2,
            "submetrics": {
                "article_layout": 0.4,
                "readability_structure": 0.4,
                "navigation": 0.2
            }
        },
        "tabular": {
            "weight": 0.2,
            "submetrics": {
                "content_density": 0.4,
                "media_ratio": 0.3,
                "interaction_density": 0.3
            }
        },
        "semantic": {
            "weight": 0.6,
            "submetrics": {
                "readability": 0.4,
                "engagement": 0.3,
                "clarity": 0.3
            }
        }
    },
    "saas": {
        "structural": {
            "weight": 0.4,
            "submetrics": {
                "dashboard_layout": 0.4,
                "workflow": 0.3,
                "navigation": 0.3
            }
        },
        "tabular": {
            "weight": 0.4,
            "submetrics": {
                "data_density": 0.4,
                "interaction_complexity": 0.3,
                "form_efficiency": 0.3
            }
        },
        "semantic": {
            "weight": 0.2,
            "submetrics": {
                "feature_clarity": 0.4,
                "technical_accuracy": 0.3,
                "onboarding_clarity": 0.3
            }
        }
    },
    "education": {
        "structural": {
            "weight": 0.3,
            "submetrics": {
                "course_layout": 0.4,
                "navigation": 0.3,
                "progress_tracking": 0.3
            }
        },
        "tabular": {
            "weight": 0.3,
            "submetrics": {
                "content_organization": 0.4,
                "interactive_elements": 0.3,
                "accessibility": 0.3
            }
        },
        "semantic": {
            "weight": 0.4,
            "submetrics": {
                "educational_clarity": 0.4,
                "learning_objectives": 0.3,
                "engagement": 0.3
            }
        }
    },
    "news": {
        "structural": {
            "weight": 0.2,
            "submetrics": {
                "article_layout": 0.3,
                "headline_presentation": 0.4,
                "navigation": 0.3
            }
        },
        "tabular": {
            "weight": 0.3,
            "submetrics": {
                "content_density": 0.4,
                "media_integration": 0.3,
                "update_frequency": 0.3
            }
        },
        "semantic": {
            "weight": 0.5,
            "submetrics": {
                "headline_clarity": 0.3,
                "article_readability": 0.4,
                "credibility": 0.3
            }
        }
    },
    "portfolio": {
        "structural": {
            "weight": 0.4,
            "submetrics": {
                "gallery_layout": 0.4,
                "project_showcase": 0.3,
                "navigation": 0.3
            }
        },
        "tabular": {
            "weight": 0.3,
            "submetrics": {
                "visual_density": 0.5,
                "media_ratio": 0.3,
                "interaction_density": 0.2
            }
        },
        "semantic": {
            "weight": 0.3,
            "submetrics": {
                "project_descriptions": 0.5,
                "personal_branding": 0.3,
                "contact_clarity": 0.2
            }
        }
    },
    "corporate": {
        "structural": {
            "weight": 0.3,
            "submetrics": {
                "professional_layout": 0.4,
                "information_hierarchy": 0.3,
                "navigation": 0.3
            }
        },
        "tabular": {
            "weight": 0.3,
            "submetrics": {
                "data_presentation": 0.4,
                "formality": 0.3,
                "consistency": 0.3
            }
        },
        "semantic": {
            "weight": 0.4,
            "submetrics": {
                "professional_tone": 0.4,
                "clarity": 0.3,
                "value_proposition": 0.3
            }
        }
    },
    "forum": {
        "structural": {
            "weight": 0.3,
            "submetrics": {
                "thread_layout": 0.4,
                "user_navigation": 0.3,
                "interaction_flow": 0.3
            }
        },
        "tabular": {
            "weight": 0.4,
            "submetrics": {
                "post_density": 0.4,
                "user_engagement": 0.3,
                "community_features": 0.3
            }
        },
        "semantic": {
            "weight": 0.3,
            "submetrics": {
                "discussion_clarity": 0.4,
                "community_tone": 0.3,
                "moderation_clarity": 0.3
            }
        }
    },
    "wiki": {
        "structural": {
            "weight": 0.3,
            "submetrics": {
                "content_organization": 0.4,
                "navigation": 0.3,
                "search_integration": 0.3
            }
        },
        "tabular": {
            "weight": 0.3,
            "submetrics": {
                "information_density": 0.4,
                "cross_referencing": 0.3,
                "media_integration": 0.3
            }
        },
        "semantic": {
            "weight": 0.4,
            "submetrics": {
                "explanatory_clarity": 0.4,
                "accuracy": 0.3,
                "comprehensiveness": 0.3
            }
        }
    },
    "social": {
        "structural": {
            "weight": 0.3,
            "submetrics": {
                "feed_layout": 0.4,
                "interaction_design": 0.3,
                "navigation": 0.3
            }
        },
        "tabular": {
            "weight": 0.3,
            "submetrics": {
                "content_stream": 0.4,
                "engagement_metrics": 0.3,
                "media_density": 0.3
            }
        },
        "semantic": {
            "weight": 0.4,
            "submetrics": {
                "conversational_tone": 0.4,
                "engagement_clarity": 0.3,
                "community_guidelines": 0.3
            }
        }
    }
}


# =====================================================
# Enhanced Adaptive Weighting
# =====================================================

class AdaptiveWeightingEngine:
    """Main engine for adaptive weighting."""
    
    def __init__(self, config: Optional[WeightConfig] = None):
        self.logger = get_logger(__name__)
        self.config = config or WeightConfig(
            base_weights=DOMAIN_WEIGHTS_ENHANCED
        )
        
        # Cache for computed weights
        self.weight_cache = {}
        
        self.logger.info("AdaptiveWeightingEngine initialized")
    
    def compute_weighted_score(
        self,
        structural_score: float,
        tabular_score: float,
        semantic_score: float,
        domain: str,
        domain_confidence: float = 1.0,
        component_scores: Optional[Dict[str, Dict[str, float]]] = None,
        return_details: bool = False
    ) -> Union[float, WeightedResult]:
        """
        Compute adaptive weighted score with optional details.
        
        Args:
            structural_score: Score from structural analysis
            tabular_score: Score from tabular analysis
            semantic_score: Score from semantic analysis
            domain: Predicted domain
            domain_confidence: Confidence in domain prediction (0-1)
            component_scores: Optional detailed component scores
            return_details: Whether to return detailed result
            
        Returns:
            Weighted score or detailed result
        """
        
        with PerformanceLogger(self.logger, "adaptive_weighting"):
            
            # Get base weights for domain
            weights = self._get_weights_for_domain(domain)
            
            # Apply confidence-based adjustment
            adjusted_weights = self._adjust_weights_by_confidence(
                weights,
                domain_confidence,
                {
                    'structural': structural_score,
                    'tabular': tabular_score,
                    'semantic': semantic_score
                }
            )
            
            # Compute final score
            final_score = (
                adjusted_weights['structural'] * structural_score +
                adjusted_weights['tabular'] * tabular_score +
                adjusted_weights['semantic'] * semantic_score
            )
            
            # Apply smoothing if needed
            final_score = self._smooth_score(final_score, domain)
            
            # Determine method used
            if domain in self.config.base_weights:
                if domain_confidence < self.config.confidence_thresholds['low']:
                    method = 'fallback'
                else:
                    method = 'confidence_adjusted' if domain_confidence < 0.9 else 'domain_specific'
            else:
                method = 'fallback'
            
            self.logger.info(
                f"Weighted score: {final_score:.4f} "
                f"(domain: {domain}, conf: {domain_confidence:.2f}, method: {method})"
            )
            
            if not return_details:
                return final_score
            
            # Build detailed result
            component_details = {}
            if component_scores:
                for category, submetrics in component_scores.items():
                    if category in weights.get('submetrics', {}):
                        weighted_sub = sum(
                            submetrics.get(name, 0) * weight
                            for name, weight in weights['submetrics'][category].items()
                            if name in submetrics
                        )
                        component_details[category] = {
                            'score': weighted_sub,
                            'submetrics': submetrics
                        }
            
            return WeightedResult(
                final_score=final_score,
                component_scores={
                    'structural': structural_score,
                    'tabular': tabular_score,
                    'semantic': semantic_score
                },
                applied_weights=adjusted_weights,
                domain=domain,
                confidence=domain_confidence,
                method=method,
                component_details=component_details
            )
    
    def _get_weights_for_domain(self, domain: str) -> Dict[str, float]:
        """Get base weights for a domain."""
        
        # Check cache
        cache_key = f"weights_{domain}"
        if cache_key in self.weight_cache:
            return self.weight_cache[cache_key]
        
        # Get domain weights
        if domain in self.config.base_weights:
            domain_config = self.config.base_weights[domain]
            weights = {
                'structural': domain_config['structural']['weight'],
                'tabular': domain_config['tabular']['weight'],
                'semantic': domain_config['semantic']['weight']
            }
            
            # Also store submetrics
            weights['submetrics'] = {
                'structural': domain_config['structural'].get('submetrics', {}),
                'tabular': domain_config['tabular'].get('submetrics', {}),
                'semantic': domain_config['semantic'].get('submetrics', {})
            }
        else:
            self.logger.warning(f"Unknown domain '{domain}', using fallback weights")
            weights = self.config.fallback_weights.copy()
            weights['submetrics'] = {}
        
        # Cache weights
        self.weight_cache[cache_key] = weights
        
        return weights
    
    def _adjust_weights_by_confidence(
        self,
        weights: Dict[str, float],
        domain_confidence: float,
        scores: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Adjust weights based on domain confidence and component scores.
        """
        
        # Start with base weights
        adjusted = weights.copy()
        
        # Remove submetrics if present
        if 'submetrics' in adjusted:
            del adjusted['submetrics']
        
        # If confidence is very low, use fallback
        if domain_confidence < self.config.confidence_thresholds['low']:
            return self.config.fallback_weights.copy()
        
        # Apply confidence-based adjustment
        if domain_confidence < self.config.confidence_thresholds['medium']:
            # Low confidence: move towards fallback
            factor = domain_confidence / self.config.confidence_thresholds['medium']
            for key in adjusted:
                fallback = self.config.fallback_weights[key]
                adjusted[key] = (1 - factor) * fallback + factor * adjusted[key]
        
        # Boost weights for high-scoring components
        for category, score in scores.items():
            if category in adjusted:
                if score > 0.8:  # Excellent score
                    adjusted[category] *= self.config.confidence_factors['high']
                elif score < 0.3:  # Poor score
                    adjusted[category] *= self.config.confidence_factors['low']
        
        # Normalize weights to sum to 1
        total = sum(adjusted.values())
        if total > 0:
            adjusted = {k: v / total for k, v in adjusted.items()}
        
        return adjusted
    
    def _smooth_score(self, score: float, domain: str) -> float:
        """Apply smoothing to score."""
        
        # Ensure score is in valid range
        score = max(0.0, min(1.0, score))
        
        # Apply domain-specific adjustments
        if domain == "ecommerce":
            # E-commerce sites often have slightly lower scores due to complexity
            score = score * 0.95 + 0.05
        elif domain == "blog":
            # Blogs often have higher semantic scores
            score = score * 1.05
            score = min(1.0, score)
        elif domain == "saas":
            # SaaS platforms can have variable scores
            pass
        
        return score
    
    def get_optimal_weights(
        self,
        domain: str,
        content_type: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Get optimal weights for a domain and content type.
        """
        
        weights = self._get_weights_for_domain(domain).copy()
        
        # Remove submetrics if present
        if 'submetrics' in weights:
            del weights['submetrics']
        
        # Adjust based on content type
        if content_type == "content_heavy":
            weights['semantic'] *= 1.2
            weights['structural'] *= 0.9
        elif content_type == "interaction_heavy":
            weights['tabular'] *= 1.2
            weights['semantic'] *= 0.9
        elif content_type == "visual_heavy":
            weights['structural'] *= 1.2
            weights['tabular'] *= 0.9
        
        # Normalize
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}
        
        return weights
    
    def get_submetric_weights(
        self,
        domain: str,
        category: str
    ) -> Dict[str, float]:
        """
        Get submetric weights for a specific category.
        """
        weights = self._get_weights_for_domain(domain)
        return weights.get('submetrics', {}).get(category, {})
    
    def analyze_weight_distribution(
        self,
        domains: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Analyze weight distribution across domains.
        """
        
        if domains is None:
            domains = list(self.config.base_weights.keys())
        
        analysis = {}
        
        for domain in domains:
            weights = self._get_weights_for_domain(domain)
            
            # Calculate entropy of weight distribution
            probs = list(weights.values())
            entropy = -sum(p * np.log(p) for p in probs if p > 0)
            max_entropy = np.log(3)  # Max for 3 categories
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
            
            # Find dominant category
            dominant = max(weights.items(), key=lambda x: x[1])
            
            analysis[domain] = {
                'weights': weights,
                'dominant_category': dominant[0],
                'dominant_weight': dominant[1],
                'entropy': float(entropy),
                'normalized_entropy': float(normalized_entropy),
                'balance': float(1 - normalized_entropy)  # 1 = balanced, 0 = skewed
            }
        
        return analysis
    
    def suggest_weights_for_new_domain(
        self,
        similar_domains: List[str],
        similarity_scores: List[float]
    ) -> Dict[str, float]:
        """
        Suggest weights for a new domain based on similar domains.
        """
        
        if not similar_domains or len(similar_domains) != len(similarity_scores):
            return self.config.fallback_weights.copy()
        
        # Weighted average of weights from similar domains
        suggested = defaultdict(float)
        total_weight = sum(similarity_scores)
        
        for domain, sim_score in zip(similar_domains, similarity_scores):
            weights = self._get_weights_for_domain(domain)
            for category, weight in weights.items():
                if category != 'submetrics':
                    suggested[category] += weight * (sim_score / total_weight)
        
        # Normalize
        total = sum(suggested.values())
        if total > 0:
            suggested = {k: v / total for k, v in suggested.items()}
        
        return dict(suggested)


# =====================================================
# Legacy Functions (for backward compatibility)
# =====================================================

def get_domain_weights(domain: str) -> Dict[str, float]:
    """
    Legacy function for backward compatibility.
    """
    engine = get_engine()
    weights = engine._get_weights_for_domain(domain)
    if 'submetrics' in weights:
        del weights['submetrics']
    return weights


def apply_adaptive_weighting(
    structural_score: float,
    tabular_score: float,
    semantic_score: float,
    domain: str
) -> float:
    """
    Legacy function for backward compatibility.
    """
    engine = get_engine()
    return engine.compute_weighted_score(
        structural_score,
        tabular_score,
        semantic_score,
        domain,
        return_details=False
    )


# =====================================================
# Enhanced Weighting Functions
# =====================================================

def apply_adaptive_weighting_enhanced(
    structural_score: float,
    tabular_score: float,
    semantic_score: float,
    domain: str,
    domain_confidence: float = 1.0,
    component_scores: Optional[Dict[str, Dict[str, float]]] = None
) -> WeightedResult:
    """
    Enhanced adaptive weighting with full details.
    """
    engine = get_engine()
    return engine.compute_weighted_score(
        structural_score,
        tabular_score,
        semantic_score,
        domain,
        domain_confidence,
        component_scores,
        return_details=True
    )


def get_weights_for_domain_enhanced(
    domain: str,
    include_submetrics: bool = True
) -> Dict[str, Any]:
    """
    Get enhanced weights for a domain.
    """
    engine = get_engine()
    return engine._get_weights_for_domain(domain)


def analyze_domain_weights(domains: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Analyze weight distribution across domains.
    """
    engine = get_engine()
    return engine.analyze_weight_distribution(domains)


def suggest_weights_for_new_domain(
    similar_domains: List[str],
    similarity_scores: List[float]
) -> Dict[str, float]:
    """
    Suggest weights for a new domain.
    """
    engine = get_engine()
    return engine.suggest_weights_for_new_domain(similar_domains, similarity_scores)


# =====================================================
# Singleton instance
# =====================================================

_default_engine: Optional[AdaptiveWeightingEngine] = None


def get_engine(config: Optional[WeightConfig] = None) -> AdaptiveWeightingEngine:
    """Get or create default engine instance."""
    global _default_engine
    if _default_engine is None or config is not None:
        _default_engine = AdaptiveWeightingEngine(config)
    return _default_engine