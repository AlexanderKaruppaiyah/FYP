"""
Enhanced Tabular Feature Builder

Responsible for:
- Converting layout features dict into ordered feature vector
- Advanced feature engineering and transformations
- Multiple normalization strategies
- Feature importance tracking
- Feature statistics and validation
- Support for feature groups and metadata
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
from dataclasses import dataclass, field
from collections import OrderedDict
import hashlib
import json

from app.core.logger import get_logger, PerformanceLogger
from app.core.config import settings


# =====================================================
# Data Classes
# =====================================================

@dataclass
class FeatureMetadata:
    """Metadata for a feature."""
    
    name: str
    group: str  # e.g., 'count', 'density', 'complexity'
    normalization: str  # 'none', 'log', 'standard', 'minmax'
    min_value: float = 0.0
    max_value: float = 1.0
    mean: float = 0.0
    std: float = 1.0
    importance: float = 1.0  # Feature importance weight


@dataclass
class FeatureConfig:
    """Configuration for feature building."""
    
    # Feature groups to include
    include_counts: bool = True
    include_densities: bool = True
    include_complexity: bool = True
    include_ratios: bool = True
    include_interactions: bool = False  # Feature interactions
    
    # Normalization strategy
    normalization: str = "standard"  # 'none', 'minmax', 'standard', 'robust', 'log'
    
    # Feature clipping
    clip_outliers: bool = True
    outlier_threshold: float = 3.0  # Standard deviations
    
    # Feature selection
    top_k_features: Optional[int] = None  # Select top k features by importance
    
    # Add derived features
    add_derived_features: bool = True


# =====================================================
# Feature Definitions
# =====================================================

# Base features (original)
BASE_FEATURES = OrderedDict([
    ("total_nodes", {"group": "count", "normalization": "log"}),
    ("num_buttons", {"group": "count", "normalization": "log"}),
    ("num_links", {"group": "count", "normalization": "log"}),
    ("num_images", {"group": "count", "normalization": "log"}),
    ("num_forms", {"group": "count", "normalization": "log"}),
    ("num_inputs", {"group": "count", "normalization": "log"}),
    ("num_headings", {"group": "count", "normalization": "log"}),
    ("total_text_length", {"group": "text", "normalization": "log"}),
    ("avg_text_length", {"group": "text", "normalization": "standard"}),
    ("max_depth", {"group": "structure", "normalization": "standard"}),
    ("avg_depth", {"group": "structure", "normalization": "standard"}),
    ("interaction_density", {"group": "density", "normalization": "minmax"}),
    ("visual_density", {"group": "density", "normalization": "minmax"}),
])

# Derived features (computed from base)
DERIVED_FEATURES = OrderedDict([
    # Ratios
    ("button_to_link_ratio", {"group": "ratio", "formula": "num_buttons / (num_links + 1)"}),
    ("form_complexity", {"group": "complexity", "formula": "(num_inputs + num_buttons) / (num_forms + 1)"}),
    ("text_density", {"group": "density", "formula": "total_text_length / (total_nodes + 1)"}),
    ("interactive_ratio", {"group": "ratio", "formula": "(num_buttons + num_links + num_inputs) / total_nodes"}),
    
    # Complexity metrics
    ("structural_complexity", {"group": "complexity", "formula": "max_depth * avg_depth / 100"}),
    ("content_density", {"group": "density", "formula": "(num_images + num_headings) / total_nodes"}),
    
    # Balance metrics
    ("heading_balance", {"group": "balance", "formula": "num_headings / (max_depth + 1)"}),
    ("form_density", {"group": "density", "formula": "(num_forms + num_inputs) / total_nodes"}),
    
    # Interaction metrics
    ("interaction_potential", {"group": "interaction", "formula": "interaction_density * visual_density"}),
    
    # Text metrics
    ("text_richness", {"group": "text", "formula": "avg_text_length * num_headings / 100"}),
])

# Feature groups for analysis
FEATURE_GROUPS = {
    "count": ["total_nodes", "num_buttons", "num_links", "num_images", "num_forms", "num_inputs", "num_headings"],
    "text": ["total_text_length", "avg_text_length", "text_density", "text_richness"],
    "structure": ["max_depth", "avg_depth", "structural_complexity"],
    "density": ["interaction_density", "visual_density", "content_density", "form_density"],
    "ratio": ["button_to_link_ratio", "interactive_ratio", "heading_balance"],
    "complexity": ["form_complexity", "structural_complexity"],
    "interaction": ["interaction_potential"],
    "balance": ["heading_balance"],
}


# =====================================================
# Enhanced Feature Builder
# =====================================================

class TabularFeatureBuilder:
    """Main class for building tabular features."""
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        self.logger = get_logger(__name__)
        self.config = config or FeatureConfig()
        
        # Build feature list based on config
        self.feature_defs = self._build_feature_definitions()
        self.feature_names = list(self.feature_defs.keys())
        
        # Normalization parameters (will be set during fit)
        self.norm_params = {}
        
        self.logger.info(f"TabularFeatureBuilder initialized with {len(self.feature_names)} features")
    
    def _build_feature_definitions(self) -> OrderedDict:
        """Build feature definitions based on configuration."""
        
        definitions = OrderedDict()
        
        # Add base features
        if self.config.include_counts or self.config.include_densities or self.config.include_complexity:
            for name, metadata in BASE_FEATURES.items():
                if self.config.include_counts and metadata["group"] == "count":
                    definitions[name] = metadata
                elif self.config.include_densities and metadata["group"] == "density":
                    definitions[name] = metadata
                elif self.config.include_complexity and metadata["group"] == "complexity":
                    definitions[name] = metadata
                elif metadata["group"] not in ["count", "density", "complexity"]:
                    definitions[name] = metadata
        
        # Add derived features
        if self.config.add_derived_features:
            for name, metadata in DERIVED_FEATURES.items():
                if self.config.include_ratios and metadata["group"] == "ratio":
                    definitions[name] = metadata
                elif metadata["group"] in ["complexity", "density", "balance", "interaction", "text"]:
                    definitions[name] = metadata
        
        return definitions
    
    def build(
        self,
        layout_features: Dict[str, float],
        return_dict: bool = False,
        validate: bool = True
    ) -> Union[np.ndarray, Dict[str, float]]:
        """
        Build feature vector from layout features.
        
        Args:
            layout_features: Dictionary of layout features
            return_dict: If True, return dictionary instead of array
            validate: Whether to validate feature values
            
        Returns:
            Feature vector as numpy array or dictionary
        """
        
        with PerformanceLogger(self.logger, "build_tabular_features"):
            
            # Compute base features
            feature_dict = self._compute_features(layout_features)
            
            # Validate if requested
            if validate:
                self._validate_features(feature_dict)
            
            # Convert to ordered array
            feature_array = np.array([feature_dict[name] for name in self.feature_names], dtype=np.float32)
            
            # Apply normalization
            feature_array = self._normalize(feature_array)
            
            # Clip outliers if configured
            if self.config.clip_outliers:
                feature_array = self._clip_outliers(feature_array)
            
            # Select top k features if configured
            if self.config.top_k_features and self.config.top_k_features < len(self.feature_names):
                # This would require feature importance scores
                pass
            
            if return_dict:
                return {name: float(feature_array[i]) for i, name in enumerate(self.feature_names)}
            
            return feature_array
    
    def _compute_features(self, layout_features: Dict[str, float]) -> Dict[str, float]:
        """Compute all features including derived ones."""
        
        features = {}
        
        # Copy base features
        for name in self.feature_defs:
            if name in layout_features:
                features[name] = float(layout_features[name])
            elif name in DERIVED_FEATURES:
                # Compute derived feature
                features[name] = self._compute_derived_feature(name, layout_features)
            else:
                features[name] = 0.0
        
        return features
    
    def _compute_derived_feature(self, name: str, layout_features: Dict[str, float]) -> float:
        """Compute a derived feature using its formula."""
        
        formula = DERIVED_FEATURES[name]["formula"]
        
        # Create local namespace with feature values
        namespace = layout_features.copy()
        namespace.update({
            'max': max,
            'min': min,
            'sum': sum,
            'len': len,
        })
        
        try:
            # Evaluate formula safely
            result = eval(formula, {"__builtins__": {}}, namespace)
            return float(result)
        except Exception as e:
            self.logger.warning(f"Failed to compute derived feature {name}: {e}")
            return 0.0
    
    def _normalize(self, feature_array: np.ndarray) -> np.ndarray:
        """Apply normalization to feature array."""
        
        if self.config.normalization == "none":
            return feature_array
        
        elif self.config.normalization == "log":
            return np.log1p(np.maximum(0, feature_array))
        
        elif self.config.normalization == "minmax":
            if self.norm_params.get('min') is not None and self.norm_params.get('max') is not None:
                # Use pre-computed params
                min_vals = self.norm_params['min']
                max_vals = self.norm_params['max']
                range_vals = max_vals - min_vals
                range_vals[range_vals == 0] = 1
                return (feature_array - min_vals) / range_vals
            else:
                # Online normalization
                min_val = np.min(feature_array)
                max_val = np.max(feature_array)
                if max_val > min_val:
                    return (feature_array - min_val) / (max_val - min_val)
                return feature_array
        
        elif self.config.normalization == "standard":
            if self.norm_params.get('mean') is not None and self.norm_params.get('std') is not None:
                # Use pre-computed params
                return (feature_array - self.norm_params['mean']) / (self.norm_params['std'] + 1e-8)
            else:
                # Online normalization
                mean = np.mean(feature_array)
                std = np.std(feature_array)
                if std > 0:
                    return (feature_array - mean) / std
                return feature_array
        
        elif self.config.normalization == "robust":
            if self.norm_params.get('median') is not None and self.norm_params.get('iqr') is not None:
                # Use pre-computed params
                return (feature_array - self.norm_params['median']) / (self.norm_params['iqr'] + 1e-8)
            else:
                # Online robust normalization
                median = np.median(feature_array)
                q75, q25 = np.percentile(feature_array, [75, 25])
                iqr = q75 - q25
                if iqr > 0:
                    return (feature_array - median) / iqr
                return feature_array
        
        return feature_array
    
    def _clip_outliers(self, feature_array: np.ndarray) -> np.ndarray:
        """Clip outlier values."""
        
        if self.norm_params.get('mean') is not None and self.norm_params.get('std') is not None:
            # Use pre-computed params
            mean = self.norm_params['mean']
            std = self.norm_params['std']
            lower_bound = mean - self.config.outlier_threshold * std
            upper_bound = mean + self.config.outlier_threshold * std
            return np.clip(feature_array, lower_bound, upper_bound)
        
        # Online clipping
        mean = np.mean(feature_array)
        std = np.std(feature_array)
        if std > 0:
            lower_bound = mean - self.config.outlier_threshold * std
            upper_bound = mean + self.config.outlier_threshold * std
            return np.clip(feature_array, lower_bound, upper_bound)
        
        return feature_array
    
    def _validate_features(self, feature_dict: Dict[str, float]):
        """Validate feature values."""
        
        for name, value in feature_dict.items():
            if np.isnan(value) or np.isinf(value):
                self.logger.warning(f"Invalid value for feature {name}: {value}")
                feature_dict[name] = 0.0
    
    def fit(self, feature_vectors: List[Dict[str, float]]):
        """
        Fit normalization parameters from a list of feature vectors.
        
        Args:
            feature_vectors: List of feature dictionaries
        """
        
        # Convert to array
        arrays = []
        for fv in feature_vectors:
            arr = self.build(fv, return_dict=False, validate=True)
            arrays.append(arr)
        
        stacked = np.stack(arrays)
        
        # Compute normalization parameters
        if self.config.normalization == "minmax":
            self.norm_params['min'] = np.min(stacked, axis=0)
            self.norm_params['max'] = np.max(stacked, axis=0)
        
        elif self.config.normalization == "standard":
            self.norm_params['mean'] = np.mean(stacked, axis=0)
            self.norm_params['std'] = np.std(stacked, axis=0)
        
        elif self.config.normalization == "robust":
            self.norm_params['median'] = np.median(stacked, axis=0)
            q75, q25 = np.percentile(stacked, [75, 25], axis=0)
            self.norm_params['iqr'] = q75 - q25
        
        self.logger.info(f"Fitted normalization parameters for {len(self.feature_names)} features")
    
    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names."""
        return self.feature_names
    
    def get_feature_groups(self) -> Dict[str, List[str]]:
        """Get features grouped by category."""
        return FEATURE_GROUPS
    
    def get_feature_stats(self, feature_vectors: List[np.ndarray]) -> Dict[str, Any]:
        """Compute statistics for a set of feature vectors."""
        
        if not feature_vectors:
            return {}
        
        stacked = np.stack(feature_vectors)
        
        stats = {
            'mean': np.mean(stacked, axis=0).tolist(),
            'std': np.std(stacked, axis=0).tolist(),
            'min': np.min(stacked, axis=0).tolist(),
            'max': np.max(stacked, axis=0).tolist(),
            'q25': np.percentile(stacked, 25, axis=0).tolist(),
            'q50': np.percentile(stacked, 50, axis=0).tolist(),
            'q75': np.percentile(stacked, 75, axis=0).tolist(),
        }
        
        # Add per-feature stats
        per_feature = {}
        for i, name in enumerate(self.feature_names):
            per_feature[name] = {
                'mean': float(stats['mean'][i]),
                'std': float(stats['std'][i]),
                'min': float(stats['min'][i]),
                'max': float(stats['max'][i]),
            }
        
        stats['per_feature'] = per_feature
        
        return stats
    
    def save(self, path: str):
        """Save builder configuration."""
        config = {
            'config': self.config.__dict__,
            'feature_names': self.feature_names,
            'norm_params': self.norm_params,
        }
        
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved feature builder to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'TabularFeatureBuilder':
        """Load builder from configuration."""
        
        with open(path, 'r') as f:
            config_dict = json.load(f)
        
        config = FeatureConfig(**config_dict['config'])
        builder = cls(config)
        builder.feature_names = config_dict['feature_names']
        builder.norm_params = config_dict['norm_params']
        
        # Rebuild feature definitions
        builder.feature_defs = builder._build_feature_definitions()
        
        return builder


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def build_tabular_features(layout_features: Dict[str, float]) -> np.ndarray:
    """
    Legacy function for backward compatibility.
    
    Returns normalized feature array.
    """
    builder = TabularFeatureBuilder()
    return builder.build(layout_features, return_dict=False)


# =====================================================
# Enhanced Feature Functions
# =====================================================

def build_tabular_features_enhanced(
    layout_features: Dict[str, float],
    config: Optional[FeatureConfig] = None,
    return_dict: bool = False
) -> Union[np.ndarray, Dict[str, float]]:
    """
    Enhanced feature building with configuration.
    """
    builder = TabularFeatureBuilder(config)
    return builder.build(layout_features, return_dict=return_dict)


def get_feature_importance(
    feature_vectors: List[np.ndarray],
    target_scores: List[float]
) -> Dict[str, float]:
    """
    Compute feature importance using correlation with target.
    """
    from scipy.stats import pearsonr
    
    builder = TabularFeatureBuilder()
    stacked = np.stack(feature_vectors)
    
    importance = {}
    for i, name in enumerate(builder.get_feature_names()):
        corr, p_value = pearsonr(stacked[:, i], target_scores)
        importance[name] = abs(corr) if not np.isnan(corr) else 0
    
    return importance


def select_top_features(
    feature_vectors: List[np.ndarray],
    target_scores: List[float],
    k: int = 10
) -> List[str]:
    """
    Select top k features by importance.
    """
    importance = get_feature_importance(feature_vectors, target_scores)
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    return [f[0] for f in sorted_features[:k]]


def feature_engineering_pipeline(
    layout_features_list: List[Dict[str, float]],
    fit: bool = True,
    config: Optional[FeatureConfig] = None
) -> Tuple[np.ndarray, TabularFeatureBuilder]:
    """
    Complete feature engineering pipeline.
    
    Args:
        layout_features_list: List of layout feature dictionaries
        fit: Whether to fit normalization parameters
        config: Feature configuration
        
    Returns:
        Tuple of (feature_matrix, builder)
    """
    
    builder = TabularFeatureBuilder(config)
    
    # Fit if requested
    if fit:
        builder.fit(layout_features_list)
    
    # Transform all samples
    feature_matrix = np.stack([
        builder.build(f, return_dict=False)
        for f in layout_features_list
    ])
    
    return feature_matrix, builder


# =====================================================
# Singleton instance
# =====================================================

_default_builder: Optional[TabularFeatureBuilder] = None


def get_builder(config: Optional[FeatureConfig] = None) -> TabularFeatureBuilder:
    """Get or create default builder instance."""
    global _default_builder
    if _default_builder is None or config is not None:
        _default_builder = TabularFeatureBuilder(config)
    return _default_builder