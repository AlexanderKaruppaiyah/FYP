"""
Enhanced Layout Feature Computation

Responsible for:
- Computing comprehensive UX-related layout features
- Structural density and complexity metrics
- Interaction density and distribution
- Hierarchy and depth analysis
- Visual balance and symmetry
- Form complexity and accessibility
- Mobile-friendliness indicators
"""

from typing import List, Dict, Any, Optional, Tuple
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import numpy as np
from statistics import mean, median, stdev
import math

from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Data Classes
# =====================================================

@dataclass
class LayoutFeatures:
    """Comprehensive layout features."""
    
    # Basic counts
    total_nodes: int
    total_elements: int
    total_text_nodes: int
    
    # Element type counts
    buttons: int
    links: int
    images: int
    forms: int
    inputs: int
    selects: int
    textareas: int
    headings: Dict[str, int]
    lists: int  # ul, ol
    list_items: int
    tables: int
    media: int  # video, audio
    
    # Text metrics
    total_text_length: int
    avg_text_length: float
    median_text_length: float
    text_length_std: float
    text_density: float  # text per element
    text_variety: float  # coefficient of variation
    
    # Depth metrics
    max_depth: int
    min_depth: int
    avg_depth: float
    median_depth: float
    depth_std: float
    depth_distribution: Dict[int, int]
    
    # Interaction metrics
    interactive_elements: int
    interaction_density: float  # per node
    interaction_ratio: float  # interactive vs total
    interactive_by_type: Dict[str, int]
    
    # Visual density
    visual_density: float
    element_density: float  # per depth level
    clustering_coefficient: float  # how clustered elements are
    
    # Form metrics
    form_elements: int
    form_complexity: float  # inputs per form
    has_search: bool
    has_login_form: bool
    
    # Navigation metrics
    nav_elements: int
    nav_depth: float  # average depth of nav items
    has_breadcrumbs: bool
    
    # Balance metrics
    left_right_balance: float  # distribution between left/right
    top_bottom_balance: float  # distribution between top/bottom
    symmetry_score: float  # overall symmetry
    
    # Accessibility metrics
    aria_elements: int
    alt_text_missing: int
    label_missing: int
    
    # Mobile friendliness
    touch_target_size_adequate: float  # proportion of adequate touch targets
    viewport_configured: bool
    font_size_adequate: float  # proportion of adequate font sizes
    
    # Complexity metrics
    complexity_score: float  # overall layout complexity
    entropy: float  # information entropy of tag distribution
    
    # Raw feature vector (for ML)
    feature_vector: List[float] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary, excluding feature_vector."""
        return {
            k: v for k, v in self.__dict__.items()
            if k != 'feature_vector' and not isinstance(v, dict)
        }
    
    def get_feature_vector(self) -> List[float]:
        """Get normalized feature vector for ML models."""
        return self.feature_vector


@dataclass
class FeatureConfig:
    """Configuration for feature computation."""
    
    # Touch target minimum size (in pixels)
    MIN_TOUCH_TARGET_SIZE: int = 44
    
    # Minimum font size for readability
    MIN_FONT_SIZE: int = 12
    
    # Depth levels considered "deep"
    DEEP_DEPTH_THRESHOLD: int = 10
    
    # Interactive element types
    INTERACTIVE_TAGS = {
        'button', 'a', 'input', 'select', 'textarea',
        'details', 'summary', 'menu', 'menuitem'
    }
    
    # Form element types
    FORM_TAGS = {'input', 'select', 'textarea', 'button'}
    
    # Navigation indicators
    NAV_INDICATORS = {'nav', 'menu', 'breadcrumb', 'pagination'}
    
    # Whether to compute advanced statistics
    COMPUTE_ADVANCED: bool = True


# =====================================================
# Enhanced Layout Feature Computer
# =====================================================

class LayoutFeatureComputer:
    """Main class for computing comprehensive layout features."""
    
    def __init__(self, config: FeatureConfig = None):
        self.logger = get_logger(__name__)
        self.config = config or FeatureConfig()
    
    def compute(
        self,
        nodes: List[Dict[str, Any]],
        viewport_size: Optional[Tuple[int, int]] = None
    ) -> LayoutFeatures:
        """
        Compute comprehensive layout features from DOM nodes.
        
        Args:
            nodes: Filtered visible DOM nodes
            viewport_size: Optional (width, height) of viewport
            
        Returns:
            LayoutFeatures object with all computed features
        """
        
        with PerformanceLogger(self.logger, "layout_features"):
            
            if not nodes:
                return self._get_empty_features()
            
            # Basic counts
            tag_counts = self._count_tags(nodes)
            
            # Element type counts
            buttons = tag_counts.get('button', 0)
            links = tag_counts.get('a', 0)
            images = tag_counts.get('img', 0)
            forms = tag_counts.get('form', 0)
            inputs = tag_counts.get('input', 0)
            selects = tag_counts.get('select', 0)
            textareas = tag_counts.get('textarea', 0)
            
            # Heading counts
            headings = {}
            for i in range(1, 7):
                h_tag = f'h{i}'
                headings[h_tag] = tag_counts.get(h_tag, 0)
            
            # List counts
            lists = tag_counts.get('ul', 0) + tag_counts.get('ol', 0)
            list_items = tag_counts.get('li', 0)
            
            # Table counts
            tables = tag_counts.get('table', 0)
            
            # Media counts
            media = tag_counts.get('video', 0) + tag_counts.get('audio', 0)
            
            # Text metrics
            text_metrics = self._compute_text_metrics(nodes)
            
            # Depth metrics
            depth_metrics = self._compute_depth_metrics(nodes)
            
            # Interaction metrics
            interaction_metrics = self._compute_interaction_metrics(nodes, tag_counts)
            
            # Visual density
            visual_density = len(nodes) / (depth_metrics['max_depth'] + 1)
            element_density = len(nodes) / len(set(n.get('depth', 0) for n in nodes))
            
            # Form metrics
            form_metrics = self._compute_form_metrics(nodes, tag_counts)
            
            # Navigation metrics
            nav_metrics = self._compute_navigation_metrics(nodes)
            
            # Balance metrics
            balance_metrics = self._compute_balance_metrics(nodes, viewport_size)
            
            # Accessibility metrics
            accessibility_metrics = self._compute_accessibility_metrics(nodes)
            
            # Mobile friendliness
            mobile_metrics = self._compute_mobile_metrics(nodes, viewport_size)
            
            # Complexity metrics
            complexity_metrics = self._compute_complexity_metrics(nodes, tag_counts)
            
            # Build features object
            features = LayoutFeatures(
                # Basic counts
                total_nodes=len(nodes),
                total_elements=sum(1 for n in nodes if n.get('tag') != '#text'),
                total_text_nodes=sum(1 for n in nodes if n.get('tag') == '#text'),
                
                # Element type counts
                buttons=buttons,
                links=links,
                images=images,
                forms=forms,
                inputs=inputs,
                selects=selects,
                textareas=textareas,
                headings=headings,
                lists=lists,
                list_items=list_items,
                tables=tables,
                media=media,
                
                # Text metrics
                total_text_length=text_metrics['total'],
                avg_text_length=text_metrics['avg'],
                median_text_length=text_metrics['median'],
                text_length_std=text_metrics['std'],
                text_density=text_metrics['density'],
                text_variety=text_metrics['variety'],
                
                # Depth metrics
                max_depth=depth_metrics['max'],
                min_depth=depth_metrics['min'],
                avg_depth=depth_metrics['avg'],
                median_depth=depth_metrics['median'],
                depth_std=depth_metrics['std'],
                depth_distribution=depth_metrics['distribution'],
                
                # Interaction metrics
                interactive_elements=interaction_metrics['total'],
                interaction_density=interaction_metrics['density'],
                interaction_ratio=interaction_metrics['ratio'],
                interactive_by_type=interaction_metrics['by_type'],
                
                # Visual density
                visual_density=visual_density,
                element_density=element_density,
                clustering_coefficient=self._compute_clustering_coefficient(nodes),
                
                # Form metrics
                form_elements=form_metrics['total'],
                form_complexity=form_metrics['complexity'],
                has_search=form_metrics['has_search'],
                has_login_form=form_metrics['has_login'],
                
                # Navigation metrics
                nav_elements=nav_metrics['total'],
                nav_depth=nav_metrics['avg_depth'],
                has_breadcrumbs=nav_metrics['has_breadcrumbs'],
                
                # Balance metrics
                left_right_balance=balance_metrics['left_right'],
                top_bottom_balance=balance_metrics['top_bottom'],
                symmetry_score=balance_metrics['symmetry'],
                
                # Accessibility metrics
                aria_elements=accessibility_metrics['aria'],
                alt_text_missing=accessibility_metrics['alt_missing'],
                label_missing=accessibility_metrics['label_missing'],
                
                # Mobile friendliness
                touch_target_size_adequate=mobile_metrics['touch_targets'],
                viewport_configured=mobile_metrics['viewport'],
                font_size_adequate=mobile_metrics['font_sizes'],
                
                # Complexity metrics
                complexity_score=complexity_metrics['score'],
                entropy=complexity_metrics['entropy']
            )
            
            # Generate feature vector
            features.feature_vector = self._generate_feature_vector(features)
            
            self.logger.info(
                f"Layout features computed: {len(features.feature_vector)} features, "
                f"complexity: {features.complexity_score:.2f}"
            )
            
            return features
    
    def _count_tags(self, nodes: List[Dict[str, Any]]) -> Dict[str, int]:
        """Count occurrences of each tag."""
        return Counter(node.get('tag', 'unknown') for node in nodes)
    
    def _compute_text_metrics(self, nodes: List[Dict[str, Any]]) -> Dict[str, float]:
        """Compute text-related metrics."""
        
        text_lengths = [
            len(node.get('text', ''))
            for node in nodes
            if node.get('text')
        ]
        
        if not text_lengths:
            return {
                'total': 0,
                'avg': 0,
                'median': 0,
                'std': 0,
                'density': 0,
                'variety': 0
            }
        
        total = sum(text_lengths)
        avg = total / len(text_lengths)
        median_val = median(text_lengths)
        
        try:
            std_val = stdev(text_lengths) if len(text_lengths) > 1 else 0
        except:
            std_val = 0
        
        # Text density (text per node)
        density = total / len(nodes)
        
        # Text variety (coefficient of variation)
        variety = std_val / avg if avg > 0 else 0
        
        return {
            'total': total,
            'avg': avg,
            'median': median_val,
            'std': std_val,
            'density': density,
            'variety': variety
        }
    
    def _compute_depth_metrics(self, nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute depth-related metrics."""
        
        depths = [node.get('depth', 0) for node in nodes]
        
        if not depths:
            return {
                'max': 0,
                'min': 0,
                'avg': 0,
                'median': 0,
                'std': 0,
                'distribution': {}
            }
        
        max_depth = max(depths)
        min_depth = min(depths)
        avg_depth = mean(depths)
        median_depth = median(depths)
        
        try:
            std_depth = stdev(depths) if len(depths) > 1 else 0
        except:
            std_depth = 0
        
        # Depth distribution
        distribution = Counter(depths)
        
        return {
            'max': max_depth,
            'min': min_depth,
            'avg': avg_depth,
            'median': median_depth,
            'std': std_depth,
            'distribution': dict(distribution)
        }
    
    def _compute_interaction_metrics(
        self,
        nodes: List[Dict[str, Any]],
        tag_counts: Dict[str, int]
    ) -> Dict[str, Any]:
        """Compute interaction-related metrics."""
        
        interactive_by_type = {}
        
        for tag in self.config.INTERACTIVE_TAGS:
            if tag in tag_counts:
                interactive_by_type[tag] = tag_counts[tag]
        
        total_interactive = sum(interactive_by_type.values())
        
        return {
            'total': total_interactive,
            'density': total_interactive / len(nodes) if nodes else 0,
            'ratio': total_interactive / len(nodes) if nodes else 0,
            'by_type': interactive_by_type
        }
    
    def _compute_form_metrics(
        self,
        nodes: List[Dict[str, Any]],
        tag_counts: Dict[str, int]
    ) -> Dict[str, Any]:
        """Compute form-related metrics."""
        
        form_elements = sum(
            tag_counts.get(tag, 0)
            for tag in self.config.FORM_TAGS
        )
        
        num_forms = tag_counts.get('form', 0)
        form_complexity = form_elements / num_forms if num_forms > 0 else 0
        
        # Detect search forms
        has_search = False
        has_login = False
        
        for node in nodes:
            if node.get('tag') == 'input':
                input_type = node.get('attributes', {}).get('type', '')
                if input_type == 'search':
                    has_search = True
                elif input_type == 'password':
                    has_login = True
        
        return {
            'total': form_elements,
            'complexity': form_complexity,
            'has_search': has_search,
            'has_login': has_login
        }
    
    def _compute_navigation_metrics(self, nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute navigation-related metrics."""
        
        nav_elements = 0
        nav_depths = []
        has_breadcrumbs = False
        
        for node in nodes:
            tag = node.get('tag', '')
            role = node.get('attributes', {}).get('role', '')
            class_name = str(node.get('attributes', {}).get('class', ''))
            
            # Check if this is a navigation element
            is_nav = (
                tag == 'nav' or
                role == 'navigation' or
                'breadcrumb' in class_name.lower() or
                'pagination' in class_name.lower()
            )
            
            if is_nav:
                nav_elements += 1
                nav_depths.append(node.get('depth', 0))
                
                if 'breadcrumb' in class_name.lower():
                    has_breadcrumbs = True
        
        return {
            'total': nav_elements,
            'avg_depth': mean(nav_depths) if nav_depths else 0,
            'has_breadcrumbs': has_breadcrumbs
        }
    
    def _compute_balance_metrics(
        self,
        nodes: List[Dict[str, Any]],
        viewport_size: Optional[Tuple[int, int]]
    ) -> Dict[str, float]:
        """
        Compute visual balance metrics.
        
        This is a simplified version - full implementation would need
        actual position data from layout engine.
        """
        
        # Simplified balance metrics based on node indices and depth
        # In production, you'd use actual coordinates from rendering
        
        if not nodes:
            return {'left_right': 0.5, 'top_bottom': 0.5, 'symmetry': 0.5}
        
        # Use node index as proxy for horizontal position
        indices = list(range(len(nodes)))
        mid = len(nodes) // 2
        
        left_count = sum(1 for i in indices if i < mid)
        right_count = len(nodes) - left_count
        
        left_right_balance = min(left_count, right_count) / max(left_count, right_count) if left_count and right_count else 0.5
        
        # Use depth as proxy for vertical position
        depths = [n.get('depth', 0) for n in nodes]
        mid_depth = (max(depths) + min(depths)) / 2 if depths else 0
        
        top_count = sum(1 for d in depths if d < mid_depth)
        bottom_count = len(depths) - top_count
        
        top_bottom_balance = min(top_count, bottom_count) / max(top_count, bottom_count) if top_count and bottom_count else 0.5
        
        # Symmetry score (average of both balances)
        symmetry = (left_right_balance + top_bottom_balance) / 2
        
        return {
            'left_right': left_right_balance,
            'top_bottom': top_bottom_balance,
            'symmetry': symmetry
        }
    
    def _compute_accessibility_metrics(self, nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute accessibility-related metrics."""
        
        aria_elements = 0
        alt_missing = 0
        label_missing = 0
        
        for node in nodes:
            attributes = node.get('attributes', {})
            tag = node.get('tag', '')
            
            # Count ARIA attributes
            for attr in attributes:
                if attr.startswith('aria-'):
                    aria_elements += 1
                    break
            
            # Check images for alt text
            if tag == 'img' and not attributes.get('alt'):
                alt_missing += 1
            
            # Check form inputs for labels
            if tag == 'input' and not attributes.get('aria-label') and not attributes.get('aria-labelledby'):
                # Also check for associated label
                has_label = False
                # This would need more sophisticated checking
                label_missing += 1
        
        return {
            'aria': aria_elements,
            'alt_missing': alt_missing,
            'label_missing': label_missing
        }
    
    def _compute_mobile_metrics(
        self,
        nodes: List[Dict[str, Any]],
        viewport_size: Optional[Tuple[int, int]]
    ) -> Dict[str, Any]:
        """Compute mobile-friendliness metrics."""
        
        # This is a simplified version - would need actual computed styles
        touch_targets_adequate = 0
        font_sizes_adequate = 0
        total_interactive = 0
        viewport_configured = False
        
        for node in nodes:
            attributes = node.get('attributes', {})
            tag = node.get('tag', '')
            
            # Check viewport meta tag
            if tag == 'meta' and attributes.get('name') == 'viewport':
                viewport_configured = True
            
            # Check interactive elements for size (simplified)
            if tag in self.config.INTERACTIVE_TAGS:
                total_interactive += 1
                # Would need actual dimensions
                touch_targets_adequate += 1  # Simplified
            
            # Check font sizes (simplified)
            # Would need computed style
            font_sizes_adequate += 1  # Simplified
        
        return {
            'touch_targets': touch_targets_adequate / total_interactive if total_interactive else 1.0,
            'viewport': viewport_configured,
            'font_sizes': font_sizes_adequate / len(nodes) if nodes else 1.0
        }
    
    def _compute_clustering_coefficient(self, nodes: List[Dict[str, Any]]) -> float:
        """
        Compute how clustered elements are.
        
        Simplified version - uses depth distribution as proxy.
        """
        if not nodes:
            return 0
        
        depths = [n.get('depth', 0) for n in nodes]
        depth_counts = Counter(depths)
        
        # Calculate how concentrated elements are at certain depths
        max_count = max(depth_counts.values())
        concentration = max_count / len(nodes)
        
        return concentration
    
    def _compute_complexity_metrics(
        self,
        nodes: List[Dict[str, Any]],
        tag_counts: Dict[str, int]
    ) -> Dict[str, float]:
        """Compute overall complexity metrics."""
        
        if not nodes:
            return {'score': 0, 'entropy': 0}
        
        # 1. Structural complexity (based on depth)
        depths = [n.get('depth', 0) for n in nodes]
        depth_variance = np.var(depths) if len(depths) > 1 else 0
        depth_complexity = min(1.0, depth_variance / 100)  # Normalize
        
        # 2. Diversity complexity (based on tag variety)
        tag_probs = [count / len(nodes) for count in tag_counts.values()]
        entropy = -sum(p * math.log(p) for p in tag_probs if p > 0) / math.log(len(tag_counts)) if tag_counts else 0
        
        # 3. Interaction complexity
        interactive_count = sum(
            tag_counts.get(tag, 0)
            for tag in self.config.INTERACTIVE_TAGS
        )
        interaction_complexity = interactive_count / len(nodes) if nodes else 0
        
        # 4. Form complexity
        form_count = sum(
            tag_counts.get(tag, 0)
            for tag in self.config.FORM_TAGS
        )
        form_complexity = form_count / len(nodes) if nodes else 0
        
        # Overall complexity score (weighted average)
        complexity = (
            depth_complexity * 0.3 +
            entropy * 0.3 +
            interaction_complexity * 0.2 +
            form_complexity * 0.2
        )
        
        return {
            'score': complexity,
            'entropy': entropy
        }
    
    def _generate_feature_vector(self, features: LayoutFeatures) -> List[float]:
        """Generate normalized feature vector for ML models."""
        
        vector = []
        
        # Add basic counts (normalized)
        vector.append(min(1.0, features.total_nodes / 1000))
        vector.append(min(1.0, features.total_elements / 500))
        
        # Add element type ratios
        vector.append(features.buttons / max(1, features.total_elements))
        vector.append(features.links / max(1, features.total_elements))
        vector.append(features.images / max(1, features.total_elements))
        vector.append(features.inputs / max(1, features.total_elements))
        
        # Add heading distribution
        total_headings = sum(features.headings.values())
        for i in range(1, 7):
            vector.append(features.headings.get(f'h{i}', 0) / max(1, total_headings))
        
        # Add text metrics
        vector.append(min(1.0, features.avg_text_length / 200))
        vector.append(min(1.0, features.text_density / 50))
        vector.append(features.text_variety)
        
        # Add depth metrics
        vector.append(min(1.0, features.max_depth / 20))
        vector.append(features.avg_depth / 10)
        vector.append(min(1.0, features.depth_std / 5))
        
        # Add interaction metrics
        vector.append(features.interaction_density)
        vector.append(features.interaction_ratio)
        
        # Add visual density
        vector.append(min(1.0, features.visual_density / 100))
        vector.append(min(1.0, features.element_density / 50))
        vector.append(features.clustering_coefficient)
        
        # Add form metrics
        vector.append(min(1.0, features.form_complexity / 10))
        vector.append(1.0 if features.has_search else 0.0)
        vector.append(1.0 if features.has_login_form else 0.0)
        
        # Add navigation metrics
        vector.append(min(1.0, features.nav_elements / 20))
        vector.append(features.nav_depth / 10)
        vector.append(1.0 if features.has_breadcrumbs else 0.0)
        
        # Add balance metrics
        vector.append(features.left_right_balance)
        vector.append(features.top_bottom_balance)
        vector.append(features.symmetry_score)
        
        # Add accessibility metrics
        vector.append(min(1.0, features.aria_elements / 50))
        vector.append(1.0 - min(1.0, features.alt_text_missing / max(1, features.images)))
        vector.append(1.0 - min(1.0, features.label_missing / max(1, features.inputs)))
        
        # Add mobile metrics
        vector.append(features.touch_target_size_adequate)
        vector.append(1.0 if features.viewport_configured else 0.0)
        vector.append(features.font_size_adequate)
        
        # Add complexity metrics
        vector.append(features.complexity_score)
        vector.append(features.entropy)
        
        return vector
    
    def _get_empty_features(self) -> LayoutFeatures:
        """Return empty features object for empty input."""
        return LayoutFeatures(
            total_nodes=0,
            total_elements=0,
            total_text_nodes=0,
            buttons=0,
            links=0,
            images=0,
            forms=0,
            inputs=0,
            selects=0,
            textareas=0,
            headings={},
            lists=0,
            list_items=0,
            tables=0,
            media=0,
            total_text_length=0,
            avg_text_length=0,
            median_text_length=0,
            text_length_std=0,
            text_density=0,
            text_variety=0,
            max_depth=0,
            min_depth=0,
            avg_depth=0,
            median_depth=0,
            depth_std=0,
            depth_distribution={},
            interactive_elements=0,
            interaction_density=0,
            interaction_ratio=0,
            interactive_by_type={},
            visual_density=0,
            element_density=0,
            clustering_coefficient=0,
            form_elements=0,
            form_complexity=0,
            has_search=False,
            has_login_form=False,
            nav_elements=0,
            nav_depth=0,
            has_breadcrumbs=False,
            left_right_balance=0.5,
            top_bottom_balance=0.5,
            symmetry_score=0.5,
            aria_elements=0,
            alt_text_missing=0,
            label_missing=0,
            touch_target_size_adequate=1.0,
            viewport_configured=False,
            font_size_adequate=1.0,
            complexity_score=0,
            entropy=0
        )


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def compute_layout_features(nodes: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Legacy function for backward compatibility.
    
    Returns simplified feature dictionary.
    """
    computer = LayoutFeatureComputer()
    features = computer.compute(nodes)
    return features.to_dict()


# =====================================================
# Enhanced Feature Functions
# =====================================================

def compute_layout_features_enhanced(
    nodes: List[Dict[str, Any]],
    viewport_size: Optional[Tuple[int, int]] = None
) -> LayoutFeatures:
    """
    Enhanced layout feature computation with full result object.
    """
    computer = LayoutFeatureComputer()
    return computer.compute(nodes, viewport_size)


def get_feature_vector(
    nodes: List[Dict[str, Any]],
    normalized: bool = True
) -> List[float]:
    """
    Get feature vector for ML models.
    """
    computer = LayoutFeatureComputer()
    features = computer.compute(nodes)
    return features.get_feature_vector()


def compare_layouts(
    nodes1: List[Dict[str, Any]],
    nodes2: List[Dict[str, Any]]
) -> Dict[str, float]:
    """
    Compare two layouts and return similarity metrics.
    """
    computer = LayoutFeatureComputer()
    
    features1 = computer.compute(nodes1)
    features2 = computer.compute(nodes2)
    
    vec1 = features1.get_feature_vector()
    vec2 = features2.get_feature_vector()
    
    # Ensure same length
    min_len = min(len(vec1), len(vec2))
    vec1 = vec1[:min_len]
    vec2 = vec2[:min_len]
    
    # Compute cosine similarity
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    
    cosine_sim = dot_product / (norm1 * norm2) if norm1 * norm2 > 0 else 0
    
    # Compute Euclidean distance
    euclidean = math.sqrt(sum((a - b) ** 2 for a, b in zip(vec1, vec2)))
    euclidean_norm = euclidean / math.sqrt(min_len)  # Normalize
    
    return {
        'cosine_similarity': cosine_sim,
        'euclidean_distance': euclidean,
        'normalized_distance': euclidean_norm,
        'feature_count': min_len
    }


# =====================================================
# Singleton instance
# =====================================================

_default_computer: Optional[LayoutFeatureComputer] = None


def get_computer() -> LayoutFeatureComputer:
    """Get or create default computer instance."""
    global _default_computer
    if _default_computer is None:
        _default_computer = LayoutFeatureComputer()
    return _default_computer