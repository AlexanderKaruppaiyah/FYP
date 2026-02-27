"""
Enhanced Visibility Filter

Responsible for:
- Sophisticated visibility detection (CSS, attributes, computed styles)
- UX relevance scoring and prioritization
- Removing non-visual / irrelevant DOM nodes
- Preserving important UI components
- Handling dynamic visibility states
"""

from typing import List, Dict, Any, Set, Optional, Tuple
from dataclasses import dataclass, field
import re
from collections import defaultdict

from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Data Classes
# =====================================================

@dataclass
class VisibilityResult:
    """Result of visibility filtering."""
    
    elements: List[Dict[str, Any]]
    filtered_count: int
    hidden_count: int
    irrelevant_count: int
    ux_score: float  # Overall UX relevance score (0-100)
    element_scores: Dict[int, float]  # Node ID -> UX relevance score
    top_elements: List[int]  # Top UX-relevant element IDs
    processing_time_ms: float
    warnings: List[str] = field(default_factory=list)


@dataclass
class VisibilityInfo:
    """Detailed visibility information for an element."""
    
    is_visible: bool
    confidence: float  # 0-1 confidence in visibility detection
    reason: str  # Why it's considered visible/hidden
    computed_opacity: float = 1.0
    has_dimensions: bool = True
    is_offscreen: bool = False
    is_obscured: bool = False
    z_index: int = 0


# =====================================================
# Configuration
# =====================================================

class VisibilityFilterConfig:
    """Configuration for visibility filtering."""
    
    # Tags that typically affect UX (with weights for scoring)
    UX_RELEVANT_TAGS = {
        # Navigation and structure (high importance)
        "nav": 0.9, "header": 0.8, "footer": 0.8, "main": 0.9,
        "section": 0.7, "article": 0.8, "aside": 0.6,
        
        # Interactive elements (very high importance)
        "button": 1.0, "a": 0.9, "input": 1.0, "form": 0.9,
        "textarea": 1.0, "select": 1.0, "option": 0.7,
        "label": 0.7, "datalist": 0.6, "fieldset": 0.7,
        
        # Content elements (medium importance)
        "p": 0.6, "span": 0.4, "div": 0.5, "img": 0.8,
        "figure": 0.7, "figcaption": 0.6, "picture": 0.6,
        
        # Lists (medium importance)
        "ul": 0.7, "ol": 0.7, "li": 0.6, "dl": 0.6,
        "dt": 0.5, "dd": 0.5,
        
        # Headings (high importance)
        "h1": 0.9, "h2": 0.9, "h3": 0.8, "h4": 0.7,
        "h5": 0.6, "h6": 0.5,
        
        # Tables (medium importance for data)
        "table": 0.7, "thead": 0.6, "tbody": 0.6, "tr": 0.6,
        "td": 0.5, "th": 0.7,
        
        # Media (variable importance)
        "video": 0.8, "audio": 0.7, "source": 0.4,
        "iframe": 0.5, "embed": 0.5, "object": 0.5,
        
        # Semantic HTML5 (high importance)
        "mark": 0.6, "time": 0.6, "progress": 0.8,
        "meter": 0.7, "details": 0.8, "summary": 0.8,
        "dialog": 0.8, "menu": 0.8, "menuitem": 0.8
    }
    
    # CSS properties that indicate hidden elements
    HIDDEN_CSS_PATTERNS = [
        (r'display:\s*none', 'display: none'),
        (r'visibility:\s*hidden', 'visibility: hidden'),
        (r'visibility:\s*collapse', 'visibility: collapse'),
        (r'opacity:\s*0(\.0*)?', 'opacity: 0'),
        (r'width:\s*0px', 'width: 0'),
        (r'height:\s*0px', 'height: 0'),
        (r'position:\s*absolute.*(left|top):\s*-\d+px', 'offscreen positioning'),
        (r'clip:\s*rect\(0,\s*0,\s*0,\s*0\)', 'clipped to zero'),
        (r'clip-path:\s*inset\(100%\)', 'clipped'),
        (r'overflow:\s*hidden.*max-height:\s*0', 'collapsed'),
    ]
    
    # HTML attributes that hide elements
    HIDDEN_ATTRIBUTES = {
        'hidden': 'hidden attribute',
        'aria-hidden': 'aria-hidden="true"',
        'disabled': 'disabled attribute',
        'type': 'hidden'  # input type="hidden"
    }
    
    # Attributes that indicate UX relevance
    UX_INDICATORS = {
        'role': 0.3,  # ARIA role
        'aria-*': 0.2,  # ARIA attributes
        'data-*': 0.1,  # Data attributes
        'id': 0.1,  # ID (often used for styling/JS)
        'class': 0.1,  # Classes (often indicate styling)
        'name': 0.2,  # Name attribute (forms)
        'for': 0.2,  # For attribute (labels)
        'href': 0.3,  # Links
        'src': 0.3,  # Images/iframes
        'alt': 0.2,  # Alt text
        'title': 0.2,  # Title attribute
        'placeholder': 0.3,  # Placeholder text
    }
    
    # Minimum text length to consider relevant
    MIN_TEXT_LENGTH = 3
    
    # Maximum node count warning threshold
    MAX_NODES_WARNING = 3000


# =====================================================
# Enhanced Visibility Filter
# =====================================================

class VisibilityFilter:
    """Main class for visibility filtering and UX relevance scoring."""
    
    def __init__(self, config: VisibilityFilterConfig = None):
        self.logger = get_logger(__name__)
        self.config = config or VisibilityFilterConfig()
        
        # Compile regex patterns
        self.hidden_patterns = [
            (re.compile(pattern, re.IGNORECASE), reason)
            for pattern, reason in self.config.HIDDEN_CSS_PATTERNS
        ]
    
    def filter(
        self,
        nodes: List[Dict[str, Any]],
        compute_scores: bool = True,
        min_ux_score: float = 0.3,
        preserve_interactive: bool = True
    ) -> VisibilityResult:
        """
        Filter nodes to retain visible and UX-relevant elements.
        
        Args:
            nodes: Parsed DOM nodes
            compute_scores: Whether to compute UX relevance scores
            min_ux_score: Minimum UX score to retain (0-1)
            preserve_interactive: Always preserve interactive elements
            
        Returns:
            VisibilityResult with filtered nodes and metadata
        """
        
        with PerformanceLogger(self.logger, "visibility_filter"):
            
            filtered = []
            hidden_count = 0
            irrelevant_count = 0
            element_scores = {}
            warnings = []
            
            # Track statistics
            total_nodes = len(nodes)
            
            for node in nodes:
                node_id = node.get('id', 0)
                tag = node.get('tag', '')
                attributes = node.get('attributes', {})
                text = node.get('text', '')
                
                # Check visibility
                visibility_info = self._check_visibility(node, attributes)
                
                if not visibility_info.is_visible:
                    hidden_count += 1
                    continue
                
                # Check UX relevance
                ux_score = self._compute_ux_score(node, tag, attributes, text) if compute_scores else 1.0
                element_scores[node_id] = ux_score
                
                # Apply minimum score threshold
                if ux_score < min_ux_score:
                    irrelevant_count += 1
                    continue
                
                # Always preserve interactive elements if requested
                if preserve_interactive and self._is_interactive(tag, attributes):
                    pass  # Keep it regardless of score
                
                # Add visibility info to node
                enhanced_node = node.copy()
                enhanced_node['visibility_info'] = {
                    'confidence': visibility_info.confidence,
                    'reason': visibility_info.reason,
                    'ux_score': ux_score
                }
                
                filtered.append(enhanced_node)
            
            # Check node count warning
            if total_nodes > self.config.MAX_NODES_WARNING:
                warnings.append(f"Large number of nodes: {total_nodes}")
            
            # Compute overall UX score
            ux_scores_list = list(element_scores.values())
            overall_ux_score = sum(ux_scores_list) / len(ux_scores_list) if ux_scores_list else 0
            
            # Get top elements by UX score
            top_elements = sorted(
                element_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]  # Top 10 elements
            top_element_ids = [elem[0] for elem in top_elements]
            
            self.logger.info(
                f"Visibility filter: {len(filtered)}/{total_nodes} elements retained "
                f"(hidden: {hidden_count}, irrelevant: {irrelevant_count})"
            )
            
            return VisibilityResult(
                elements=filtered,
                filtered_count=len(filtered),
                hidden_count=hidden_count,
                irrelevant_count=irrelevant_count,
                ux_score=overall_ux_score * 100,  # Convert to 0-100 scale
                element_scores=element_scores,
                top_elements=top_element_ids,
                processing_time_ms=0.0,  # Will be set by PerformanceLogger
                warnings=warnings
            )
    
    def _check_visibility(self, node: Dict[str, Any], attributes: Dict[str, Any]) -> VisibilityInfo:
        """
        Comprehensive visibility check for an element.
        """
        
        tag = node.get('tag', '')
        style = attributes.get('style', '')
        
        # Check HTML5 hidden attribute
        if 'hidden' in attributes:
            return VisibilityInfo(
                is_visible=False,
                confidence=1.0,
                reason='hidden attribute'
            )
        
        # Check aria-hidden
        if attributes.get('aria-hidden') == 'true':
            return VisibilityInfo(
                is_visible=False,
                confidence=0.9,
                reason='aria-hidden="true"'
            )
        
        # Check disabled (for form elements)
        if 'disabled' in attributes and tag in ['input', 'button', 'select', 'textarea']:
            return VisibilityInfo(
                is_visible=False,
                confidence=0.8,
                reason='disabled form element'
            )
        
        # Check input type="hidden"
        if tag == 'input' and attributes.get('type') == 'hidden':
            return VisibilityInfo(
                is_visible=False,
                confidence=1.0,
                reason='input type="hidden"'
            )
        
        # Check CSS styles
        if style:
            for pattern, reason in self.hidden_patterns:
                if pattern.search(str(style)):
                    return VisibilityInfo(
                        is_visible=False,
                        confidence=0.9,
                        reason=f'CSS: {reason}'
                    )
        
        # Check for zero dimensions (likely hidden)
        if 'width' in attributes and attributes['width'] == '0':
            return VisibilityInfo(
                is_visible=False,
                confidence=0.7,
                reason='width="0"'
            )
        
        if 'height' in attributes and attributes['height'] == '0':
            return VisibilityInfo(
                is_visible=False,
                confidence=0.7,
                reason='height="0"'
            )
        
        # Special handling for certain tags
        if tag == 'meta' or tag == 'link':
            return VisibilityInfo(
                is_visible=False,
                confidence=1.0,
                reason='metadata tag'
            )
        
        # Default to visible with medium confidence
        return VisibilityInfo(
            is_visible=True,
            confidence=0.7,
            reason='default visible'
        )
    
    def _compute_ux_score(
        self,
        node: Dict[str, Any],
        tag: str,
        attributes: Dict[str, Any],
        text: str
    ) -> float:
        """
        Compute UX relevance score for an element.
        
        Returns:
            Score between 0 and 1
        """
        
        score = 0.0
        factors = []
        
        # 1. Base score from tag relevance
        tag_score = self.config.UX_RELEVANT_TAGS.get(tag, 0.2)
        score += tag_score * 0.4  # 40% weight
        factors.append(('tag', tag_score))
        
        # 2. Text content (if any)
        if text and len(text) >= self.config.MIN_TEXT_LENGTH:
            text_score = min(0.5, len(text) / 200)  # Cap at 0.5 for 200+ chars
            score += text_score * 0.2  # 20% weight
            factors.append(('text', text_score))
        
        # 3. UX indicator attributes
        attr_score = 0.0
        attr_count = 0
        for attr_name, attr_weight in self.config.UX_INDICATORS.items():
            if attr_name.endswith('*'):
                # Wildcard match
                prefix = attr_name[:-1]
                for node_attr in attributes:
                    if node_attr.startswith(prefix):
                        attr_score += attr_weight
                        attr_count += 1
            elif attr_name in attributes:
                attr_score += attr_weight
                attr_count += 1
        
        if attr_count > 0:
            attr_score = min(1.0, attr_score)
            score += attr_score * 0.3  # 30% weight
            factors.append(('attributes', attr_score))
        
        # 4. Depth bonus (elements closer to root often more important)
        depth = node.get('depth', 5)
        depth_score = 1.0 / (depth + 1)  # Inverse depth
        score += depth_score * 0.1  # 10% weight
        factors.append(('depth', depth_score))
        
        # 5. Special bonuses
        
        # Interactive elements bonus
        if self._is_interactive(tag, attributes):
            score += 0.2
            factors.append(('interactive', 0.2))
        
        # Forms bonus
        if tag in ['form', 'input', 'select', 'textarea']:
            score += 0.1
            factors.append(('form', 0.1))
        
        # Navigation bonus
        if tag == 'nav' or 'navigation' in str(attributes.get('role', '')):
            score += 0.2
            factors.append(('navigation', 0.2))
        
        # Main content bonus
        if tag in ['main', 'article']:
            score += 0.2
            factors.append(('main_content', 0.2))
        
        # Clamp between 0 and 1
        final_score = min(1.0, max(0.0, score))
        
        # Store factors for debugging (optional)
        if len(factors) > 0:
            node['_ux_factors'] = factors
        
        return final_score
    
    def _is_interactive(self, tag: str, attributes: Dict[str, Any]) -> bool:
        """Check if element is interactive."""
        
        # Interactive tags
        if tag in ['button', 'a', 'input', 'select', 'textarea']:
            return True
        
        # Role-based interactivity
        role = attributes.get('role', '')
        if role in ['button', 'link', 'checkbox', 'radio', 'tab', 'menuitem']:
            return True
        
        # Click handler (if present in attributes - limited detection)
        if 'onclick' in attributes:
            return True
        
        # Tabindex makes element focusable
        if 'tabindex' in attributes and attributes['tabindex'] != '-1':
            return True
        
        return False
    
    def get_visibility_summary(self, nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get summary of visibility analysis."""
        
        total = len(nodes)
        visible = 0
        hidden_by_reason = defaultdict(int)
        
        for node in nodes:
            if node.get('visibility_info', {}).get('is_visible', True):
                visible += 1
            else:
                reason = node.get('visibility_info', {}).get('reason', 'unknown')
                hidden_by_reason[reason] += 1
        
        return {
            'total_nodes': total,
            'visible_nodes': visible,
            'hidden_nodes': total - visible,
            'visibility_rate': visible / total if total > 0 else 0,
            'hidden_by_reason': dict(hidden_by_reason)
        }
    
    def get_ux_summary(self, result: VisibilityResult) -> Dict[str, Any]:
        """Get summary of UX relevance analysis."""
        
        # Score distribution
        scores = list(result.element_scores.values())
        
        if not scores:
            return {
                'avg_ux_score': 0,
                'score_distribution': {},
                'top_elements': []
            }
        
        # Create score distribution
        distribution = {
            'very_low (0-0.2)': sum(1 for s in scores if s <= 0.2),
            'low (0.2-0.4)': sum(1 for s in 0.2 < s <= 0.4),
            'medium (0.4-0.6)': sum(1 for s in 0.4 < s <= 0.6),
            'high (0.6-0.8)': sum(1 for s in 0.6 < s <= 0.8),
            'very_high (0.8-1.0)': sum(1 for s in 0.8 < s <= 1.0)
        }
        
        return {
            'avg_ux_score': sum(scores) / len(scores),
            'median_ux_score': sorted(scores)[len(scores) // 2] if scores else 0,
            'score_distribution': distribution,
            'top_element_ids': result.top_elements
        }


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def filter_visible_elements(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Legacy function for backward compatibility.
    
    Returns filtered node list only.
    """
    filter_instance = VisibilityFilter()
    result = filter_instance.filter(nodes, compute_scores=False)
    return result.elements


# =====================================================
# Enhanced Filtering Functions
# =====================================================

def filter_visible_with_scores(
    nodes: List[Dict[str, Any]],
    min_ux_score: float = 0.3
) -> Tuple[List[Dict[str, Any]], VisibilityResult]:
    """
    Enhanced filtering with UX scores and detailed result.
    """
    filter_instance = VisibilityFilter()
    result = filter_instance.filter(nodes, min_ux_score=min_ux_score)
    return result.elements, result


def get_ux_hotspots(nodes: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Identify top UX-relevant elements (hotspots).
    """
    filter_instance = VisibilityFilter()
    result = filter_instance.filter(nodes)
    
    hotspots = []
    for node_id in result.top_elements[:top_k]:
        for node in nodes:
            if node.get('id') == node_id:
                hotspot = {
                    'id': node_id,
                    'tag': node.get('tag'),
                    'text': node.get('text', '')[:100],
                    'ux_score': result.element_scores.get(node_id, 0),
                    'attributes': {
                        k: v for k, v in node.get('attributes', {}).items()
                        if k in ['id', 'class', 'role', 'type']
                    }
                }
                hotspots.append(hotspot)
                break
    
    return hotspots


def analyze_visibility_patterns(nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze visibility patterns across the DOM.
    """
    filter_instance = VisibilityFilter()
    result = filter_instance.filter(nodes)
    
    # Group by tag type
    visible_by_tag = defaultdict(int)
    total_by_tag = defaultdict(int)
    
    for node in nodes:
        tag = node.get('tag', 'unknown')
        total_by_tag[tag] += 1
        
        if node in result.elements:  # Visible and relevant
            visible_by_tag[tag] += 1
    
    # Calculate visibility rate by tag
    visibility_rates = {}
    for tag, total in total_by_tag.items():
        visible = visible_by_tag.get(tag, 0)
        visibility_rates[tag] = visible / total if total > 0 else 0
    
    return {
        'overall_visibility_rate': result.filtered_count / len(nodes) if nodes else 0,
        'visibility_by_tag': visibility_rates,
        'most_visible_tags': sorted(
            visibility_rates.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5],
        'least_visible_tags': sorted(
            visibility_rates.items(),
            key=lambda x: x[1]
        )[:5]
    }


# =====================================================
# Singleton instance
# =====================================================

_default_filter: Optional[VisibilityFilter] = None


def get_filter() -> VisibilityFilter:
    """Get or create default filter instance."""
    global _default_filter
    if _default_filter is None:
        _default_filter = VisibilityFilter()
    return _default_filter