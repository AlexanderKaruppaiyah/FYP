"""
Enhanced DOM Parser

Responsible for:
- Parsing cleaned HTML into a rich DOM tree representation
- Extracting comprehensive node attributes and relationships
- Computing node features for ML models
- Building parent-child and sibling relationships
- Identifying important UI patterns
"""

from bs4 import BeautifulSoup, Tag, NavigableString, Comment
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib
import re

from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Data Classes
# =====================================================

@dataclass
class DOMNode:
    """Rich representation of a DOM node."""
    
    id: int
    tag: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    text: str = ""
    parent_id: Optional[int] = None
    children_ids: List[int] = field(default_factory=list)
    depth: int = 0
    index: int = 0  # Position among siblings
    node_type: str = "element"  # element, text, comment
    
    # Computed features
    is_visible: bool = True
    is_interactive: bool = False
    is_heading: bool = False
    is_link: bool = False
    is_image: bool = False
    is_form_element: bool = False
    
    # Dimensions and positioning (to be filled later)
    bounding_rect: Optional[Dict[str, float]] = None
    
    # CSS computed styles (to be filled later)
    styles: Dict[str, str] = field(default_factory=dict)
    
    # Accessibility info
    aria_roles: List[str] = field(default_factory=list)
    aria_labels: Dict[str, str] = field(default_factory=dict)
    
    # Text content stats
    text_length: int = 0
    word_count: int = 0
    has_placeholder: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'id': self.id,
            'tag': self.tag,
            'attributes': self.attributes,
            'text': self.text[:512],  # Limit text length
            'parent_id': self.parent_id,
            'children_ids': self.children_ids,
            'depth': self.depth,
            'index': self.index,
            'node_type': self.node_type,
            'is_visible': self.is_visible,
            'is_interactive': self.is_interactive,
            'is_heading': self.is_heading,
            'is_link': self.is_link,
            'is_image': self.is_image,
            'is_form_element': self.is_form_element,
            'text_length': self.text_length,
            'word_count': self.word_count
        }


@dataclass
class DOMParseResult:
    """Complete result of DOM parsing."""
    
    nodes: List[DOMNode]
    root_id: Optional[int]
    node_count: int
    max_depth: int
    tag_counts: Dict[str, int]
    interactive_count: int
    text_node_count: int
    total_text_length: int
    structural_hash: str
    processing_time_ms: float
    warnings: List[str] = field(default_factory=list)


# =====================================================
# Configuration
# =====================================================

class DOMParserConfig:
    """Configuration for DOM parser."""
    
    # Interactive elements (can receive user input or clicks)
    INTERACTIVE_TAGS = {
        'a', 'button', 'input', 'select', 'textarea',
        'details', 'summary', 'menu', 'menuitem', 'label',
        'option', 'optgroup', 'datalist', 'keygen',
        'output', 'progress', 'meter'
    }
    
    # Heading tags
    HEADING_TAGS = {f'h{i}' for i in range(1, 7)}
    
    # Link tags
    LINK_TAGS = {'a', 'link', 'area'}
    
    # Image tags
    IMAGE_TAGS = {'img', 'picture', 'figure', 'figcaption', 'svg', 'canvas'}
    
    # Form elements
    FORM_TAGS = {'form', 'fieldset', 'legend', 'label', 'input', 'select', 'textarea', 'button'}
    
    # Semantic HTML5 tags (important for UX analysis)
    SEMANTIC_TAGS = {
        'header', 'footer', 'nav', 'main', 'article', 'section',
        'aside', 'figure', 'figcaption', 'mark', 'time', 'progress'
    }
    
    # Tags to ignore (noise)
    IGNORE_TAGS = {'script', 'style', 'noscript', 'iframe', 'meta', 'link'}
    
    # Maximum text length to store per node
    MAX_TEXT_LENGTH = 1024
    
    # Maximum node count before warning
    MAX_NODES_WARNING = 5000


# =====================================================
# Enhanced DOM Parser
# =====================================================

class DOMParser:
    """Main class for parsing and analyzing DOM structure."""
    
    def __init__(self, config: DOMParserConfig = None):
        self.logger = get_logger(__name__)
        self.config = config or DOMParserConfig()
        
        # Compile regex patterns
        self.whitespace_pattern = re.compile(r'\s+')
        self.url_pattern = re.compile(r'^(https?://|//|/|#)')
    
    def parse(
        self,
        cleaned_html: str,
        include_styles: bool = False,
        compute_features: bool = True,
        detect_patterns: bool = True
    ) -> DOMParseResult:
        """
        Parse cleaned HTML into rich DOM tree representation.
        
        Args:
            cleaned_html: Cleaned HTML from snapshot extractor
            include_styles: Whether to extract computed styles
            compute_features: Whether to compute node features
            detect_patterns: Whether to detect UI patterns
            
        Returns:
            DOMParseResult with nodes and metadata
        """
        
        with PerformanceLogger(self.logger, "dom_parse"):
            
            # Parse HTML
            soup = BeautifulSoup(cleaned_html, "lxml")
            
            # Find body (or use html if no body)
            body = soup.body or soup.html or soup
            
            if body is None:
                self.logger.warning("No body or html tag found")
                return DOMParseResult(
                    nodes=[],
                    root_id=None,
                    node_count=0,
                    max_depth=0,
                    tag_counts={},
                    interactive_count=0,
                    text_node_count=0,
                    total_text_length=0,
                    structural_hash=self._generate_hash(""),
                    processing_time_ms=0.0,
                    warnings=["No body or html tag found"]
                )
            
            # Initialize parsing state
            nodes: List[DOMNode] = []
            node_id_counter = 0
            parent_stack = []
            warnings = []
            
            # Track tag counts
            tag_counts = defaultdict(int)
            
            # Recursive traversal
            def traverse(
                element: Any,
                parent_id: Optional[int],
                depth: int,
                index: int
            ) -> Optional[int]:
                nonlocal node_id_counter
                
                # Handle different node types
                if isinstance(element, Comment):
                    return None
                
                elif isinstance(element, NavigableString):
                    # Text node
                    text = str(element).strip()
                    if not text:
                        return None
                    
                    node_id = node_id_counter
                    node_id_counter += 1
                    
                    # Clean text
                    text = self.whitespace_pattern.sub(' ', text)
                    
                    # Create text node
                    node = DOMNode(
                        id=node_id,
                        tag="#text",
                        node_type="text",
                        text=text[:self.config.MAX_TEXT_LENGTH],
                        parent_id=parent_id,
                        depth=depth,
                        index=index,
                        text_length=len(text),
                        word_count=len(text.split())
                    )
                    
                    nodes.append(node)
                    return node_id
                
                elif isinstance(element, Tag):
                    # Skip ignored tags
                    if element.name in self.config.IGNORE_TAGS:
                        return None
                    
                    node_id = node_id_counter
                    node_id_counter += 1
                    
                    # Update tag count
                    tag_counts[element.name] += 1
                    
                    # Extract attributes
                    attributes = dict(element.attrs)
                    
                    # Clean attributes (remove empty ones)
                    attributes = {k: v for k, v in attributes.items() if v}
                    
                    # Extract text content
                    text = element.get_text(strip=True)
                    cleaned_text = self.whitespace_pattern.sub(' ', text)
                    
                    # Create node
                    node = DOMNode(
                        id=node_id,
                        tag=element.name,
                        attributes=attributes,
                        text=cleaned_text[:self.config.MAX_TEXT_LENGTH],
                        parent_id=parent_id,
                        depth=depth,
                        index=index,
                        node_type="element"
                    )
                    
                    # Compute features if requested
                    if compute_features:
                        self._compute_node_features(node)
                    
                    # Detect patterns if requested
                    if detect_patterns:
                        self._detect_patterns(node, element)
                    
                    nodes.append(node)
                    
                    # Process children
                    child_index = 0
                    for child in element.children:
                        child_id = traverse(child, node_id, depth + 1, child_index)
                        if child_id is not None:
                            node.children_ids.append(child_id)
                            child_index += 1
                    
                    return node_id
            
            # Start traversal from body
            root_id = traverse(body, None, 0, 0)
            
            # Check node count warning
            if len(nodes) > self.config.MAX_NODES_WARNING:
                warnings.append(f"Large DOM detected: {len(nodes)} nodes")
            
            # Compute statistics
            max_depth = self._compute_max_depth(nodes)
            interactive_count = sum(1 for n in nodes if n.is_interactive)
            text_node_count = sum(1 for n in nodes if n.node_type == "text")
            total_text_length = sum(n.text_length for n in nodes)
            
            # Generate structural hash
            structural_hash = self._generate_structural_hash(nodes)
            
            self.logger.info(
                f"DOM parsed: {len(nodes)} nodes, {max_depth} max depth, "
                f"{interactive_count} interactive elements"
            )
            
            return DOMParseResult(
                nodes=nodes,
                root_id=root_id,
                node_count=len(nodes),
                max_depth=max_depth,
                tag_counts=dict(tag_counts),
                interactive_count=interactive_count,
                text_node_count=text_node_count,
                total_text_length=total_text_length,
                structural_hash=structural_hash,
                processing_time_ms=0.0,  # Set by PerformanceLogger
                warnings=warnings
            )
    
    def _compute_node_features(self, node: DOMNode) -> None:
        """Compute features for a DOM node."""
        
        tag = node.tag.lower()
        
        # Interactive elements
        if tag in self.config.INTERACTIVE_TAGS:
            node.is_interactive = True
            
            # Specific interactive types
            if tag in self.config.LINK_TAGS:
                node.is_link = True
            elif tag == 'img':
                node.is_image = True
            elif tag in self.config.FORM_TAGS:
                node.is_form_element = True
        
        # Headings
        if tag in self.config.HEADING_TAGS:
            node.is_heading = True
        
        # Check for aria attributes
        for attr in node.attributes:
            if attr.startswith('aria-'):
                if attr == 'aria-label':
                    node.aria_labels['label'] = node.attributes[attr]
                elif attr == 'aria-labelledby':
                    node.aria_labels['labelledby'] = node.attributes[attr]
                elif attr == 'aria-describedby':
                    node.aria_labels['describedby'] = node.attributes[attr]
                elif attr.startswith('aria-role'):
                    node.aria_roles.append(node.attributes[attr])
        
        # Check for placeholder (important for forms)
        if 'placeholder' in node.attributes:
            node.has_placeholder = True
        
        # Check for role attribute
        if 'role' in node.attributes:
            node.aria_roles.append(node.attributes['role'])
        
        # Update text stats
        if node.text:
            node.text_length = len(node.text)
            node.word_count = len(node.text.split())
    
    def _detect_patterns(self, node: DOMNode, element: Tag) -> None:
        """Detect common UI patterns in the node."""
        
        # Navigation detection
        if node.tag in ['nav', 'menu']:
            node.attributes['_ui_pattern'] = 'navigation'
        elif node.tag == 'header' and node.depth < 3:
            node.attributes['_ui_pattern'] = 'header'
        elif node.tag == 'footer' and node.depth < 3:
            node.attributes['_ui_pattern'] = 'footer'
        elif node.tag == 'main':
            node.attributes['_ui_pattern'] = 'main_content'
        elif node.tag == 'article':
            node.attributes['_ui_pattern'] = 'article'
        elif node.tag == 'section':
            node.attributes['_ui_pattern'] = 'section'
        
        # Form detection
        if node.is_form_element:
            if node.tag == 'form':
                node.attributes['_ui_pattern'] = 'form'
            elif node.tag == 'input':
                input_type = node.attributes.get('type', 'text')
                node.attributes['_input_type'] = input_type
                
                if input_type in ['submit', 'button']:
                    node.attributes['_ui_pattern'] = 'button'
                elif input_type == 'search':
                    node.attributes['_ui_pattern'] = 'search'
        
        # Button detection (explicit or implicit)
        if node.tag == 'button' or (node.tag == 'a' and 'btn' in str(node.attributes.get('class', ''))):
            node.attributes['_ui_pattern'] = 'button'
        
        # Search box detection
        if node.tag == 'input' and node.attributes.get('type') == 'search':
            node.attributes['_ui_pattern'] = 'search'
        elif node.tag == 'input' and 'search' in str(node.attributes.get('id', '')).lower():
            node.attributes['_ui_pattern'] = 'search'
        elif node.tag == 'input' and 'search' in str(node.attributes.get('name', '')).lower():
            node.attributes['_ui_pattern'] = 'search'
    
    def _compute_max_depth(self, nodes: List[DOMNode]) -> int:
        """Compute maximum depth of DOM tree."""
        return max((node.depth for node in nodes), default=0)
    
    def _generate_structural_hash(self, nodes: List[DOMNode]) -> str:
        """Generate a hash representing the DOM structure."""
        
        # Sort nodes by ID to ensure consistent ordering
        sorted_nodes = sorted(nodes, key=lambda n: n.id)
        
        # Create structural signature
        signature_parts = []
        
        for node in sorted_nodes:
            if node.node_type == 'element':
                part = node.tag
                
                # Add important attributes
                if 'id' in node.attributes:
                    part += f"#{node.attributes['id']}"
                if 'class' in node.attributes:
                    classes = node.attributes['class']
                    if isinstance(classes, list):
                        part += f".{'.'.join(classes[:2])}"
                
                signature_parts.append(part)
        
        # Take first 200 elements for signature
        signature = '|'.join(signature_parts[:200])
        
        return self._generate_hash(signature)
    
    def _generate_hash(self, content: str) -> str:
        """Generate MD5 hash of content."""
        return hashlib.md5(content.encode()).hexdigest()
    
    def get_node_by_id(self, nodes: List[DOMNode], node_id: int) -> Optional[DOMNode]:
        """Get node by ID."""
        for node in nodes:
            if node.id == node_id:
                return node
        return None
    
    def get_element_by_id(self, nodes: List[DOMNode], element_id: str) -> Optional[DOMNode]:
        """Get node by HTML id attribute."""
        for node in nodes:
            if node.attributes.get('id') == element_id:
                return node
        return None
    
    def get_nodes_by_tag(self, nodes: List[DOMNode], tag: str) -> List[DOMNode]:
        """Get all nodes with given tag."""
        return [n for n in nodes if n.tag == tag]
    
    def get_interactive_elements(self, nodes: List[DOMNode]) -> List[DOMNode]:
        """Get all interactive elements."""
        return [n for n in nodes if n.is_interactive]
    
    def build_tree_structure(self, nodes: List[DOMNode]) -> Dict[int, List[int]]:
        """Build parent-children relationship mapping."""
        tree = defaultdict(list)
        for node in nodes:
            if node.parent_id is not None:
                tree[node.parent_id].append(node.id)
        return dict(tree)


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def parse_dom(cleaned_html: str) -> List[Dict[str, Any]]:
    """
    Legacy function for backward compatibility.
    
    Returns simple node list as dictionaries.
    """
    parser = DOMParser()
    result = parser.parse(cleaned_html, compute_features=False, detect_patterns=False)
    
    # Convert to legacy format
    return [node.to_dict() for node in result.nodes]


# =====================================================
# Enhanced Parsing Functions
# =====================================================

def parse_dom_enhanced(
    cleaned_html: str,
    include_styles: bool = False,
    detect_patterns: bool = True
) -> DOMParseResult:
    """
    Enhanced DOM parsing with full features.
    """
    parser = DOMParser()
    return parser.parse(
        cleaned_html,
        include_styles=include_styles,
        compute_features=True,
        detect_patterns=detect_patterns
    )


def extract_dom_structure(cleaned_html: str) -> Dict[str, Any]:
    """
    Extract structural information from DOM.
    
    Returns:
        Dictionary with structural metrics
    """
    parser = DOMParser()
    result = parser.parse(cleaned_html)
    
    return {
        'node_count': result.node_count,
        'max_depth': result.max_depth,
        'tag_counts': result.tag_counts,
        'interactive_count': result.interactive_count,
        'text_node_count': result.text_node_count,
        'total_text_length': result.total_text_length,
        'structural_hash': result.structural_hash
    }


def find_ui_patterns(cleaned_html: str) -> Dict[str, List[Dict]]:
    """
    Find common UI patterns in the DOM.
    
    Returns:
        Dictionary mapping pattern names to list of matching nodes
    """
    parser = DOMParser()
    result = parser.parse(cleaned_html, detect_patterns=True)
    
    patterns = defaultdict(list)
    
    for node in result.nodes:
        pattern = node.attributes.get('_ui_pattern')
        if pattern:
            patterns[pattern].append({
                'id': node.id,
                'tag': node.tag,
                'text': node.text[:100],
                'depth': node.depth
            })
    
    return dict(patterns)


def compare_dom_structures(html1: str, html2: str) -> Dict[str, float]:
    """
    Compare two DOM structures and return similarity metrics.
    """
    parser = DOMParser()
    
    result1 = parser.parse(html1)
    result2 = parser.parse(html2)
    
    # Compare structural hashes
    hash_similarity = 1.0 if result1.structural_hash == result2.structural_hash else 0.0
    
    # Compare node counts
    node_count_similarity = 1.0 - abs(result1.node_count - result2.node_count) / max(
        result1.node_count, result2.node_count, 1
    )
    
    # Compare tag distribution
    all_tags = set(result1.tag_counts.keys()) | set(result2.tag_counts.keys())
    tag_similarities = []
    
    for tag in all_tags:
        count1 = result1.tag_counts.get(tag, 0)
        count2 = result2.tag_counts.get(tag, 0)
        if count1 + count2 > 0:
            similarity = 1.0 - abs(count1 - count2) / max(count1, count2, 1)
            tag_similarities.append(similarity)
    
    tag_similarity = sum(tag_similarities) / len(tag_similarities) if tag_similarities else 1.0
    
    return {
        'structural_hash_similarity': hash_similarity,
        'node_count_similarity': node_count_similarity,
        'tag_distribution_similarity': tag_similarity,
        'overall_similarity': (hash_similarity + node_count_similarity + tag_similarity) / 3
    }


# =====================================================
# Singleton instance
# =====================================================

_default_parser: Optional[DOMParser] = None


def get_parser() -> DOMParser:
    """Get or create default parser instance."""
    global _default_parser
    if _default_parser is None:
        _default_parser = DOMParser()
    return _default_parser