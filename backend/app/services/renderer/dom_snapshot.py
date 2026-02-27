"""
Enhanced DOM Snapshot Extractor

Responsible for:
- Cleaning and normalizing raw HTML
- Removing unnecessary elements (scripts, styles, tracking)
- Preserving meaningful structure and content
- Extracting metadata and structural information
- Optimizing for downstream processing
"""

from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
import re
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Comment, Doctype, NavigableString, Tag
from bs4.element import PageElement

from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Data Classes
# =====================================================

@dataclass
class DOMMetadata:
    """Metadata extracted from DOM."""
    
    title: str = ""
    description: str = ""
    keywords: List[str] = field(default_factory=list)
    canonical_url: Optional[str] = None
    language: Optional[str] = None
    charset: str = "utf-8"
    viewport: Optional[str] = None
    favicon: Optional[str] = None
    og_tags: Dict[str, str] = field(default_factory=dict)
    twitter_tags: Dict[str, str] = field(default_factory=dict)
    json_ld: List[Dict] = field(default_factory=list)


@dataclass
class DOMStats:
    """Statistics about the DOM structure."""
    
    total_elements: int = 0
    visible_elements: int = 0
    depth: int = 0
    text_nodes: int = 0
    total_text_length: int = 0
    links: int = 0
    images: int = 0
    forms: int = 0
    buttons: int = 0
    inputs: int = 0
    headings: Dict[str, int] = field(default_factory=dict)
    interactive_elements: int = 0
    aria_attributes: int = 0
    data_attributes: int = 0


@dataclass
class SnapshotResult:
    """Complete result of DOM snapshot extraction."""
    
    cleaned_html: str
    metadata: DOMMetadata
    stats: DOMStats
    element_counts: Dict[str, int]
    structural_signature: str
    processing_time_ms: float
    warnings: List[str] = field(default_factory=list)


# =====================================================
# Configuration
# =====================================================

class DOMCleanerConfig:
    """Configuration for DOM cleaning process."""
    
    # Tags to remove completely
    REMOVE_TAGS = {
        'script', 'style', 'noscript', 'iframe', 'frame',
        'embed', 'object', 'applet', 'canvas', 'svg',
        'video', 'audio', 'source', 'track'
    }
    
    # Tags to remove but keep their content
    REMOVE_TAGS_KEEP_CONTENT = {
        'span', 'font', 'center', 'b', 'i', 'u', 's',
        'strike', 'tt', 'big', 'small', 'blink', 'marquee'
    }
    
    # Tags to preserve as empty (self-closing)
    VOID_TAGS = {
        'area', 'base', 'br', 'col', 'embed', 'hr',
        'img', 'input', 'link', 'meta', 'param', 'source',
        'track', 'wbr'
    }
    
    # Tags that indicate interactive elements
    INTERACTIVE_TAGS = {
        'a', 'button', 'select', 'textarea', 'input',
        'details', 'summary', 'menu', 'menuitem'
    }
    
    # Attributes to preserve
    PRESERVE_ATTRIBUTES = {
        'id', 'class', 'href', 'src', 'alt', 'title',
        'role', 'aria-*', 'data-*', 'type', 'name',
        'value', 'placeholder', 'for', 'rel', 'target'
    }
    
    # Attributes to remove (tracking, events, etc.)
    REMOVE_ATTRIBUTES = {
        'onclick', 'onload', 'onerror', 'onmouseover',
        'onmouseout', 'onfocus', 'onblur', 'onsubmit',
        'onreset', 'onselect', 'onchange', 'style',
        'width', 'height', 'border', 'cellpadding',
        'cellspacing', 'bgcolor', 'background'
    }
    
    # Meta tags to preserve
    PRESERVE_META_NAMES = {
        'description', 'keywords', 'author', 'viewport',
        'robots', 'googlebot', 'og:*', 'twitter:*'
    }


# =====================================================
# Enhanced DOM Snapshot Extractor
# =====================================================

class DOMSnapshotExtractor:
    """Main class for DOM snapshot extraction and cleaning."""
    
    def __init__(self, config: DOMCleanerConfig = None):
        self.logger = get_logger(__name__)
        self.config = config or DOMCleanerConfig()
        
        # Compile regex patterns for efficiency
        self.whitespace_pattern = re.compile(r'\s+')
        self.url_pattern = re.compile(r'^(https?://|//|/|\.\.?/)')
    
    def extract(
        self,
        html_content: str,
        base_url: Optional[str] = None,
        preserve_interactive: bool = True,
        minify: bool = True,
        extract_metadata: bool = True,
        calculate_stats: bool = True
    ) -> SnapshotResult:
        """
        Extract and clean DOM snapshot with comprehensive analysis.
        
        Args:
            html_content: Raw HTML from renderer
            base_url: Base URL for resolving relative links
            preserve_interactive: Keep interactive elements
            minify: Minify the output HTML
            extract_metadata: Extract page metadata
            calculate_stats: Calculate DOM statistics
            
        Returns:
            SnapshotResult with cleaned HTML and metadata
        """
        
        with PerformanceLogger(self.logger, "dom_snapshot_extraction"):
            
            # Parse HTML
            soup = BeautifulSoup(html_content, "lxml")
            
            # Initialize result components
            metadata = DOMMetadata()
            stats = DOMStats()
            warnings = []
            
            # Step 1: Extract metadata
            if extract_metadata:
                metadata = self._extract_metadata(soup, base_url)
            
            # Step 2: Remove unwanted elements
            self._remove_unwanted_elements(soup)
            
            # Step 3: Clean attributes
            self._clean_attributes(soup)
            
            # Step 4: Process links and resources
            if base_url:
                self._resolve_urls(soup, base_url)
            
            # Step 5: Calculate statistics
            if calculate_stats:
                stats = self._calculate_stats(soup)
            
            # Step 6: Get cleaned HTML
            if minify:
                cleaned_html = self._minify_html(str(soup))
            else:
                cleaned_html = str(soup)
            
            # Step 7: Generate structural signature
            structural_signature = self._generate_structural_signature(soup)
            
            # Step 8: Get element counts
            element_counts = self._count_elements(soup)
            
            self.logger.info(
                f"DOM snapshot extracted: {stats.total_elements} elements, "
                f"{stats.text_nodes} text nodes"
            )
            
            return SnapshotResult(
                cleaned_html=cleaned_html,
                metadata=metadata,
                stats=stats,
                element_counts=element_counts,
                structural_signature=structural_signature,
                processing_time_ms=0.0,  # Will be set by PerformanceLogger
                warnings=warnings
            )
    
    def _remove_unwanted_elements(self, soup: BeautifulSoup) -> None:
        """Remove unwanted tags and elements."""
        
        # Remove tags completely
        for tag_name in self.config.REMOVE_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()
        
        # Remove tags but keep content
        for tag_name in self.config.REMOVE_TAGS_KEEP_CONTENT:
            for tag in soup.find_all(tag_name):
                tag.unwrap()
        
        # Remove comments
        for comment in soup.find_all(string=lambda x: isinstance(x, Comment)):
            comment.extract()
        
        # Remove doctype
        for doctype in soup.find_all(string=lambda x: isinstance(x, Doctype)):
            doctype.extract()
        
        # Remove empty tags (optional)
        self._remove_empty_tags(soup)
    
    def _remove_empty_tags(self, soup: BeautifulSoup) -> None:
        """Remove tags that have no content."""
        # Skip void tags and interactive tags
        skip_tags = self.config.VOID_TAGS.union(self.config.INTERACTIVE_TAGS)
        
        for tag in soup.find_all(True):
            if tag.name in skip_tags:
                continue
            
            # Check if tag has any meaningful content
            content = tag.get_text(strip=True)
            if not content and not tag.find_all(True):
                tag.decompose()
    
    def _clean_attributes(self, soup: BeautifulSoup) -> None:
        """Clean and normalize element attributes."""
        
        for tag in soup.find_all(True):
            attributes_to_remove = []
            
            for attr_name, attr_value in list(tag.attrs.items()):
                # Remove event handlers and styling
                if attr_name in self.config.REMOVE_ATTRIBUTES:
                    attributes_to_remove.append(attr_name)
                
                # Normalize class names
                elif attr_name == 'class' and isinstance(attr_value, list):
                    tag['class'] = [c for c in attr_value if c.strip()]
                    if not tag['class']:
                        attributes_to_remove.append('class')
                
                # Clean href/src attributes
                elif attr_name in ['href', 'src'] and isinstance(attr_value, str):
                    cleaned = self._clean_url(attr_value)
                    if cleaned:
                        tag[attr_name] = cleaned
                    else:
                        attributes_to_remove.append(attr_name)
                
                # Remove empty attributes
                elif not attr_value and attr_value != '':
                    attributes_to_remove.append(attr_name)
            
            # Remove marked attributes
            for attr in attributes_to_remove:
                del tag.attrs[attr]
    
    def _clean_url(self, url: str) -> Optional[str]:
        """Clean and validate URL."""
        if not url or url in ['#', 'javascript:void(0)', 'javascript:void(0);']:
            return None
        
        # Remove fragments and tracking parameters
        if '#' in url:
            url = url.split('#')[0]
        
        return url.strip()
    
    def _resolve_urls(self, soup: BeautifulSoup, base_url: str) -> None:
        """Resolve relative URLs to absolute."""
        
        for tag in soup.find_all(True):
            for attr in ['href', 'src']:
                if attr in tag.attrs:
                    url = tag[attr]
                    if url and not url.startswith(('http://', 'https://', '//')):
                        try:
                            tag[attr] = urljoin(base_url, url)
                        except Exception:
                            pass
    
    def _extract_metadata(self, soup: BeautifulSoup, base_url: Optional[str]) -> DOMMetadata:
        """Extract comprehensive page metadata."""
        
        metadata = DOMMetadata()
        
        # Title
        title_tag = soup.find('title')
        if title_tag:
            metadata.title = title_tag.get_text(strip=True)
        
        # Meta tags
        for meta in soup.find_all('meta'):
            name = meta.get('name', '').lower() or meta.get('property', '').lower()
            content = meta.get('content', '')
            
            if not name or not content:
                continue
            
            # Basic meta tags
            if name == 'description':
                metadata.description = content
            elif name == 'keywords':
                metadata.keywords = [k.strip() for k in content.split(',')]
            elif name == 'viewport':
                metadata.viewport = content
            elif name == 'charset' or meta.get('charset'):
                metadata.charset = meta.get('charset', 'utf-8')
            
            # Open Graph tags
            elif name.startswith('og:'):
                metadata.og_tags[name[3:]] = content
            
            # Twitter tags
            elif name.startswith('twitter:'):
                metadata.twitter_tags[name[8:]] = content
        
        # Canonical URL
        canonical = soup.find('link', rel='canonical')
        if canonical and canonical.get('href'):
            metadata.canonical_url = canonical['href']
            if base_url and not metadata.canonical_url.startswith('http'):
                metadata.canonical_url = urljoin(base_url, metadata.canonical_url)
        
        # Language
        html_tag = soup.find('html')
        if html_tag and html_tag.get('lang'):
            metadata.language = html_tag['lang']
        
        # Favicon
        favicon = soup.find('link', rel=lambda x: x and 'icon' in x.lower())
        if favicon and favicon.get('href'):
            metadata.favicon = favicon['href']
            if base_url and not metadata.favicon.startswith('http'):
                metadata.favicon = urljoin(base_url, metadata.favicon)
        
        # JSON-LD structured data
        for script in soup.find_all('script', type='application/ld+json'):
            try:
                import json
                data = json.loads(script.string)
                metadata.json_ld.append(data)
            except:
                pass
        
        return metadata
    
    def _calculate_stats(self, soup: BeautifulSoup) -> DOMStats:
        """Calculate comprehensive DOM statistics."""
        
        stats = DOMStats()
        
        # Initialize heading counters
        for i in range(1, 7):
            stats.headings[f'h{i}'] = 0
        
        # Traverse DOM
        for element in soup.descendants:
            if isinstance(element, Tag):
                stats.total_elements += 1
                
                # Count by tag type
                tag_name = element.name
                
                # Headings
                if tag_name.startswith('h') and len(tag_name) == 2 and tag_name[1].isdigit():
                    stats.headings[tag_name] += 1
                
                # Interactive elements
                elif tag_name in self.config.INTERACTIVE_TAGS:
                    stats.interactive_elements += 1
                    
                    if tag_name == 'a':
                        stats.links += 1
                    elif tag_name == 'button':
                        stats.buttons += 1
                    elif tag_name == 'input':
                        stats.inputs += 1
                    elif tag_name == 'form':
                        stats.forms += 1
                
                # Images
                elif tag_name == 'img':
                    stats.images += 1
                
                # Count attributes
                for attr_name in element.attrs:
                    if attr_name.startswith('aria-'):
                        stats.aria_attributes += 1
                    elif attr_name.startswith('data-'):
                        stats.data_attributes += 1
            
            elif isinstance(element, NavigableString) and element.strip():
                stats.text_nodes += 1
                stats.total_text_length += len(element.strip())
        
        # Calculate max depth
        stats.depth = self._calculate_max_depth(soup)
        
        return stats
    
    def _calculate_max_depth(self, soup: BeautifulSoup) -> int:
        """Calculate maximum DOM tree depth."""
        
        max_depth = 0
        
        for element in soup.find_all(True):
            depth = 1
            parent = element.parent
            while parent and parent != soup:
                depth += 1
                parent = parent.parent
            max_depth = max(max_depth, depth)
        
        return max_depth
    
    def _count_elements(self, soup: BeautifulSoup) -> Dict[str, int]:
        """Count occurrences of each tag type."""
        
        counts = {}
        for tag in soup.find_all(True):
            counts[tag.name] = counts.get(tag.name, 0) + 1
        
        return dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))
    
    def _generate_structural_signature(self, soup: BeautifulSoup) -> str:
        """Generate a signature representing DOM structure."""
        
        # Create a simplified representation of the DOM tree structure
        signature_parts = []
        
        for tag in soup.find_all(True):
            # Add tag name and important attributes
            tag_repr = tag.name
            
            if tag.get('id'):
                tag_repr += f"#{tag['id']}"
            if tag.get('class'):
                tag_repr += f".{'.'.join(tag['class'][:2])}"
            
            signature_parts.append(tag_repr)
        
        # Take first 100 elements for signature
        signature = '|'.join(signature_parts[:100])
        
        # Hash for consistent length
        import hashlib
        return hashlib.md5(signature.encode()).hexdigest()
    
    def _minify_html(self, html: str) -> str:
        """Minify HTML by removing unnecessary whitespace."""
        
        # Remove comments (already done)
        # Remove excessive whitespace
        html = self.whitespace_pattern.sub(' ', html)
        
        # Remove whitespace between tags
        html = re.sub(r'>\s+<', '><', html)
        
        # Remove leading/trailing whitespace
        html = html.strip()
        
        return html


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def extract_dom_snapshot(
    html_content: str,
    base_url: Optional[str] = None,
    **kwargs
) -> str:
    """
    Legacy function for backward compatibility.
    
    Returns only the cleaned HTML string.
    """
    extractor = DOMSnapshotExtractor()
    result = extractor.extract(html_content, base_url, **kwargs)
    return result.cleaned_html


# =====================================================
# Enhanced Extraction Functions
# =====================================================

def extract_dom_with_metadata(
    html_content: str,
    base_url: Optional[str] = None
) -> Tuple[str, DOMMetadata, DOMStats]:
    """
    Extract DOM snapshot with full metadata and statistics.
    
    Returns:
        Tuple of (cleaned_html, metadata, stats)
    """
    extractor = DOMSnapshotExtractor()
    result = extractor.extract(html_content, base_url)
    return result.cleaned_html, result.metadata, result.stats


def get_dom_statistics(html_content: str) -> DOMStats:
    """Get DOM statistics without returning the cleaned HTML."""
    extractor = DOMSnapshotExtractor()
    result = extractor.extract(html_content, calculate_stats=True)
    return result.stats


def compare_dom_snapshots(html1: str, html2: str) -> Dict[str, float]:
    """
    Compare two DOM snapshots and return similarity metrics.
    
    Useful for detecting changes between versions.
    """
    extractor = DOMSnapshotExtractor()
    
    result1 = extractor.extract(html1, calculate_stats=True)
    result2 = extractor.extract(html2, calculate_stats=True)
    
    # Compare structural signatures
    signature_similarity = 1.0 if result1.structural_signature == result2.structural_signature else 0.0
    
    # Compare element counts
    element_count_diff = abs(result1.stats.total_elements - result2.stats.total_elements)
    element_count_similarity = 1.0 - min(1.0, element_count_diff / max(1, result1.stats.total_elements))
    
    # Compare text content (simplified)
    text_diff = abs(result1.stats.total_text_length - result2.stats.total_text_length)
    text_similarity = 1.0 - min(1.0, text_diff / max(1, result1.stats.total_text_length))
    
    return {
        'structural_similarity': signature_similarity,
        'element_count_similarity': element_count_similarity,
        'text_similarity': text_similarity,
        'overall_similarity': (signature_similarity + element_count_similarity + text_similarity) / 3
    }


# =====================================================
# Singleton instance
# =====================================================

_default_extractor: Optional[DOMSnapshotExtractor] = None


def get_extractor() -> DOMSnapshotExtractor:
    """Get or create default extractor instance."""
    global _default_extractor
    if _default_extractor is None:
        _default_extractor = DOMSnapshotExtractor()
    return _default_extractor