"""
Enhanced Text Extractor

Responsible for:
- Extracting meaningful visible text from DOM nodes
- Intelligent text cleaning and normalization
- Preserving semantic structure (headings, lists, etc.)
- Extracting text by importance/priority
- Preparing text for embedding and LLM analysis
- Multi-language support
"""

from typing import List, Dict, Any, Optional, Tuple
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
import html

from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Data Classes
# =====================================================

@dataclass
class ExtractedText:
    """Result of text extraction with metadata."""
    
    full_text: str
    truncated_text: str
    chunks: List[str]
    stats: Dict[str, Any]
    language: Optional[str] = None
    processing_time_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)


@dataclass
class TextChunk:
    """A chunk of text with metadata."""
    
    text: str
    source_tag: str
    importance: float  # 0-1 importance score
    position: int  # Position in DOM
    length: int
    word_count: int


# =====================================================
# Configuration
# =====================================================

class TextExtractorConfig:
    """Configuration for text extraction."""
    
    # Minimum text length to consider
    MIN_TEXT_LENGTH: int = 3
    
    # Maximum total text length
    MAX_TEXT_LENGTH: int = 10000
    
    # Chunk size for splitting (for embeddings)
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    
    # Tags that indicate important text
    IMPORTANT_TAGS = {
        'h1': 1.0, 'h2': 0.9, 'h3': 0.8, 'h4': 0.7, 'h5': 0.6, 'h6': 0.5,
        'title': 1.0, 'meta[name="description"]': 0.9,
        'p': 0.7, 'article': 0.8, 'section': 0.7,
        'strong': 0.6, 'em': 0.5, 'b': 0.5, 'i': 0.4,
        'li': 0.6, 'td': 0.5, 'th': 0.7,
        'a': 0.5, 'button': 0.5,
        'label': 0.5, 'placeholder': 0.4,
    }
    
    # Tags to skip (already handled by visibility filter)
    SKIP_TAGS = {'script', 'style', 'noscript', 'meta', 'link'}
    
    # Languages to keep
    SUPPORTED_LANGUAGES = {'en', 'es', 'fr', 'de', 'it', 'pt', 'nl', 'ru', 'zh', 'ja', 'ko'}
    
    # Whether to preserve structure markers
    PRESERVE_STRUCTURE: bool = True
    
    # Whether to deduplicate text
    DEDUPLICATE: bool = True


# =====================================================
# Enhanced Text Extractor
# =====================================================

class TextExtractor:
    """Main class for extracting and cleaning text."""
    
    def __init__(self, config: Optional[TextExtractorConfig] = None):
        self.logger = get_logger(__name__)
        self.config = config or TextExtractorConfig()
        
        # Compile regex patterns
        self.whitespace_pattern = re.compile(r'\s+')
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.email_pattern = re.compile(r'\S+@\S+\.\S+')
        self.special_chars_pattern = re.compile(r'[^\w\s.,!?;:\'"()\[\]{}@\-]')
        self.number_pattern = re.compile(r'\b\d+\b')
    
    def extract(
        self,
        nodes: List[Dict[str, Any]],
        max_length: Optional[int] = None,
        include_metadata: bool = True,
        structure_aware: bool = True
    ) -> ExtractedText:
        """
        Extract and clean text from DOM nodes.
        
        Args:
            nodes: Parsed DOM nodes
            max_length: Maximum text length to return
            include_metadata: Whether to include metadata in output
            structure_aware: Whether to preserve structural markers
            
        Returns:
            ExtractedText object with text and metadata
        """
        
        with PerformanceLogger(self.logger, "text_extraction"):
            
            if not nodes:
                return ExtractedText(
                    full_text="",
                    truncated_text="",
                    chunks=[],
                    stats={'total_chars': 0, 'total_words': 0, 'node_count': 0}
                )
            
            # Extract text chunks with importance
            chunks = self._extract_chunks(nodes, structure_aware)
            
            # Sort by importance and position
            chunks.sort(key=lambda x: (-x.importance, x.position))
            
            # Combine text
            full_text = self._combine_chunks(chunks)
            
            # Clean text
            full_text = self._clean_text(full_text)
            
            # Deduplicate if configured
            if self.config.DEDUPLICATE:
                full_text = self._deduplicate_text(full_text)
            
            # Detect language
            language = self._detect_language(full_text) if include_metadata else None
            
            # Create chunks for embedding
            text_chunks = self._create_chunks(full_text)
            
            # Truncate if needed
            max_len = max_length or self.config.MAX_TEXT_LENGTH
            truncated_text = full_text[:max_len]
            
            # Compute statistics
            stats = self._compute_stats(chunks, full_text)
            
            self.logger.info(
                f"Extracted {stats['total_chars']} characters, "
                f"{stats['total_words']} words from {len(chunks)} nodes"
            )
            
            return ExtractedText(
                full_text=full_text,
                truncated_text=truncated_text,
                chunks=text_chunks,
                stats=stats,
                language=language,
                processing_time_ms=0.0  # Will be set by PerformanceLogger
            )
    
    def _extract_chunks(
        self,
        nodes: List[Dict[str, Any]],
        structure_aware: bool
    ) -> List[TextChunk]:
        """Extract text chunks with importance scores."""
        
        chunks = []
        
        for i, node in enumerate(nodes):
            tag = node.get('tag', '')
            text = node.get('text', '')
            
            # Skip empty or too short text
            if not text or len(text) < self.config.MIN_TEXT_LENGTH:
                continue
            
            # Skip if tag should be skipped
            if tag in self.config.SKIP_TAGS:
                continue
            
            # Get importance based on tag
            importance = self.config.IMPORTANT_TAGS.get(tag, 0.3)
            
            # Boost importance for visible elements
            if node.get('is_visible', True):
                importance *= 1.2
            
            # Boost importance for interactive elements
            if node.get('is_interactive', False):
                importance *= 1.1
            
            # Boost based on text length (longer texts might be more important)
            text_len = len(text)
            if text_len > 100:
                importance *= 1.1
            
            # Add structural markers if configured
            if structure_aware and tag.startswith('h'):
                text = f"[HEADING] {text}"
            elif structure_aware and tag == 'li':
                text = f"• {text}"
            elif structure_aware and tag == 'td':
                text = f"[TABLE] {text}"
            
            chunks.append(TextChunk(
                text=text,
                source_tag=tag,
                importance=min(1.0, importance),
                position=i,
                length=text_len,
                word_count=len(text.split())
            ))
        
        return chunks
    
    def _combine_chunks(self, chunks: List[TextChunk]) -> str:
        """Combine text chunks into a single string."""
        
        # Take highest importance chunks first
        selected_chunks = []
        total_length = 0
        
        for chunk in chunks:
            if total_length + chunk.length <= self.config.MAX_TEXT_LENGTH:
                selected_chunks.append(chunk.text)
                total_length += chunk.length
            else:
                # Add partial if we can fit some
                remaining = self.config.MAX_TEXT_LENGTH - total_length
                if remaining > self.config.MIN_TEXT_LENGTH:
                    selected_chunks.append(chunk.text[:remaining])
                break
        
        return " ".join(selected_chunks)
    
    def _clean_text(self, text: str) -> str:
        """
        Advanced text cleaning.
        """
        
        # Unescape HTML entities
        text = html.unescape(text)
        
        # Normalize Unicode
        text = unicodedata.normalize('NFKC', text)
        
        # Remove URLs
        text = self.url_pattern.sub(' [URL] ', text)
        
        # Remove emails
        text = self.email_pattern.sub(' [EMAIL] ', text)
        
        # Remove special characters (but keep sentence punctuation)
        text = self.special_chars_pattern.sub(' ', text)
        
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text)
        
        # Remove extra spaces around punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        text = re.sub(r'([.,!?;:])\s+', r'\1 ', text)
        
        # Fix common issues
        text = re.sub(r'\.{2,}', '...', text)  # Ellipsis
        text = re.sub(r'!\?', '?!', text)  # Interrobang
        
        return text.strip()
    
    def _deduplicate_text(self, text: str) -> str:
        """
        Remove duplicate sentences or phrases.
        """
        
        # Split into sentences (simple approach)
        sentences = re.split(r'[.!?]+', text)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Normalize for comparison
            norm_sentence = sentence.lower().strip()
            
            if norm_sentence not in seen:
                seen.add(norm_sentence)
                unique_sentences.append(sentence)
        
        return '. '.join(unique_sentences) + ('.' if unique_sentences else '')
    
    def _create_chunks(self, text: str) -> List[str]:
        """
        Split text into chunks for embedding models.
        """
        
        if len(text) <= self.config.CHUNK_SIZE:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Find end of chunk
            end = min(start + self.config.CHUNK_SIZE, len(text))
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence ending
                sentence_end = text.rfind('. ', start, end)
                if sentence_end > start:
                    end = sentence_end + 1
                else:
                    # Look for space
                    space_pos = text.rfind(' ', start, end)
                    if space_pos > start:
                        end = space_pos
            
            chunks.append(text[start:end].strip())
            start = end - self.config.CHUNK_OVERLAP  # Overlap
        
        return chunks
    
    def _detect_language(self, text: str) -> Optional[str]:
        """
        Detect language of text.
        
        Simple implementation - in production, use langdetect or fasttext.
        """
        try:
            # Simple character-based detection
            # This is a placeholder - use proper language detection in production
            return 'en'  # Default to English
        except:
            return None
    
    def _compute_stats(
        self,
        chunks: List[TextChunk],
        full_text: str
    ) -> Dict[str, Any]:
        """Compute text statistics."""
        
        words = full_text.split()
        
        # Word frequency
        word_freq = Counter(words)
        top_words = word_freq.most_common(10)
        
        # Sentence count (simple)
        sentences = re.split(r'[.!?]+', full_text)
        sentences = [s for s in sentences if s.strip()]
        
        stats = {
            'total_chars': len(full_text),
            'total_words': len(words),
            'unique_words': len(word_freq),
            'sentence_count': len(sentences),
            'avg_word_length': sum(len(w) for w in words) / len(words) if words else 0,
            'avg_sentence_length': len(words) / len(sentences) if sentences else 0,
            'node_count': len(chunks),
            'top_words': top_words,
            'lexical_diversity': len(word_freq) / len(words) if words else 0,
        }
        
        # Add tag distribution
        tag_counts = Counter(c.source_tag for c in chunks)
        stats['tag_distribution'] = dict(tag_counts.most_common(5))
        
        return stats
    
    def extract_important_text(
        self,
        nodes: List[Dict[str, Any]],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Extract only the most important text elements.
        
        Returns:
            List of important text snippets with metadata
        """
        
        chunks = self._extract_chunks(nodes, structure_aware=True)
        chunks.sort(key=lambda x: -x.importance)
        
        important = []
        for chunk in chunks[:top_k]:
            important.append({
                'text': chunk.text[:200],  # Truncate for display
                'source_tag': chunk.source_tag,
                'importance': chunk.importance,
                'length': chunk.length
            })
        
        return important
    
    def get_text_summary(self, text: str, max_sentences: int = 3) -> str:
        """
        Generate a summary of the text.
        
        Simple extractive summary - takes first few sentences.
        For production, use proper summarization models.
        """
        
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= max_sentences:
            return text
        
        # Take first sentences (often contain key info)
        summary = '. '.join(sentences[:max_sentences]) + '.'
        
        return summary


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def extract_text_content(nodes: List[Dict[str, Any]]) -> str:
    """
    Legacy function for backward compatibility.
    
    Returns combined cleaned text string.
    """
    extractor = TextExtractor()
    result = extractor.extract(nodes)
    return result.full_text


# =====================================================
# Enhanced Extraction Functions
# =====================================================

def extract_text_enhanced(
    nodes: List[Dict[str, Any]],
    max_length: Optional[int] = None
) -> ExtractedText:
    """
    Enhanced text extraction with full metadata.
    """
    extractor = TextExtractor()
    return extractor.extract(nodes, max_length)


def extract_text_chunks_for_embedding(
    nodes: List[Dict[str, Any]],
    chunk_size: int = 512
) -> List[str]:
    """
    Extract text chunks optimized for embedding models.
    """
    config = TextExtractorConfig()
    config.CHUNK_SIZE = chunk_size
    
    extractor = TextExtractor(config)
    result = extractor.extract(nodes)
    
    return result.chunks


def get_text_statistics(nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Get detailed text statistics without returning the text.
    """
    extractor = TextExtractor()
    result = extractor.extract(nodes)
    return result.stats


def extract_important_phrases(
    nodes: List[Dict[str, Any]],
    top_k: int = 20
) -> List[str]:
    """
    Extract important phrases using simple TF-IDF approach.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    extractor = TextExtractor()
    result = extractor.extract(nodes)
    
    # Split into sentences
    sentences = re.split(r'[.!?]+', result.full_text)
    sentences = [s.strip() for s in sentences if len(s.split()) > 3]
    
    if len(sentences) < 2:
        return sentences[:top_k]
    
    # Compute TF-IDF
    vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(sentences)
    
    # Score sentences by average TF-IDF
    scores = tfidf_matrix.sum(axis=1).A1
    
    # Get top sentences
    top_indices = scores.argsort()[-top_k:][::-1]
    top_sentences = [sentences[i] for i in top_indices]
    
    return top_sentences


# =====================================================
# HTML-specific extraction
# =====================================================

def extract_text_from_html(html_content: str) -> str:
    """
    Quick text extraction directly from HTML string.
    
    Useful for rapid prototyping.
    """
    from bs4 import BeautifulSoup
    
    soup = BeautifulSoup(html_content, 'lxml')
    
    # Remove script and style elements
    for script in soup(["script", "style"]):
        script.decompose()
    
    # Get text
    text = soup.get_text()
    
    # Clean
    lines = (line.strip() for line in text.splitlines())
    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
    text = ' '.join(chunk for chunk in chunks if chunk)
    
    return text


def extract_metadata_text(html_content: str) -> Dict[str, str]:
    """
    Extract metadata text (title, description, keywords).
    """
    from bs4 import BeautifulSoup
    
    soup = BeautifulSoup(html_content, 'lxml')
    
    metadata = {}
    
    # Title
    title_tag = soup.find('title')
    if title_tag:
        metadata['title'] = title_tag.get_text(strip=True)
    
    # Meta description
    meta_desc = soup.find('meta', attrs={'name': 'description'})
    if meta_desc and meta_desc.get('content'):
        metadata['description'] = meta_desc['content']
    
    # Meta keywords
    meta_keywords = soup.find('meta', attrs={'name': 'keywords'})
    if meta_keywords and meta_keywords.get('content'):
        metadata['keywords'] = meta_keywords['content']
    
    # Open Graph
    og_title = soup.find('meta', attrs={'property': 'og:title'})
    if og_title and og_title.get('content'):
        metadata['og_title'] = og_title['content']
    
    return metadata


# =====================================================
# Singleton instance
# =====================================================

_default_extractor: Optional[TextExtractor] = None


def get_extractor() -> TextExtractor:
    """Get or create default extractor instance."""
    global _default_extractor
    if _default_extractor is None:
        _default_extractor = TextExtractor()
    return _default_extractor