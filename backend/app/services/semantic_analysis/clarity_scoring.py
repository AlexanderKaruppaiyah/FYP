"""
Enhanced Semantic Clarity Scoring

Responsible for:
- Multi-dimensional semantic quality assessment
- Readability metrics (Flesch-Kincaid, etc.)
- Coherence and cohesion analysis
- Topic consistency
- Information density
- Sentiment and tone analysis
- Domain-specific adaptations
"""

import torch
import numpy as np
import re
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
from dataclasses import dataclass, field
import math

from app.services.semantic_analysis.embedding_model import (
    encode_text,
    compute_text_similarity,
    get_model as get_embedding_model
)
from app.core.logger import get_logger, PerformanceLogger
from app.core.config import settings


# =====================================================
# Data Classes
# =====================================================

@dataclass
class SemanticScoreResult:
    """Complete semantic scoring result."""
    
    overall_score: float
    readability_score: float
    coherence_score: float
    topic_score: float
    info_density_score: float
    sentiment_score: float
    
    # Detailed metrics
    readability_metrics: Dict[str, float] = field(default_factory=dict)
    coherence_metrics: Dict[str, float] = field(default_factory=dict)
    topic_metrics: Dict[str, Any] = field(default_factory=dict)
    
    # Text statistics
    stats: Dict[str, Any] = field(default_factory=dict)
    
    processing_time_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)


@dataclass
class ReadabilityMetrics:
    """Detailed readability metrics."""
    
    flesch_reading_ease: float
    flesch_kincaid_grade: float
    gunning_fog: float
    coleman_liau_index: float
    smog_index: float
    automated_readability_index: float
    avg_sentence_length: float
    avg_word_length: float
    avg_syllables_per_word: float
    complex_word_ratio: float


# =====================================================
# Configuration
# =====================================================

class SemanticScoringConfig:
    """Configuration for semantic scoring."""
    
    # Readability weights
    READABILITY_WEIGHTS = {
        'flesch': 0.3,
        'flesch_kincaid': 0.2,
        'gunning_fog': 0.2,
        'coleman_liau': 0.15,
        'smog': 0.15
    }
    
    # Coherence settings
    COHERENCE_CHUNK_SIZE: int = 200  # Characters per chunk
    COHERENCE_CHUNK_OVERLAP: int = 50
    MIN_COHERENCE_CHUNKS: int = 2
    
    # Topic settings
    TOPIC_SIMILARITY_THRESHOLD: float = 0.7
    MAX_TOPICS: int = 5
    
    # Information density
    MIN_WORDS_PER_SENTENCE: int = 5
    MAX_WORDS_PER_SENTENCE: int = 40
    IDEAL_WORDS_PER_SENTENCE: int = 18
    
    # Score weights
    READABILITY_WEIGHT: float = 0.3
    COHERENCE_WEIGHT: float = 0.3
    TOPIC_WEIGHT: float = 0.2
    DENSITY_WEIGHT: float = 0.1
    SENTIMENT_WEIGHT: float = 0.1
    
    # Language detection
    DETECT_LANGUAGE: bool = True
    DEFAULT_LANGUAGE: str = 'en'


# =====================================================
# Enhanced Semantic Scorer
# =====================================================

class SemanticScorer:
    """Main class for semantic scoring."""
    
    def __init__(self, config: Optional[SemanticScoringConfig] = None):
        self.logger = get_logger(__name__)
        self.config = config or SemanticScoringConfig()
        
        # Simple syllable counter (English)
        self.syllable_pattern = re.compile(r'[aeiouy]+', re.IGNORECASE)
        
        # Complex word patterns (3+ syllables)
        self.complex_word_pattern = re.compile(r'\b\w{6,}\b')
    
    def score(
        self,
        text: str,
        return_details: bool = True
    ) -> Union[float, SemanticScoreResult]:
        """
        Compute comprehensive semantic score.
        
        Args:
            text: Input text
            return_details: Whether to return detailed metrics
            
        Returns:
            Overall score or detailed result object
        """
        
        with PerformanceLogger(self.logger, "semantic_scoring"):
            
            if not text or len(text.strip()) < 10:
                self.logger.warning("Text too short for semantic scoring")
                if return_details:
                    return self._get_default_result(warnings=["Text too short"])
                return 0.5
            
            # Compute individual scores
            readability_result = self._score_readability(text)
            coherence_result = self._score_coherence(text)
            topic_result = self._score_topic_consistency(text)
            density_result = self._score_info_density(text)
            sentiment_result = self._score_sentiment(text)
            
            # Combine scores with weights
            overall = (
                readability_result['score'] * self.config.READABILITY_WEIGHT +
                coherence_result['score'] * self.config.COHERENCE_WEIGHT +
                topic_result['score'] * self.config.TOPIC_WEIGHT +
                density_result['score'] * self.config.DENSITY_WEIGHT +
                sentiment_result['score'] * self.config.SENTIMENT_WEIGHT
            )
            
            self.logger.info(f"Semantic score: {overall:.4f}")
            
            if not return_details:
                return overall
            
            # Collect statistics
            stats = self._compute_text_stats(text)
            
            return SemanticScoreResult(
                overall_score=overall,
                readability_score=readability_result['score'],
                coherence_score=coherence_result['score'],
                topic_score=topic_result['score'],
                info_density_score=density_result['score'],
                sentiment_score=sentiment_result['score'],
                readability_metrics=readability_result.get('metrics', {}),
                coherence_metrics=coherence_result.get('metrics', {}),
                topic_metrics=topic_result.get('topics', {}),
                stats=stats
            )
    
    def _score_readability(self, text: str) -> Dict[str, Any]:
        """Compute readability scores using multiple metrics."""
        
        # Split into sentences and words
        sentences = self._split_sentences(text)
        words = text.split()
        
        if not sentences or not words:
            return {'score': 0.5, 'metrics': {}}
        
        # Count syllables and complex words
        total_syllables = 0
        complex_words = 0
        
        for word in words:
            syllables = self._count_syllables(word)
            total_syllables += syllables
            if syllables >= 3:
                complex_words += 1
        
        # Calculate metrics
        num_sentences = len(sentences)
        num_words = len(words)
        num_chars = len(text)
        
        # Avoid division by zero
        if num_sentences == 0:
            return {'score': 0.5, 'metrics': {}}
        
        # Flesch Reading Ease
        flesch = 206.835 - 1.015 * (num_words / num_sentences) - 84.6 * (total_syllables / num_words)
        flesch = max(0, min(100, flesch)) / 100  # Normalize to 0-1
        
        # Flesch-Kincaid Grade Level
        fk_grade = 0.39 * (num_words / num_sentences) + 11.8 * (total_syllables / num_words) - 15.59
        fk_score = max(0, 1 - fk_grade / 20)  # Lower grade is better
        
        # Gunning Fog Index
        fog = 0.4 * ((num_words / num_sentences) + 100 * (complex_words / num_words))
        fog_score = max(0, 1 - fog / 25)
        
        # Coleman-Liau Index
        L = (num_chars / num_words) * 100
        S = (num_sentences / num_words) * 100
        coleman = 0.0588 * L - 0.296 * S - 15.8
        coleman_score = max(0, 1 - coleman / 20)
        
        # SMOG Index
        smog = 1.0430 * math.sqrt(complex_words * (30 / num_sentences)) + 3.1291
        smog_score = max(0, 1 - smog / 20)
        
        # Combined score
        metrics = {
            'flesch': flesch,
            'flesch_kincaid': fk_score,
            'gunning_fog': fog_score,
            'coleman_liau': coleman_score,
            'smog': smog_score,
            'avg_sentence_length': num_words / num_sentences,
            'avg_word_length': num_chars / num_words,
            'avg_syllables_per_word': total_syllables / num_words,
            'complex_word_ratio': complex_words / num_words
        }
        
        # Weighted combination
        score = (
            flesch * self.config.READABILITY_WEIGHTS['flesch'] +
            fk_score * self.config.READABILITY_WEIGHTS['flesch_kincaid'] +
            fog_score * self.config.READABILITY_WEIGHTS['gunning_fog'] +
            coleman_score * self.config.READABILITY_WEIGHTS['coleman_liau'] +
            smog_score * self.config.READABILITY_WEIGHTS['smog']
        )
        
        return {'score': score, 'metrics': metrics}
    
    def _score_coherence(self, text: str) -> Dict[str, Any]:
        """
        Measure semantic coherence between text segments.
        """
        
        # Split into chunks
        chunks = self._split_into_chunks(
            text,
            self.config.COHERENCE_CHUNK_SIZE,
            self.config.COHERENCE_CHUNK_OVERLAP
        )
        
        if len(chunks) < self.config.MIN_COHERENCE_CHUNKS:
            return {'score': 0.5, 'metrics': {}}
        
        # Get embeddings for chunks
        try:
            embeddings = encode_batch(chunks, return_numpy=False)
        except Exception as e:
            self.logger.warning(f"Failed to get embeddings: {e}")
            return {'score': 0.5, 'metrics': {}}
        
        # Compute similarities between consecutive chunks
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = torch.cosine_similarity(
                embeddings[i].unsqueeze(0),
                embeddings[i + 1].unsqueeze(0)
            ).item()
            similarities.append(sim)
        
        # Also compute similarity between first and last (global coherence)
        global_sim = torch.cosine_similarity(
            embeddings[0].unsqueeze(0),
            embeddings[-1].unsqueeze(0)
        ).item()
        
        # Combine scores
        local_coherence = np.mean(similarities)
        global_coherence = global_sim
        
        # Weighted combination (local coherence matters more)
        score = 0.7 * local_coherence + 0.3 * global_coherence
        
        # Normalize to 0-1 (cosine sim is already -1 to 1, but usually positive)
        score = max(0, min(1, (score + 1) / 2))
        
        metrics = {
            'local_coherence': local_coherence,
            'global_coherence': global_coherence,
            'num_chunks': len(chunks),
            'similarity_std': np.std(similarities) if similarities else 0
        }
        
        return {'score': score, 'metrics': metrics}
    
    def _score_topic_consistency(self, text: str) -> Dict[str, Any]:
        """
        Analyze topic consistency throughout the text.
        """
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        if len(sentences) < 3:
            return {'score': 0.5, 'topics': {}}
        
        # Get embeddings for sentences
        try:
            embeddings = encode_batch(sentences, return_numpy=False)
        except Exception as e:
            self.logger.warning(f"Failed to get embeddings: {e}")
            return {'score': 0.5, 'topics': {}}
        
        # Compute centroid
        centroid = embeddings.mean(dim=0)
        
        # Compute distances to centroid
        distances = []
        for emb in embeddings:
            sim = torch.cosine_similarity(centroid.unsqueeze(0), emb.unsqueeze(0))
            distances.append(sim.item())
        
        # Topic consistency = average similarity to centroid
        consistency = np.mean(distances)
        
        # Detect topic shifts (sentences far from centroid)
        threshold = self.config.TOPIC_SIMILARITY_THRESHOLD
        shifts = sum(1 for d in distances if d < threshold)
        shift_ratio = shifts / len(sentences)
        
        # Identify main topics (simplified - would use topic modeling in production)
        topics = self._extract_topics(sentences, distances, embeddings)
        
        # Score: high consistency, low shift ratio
        score = consistency * (1 - shift_ratio)
        score = max(0, min(1, score))
        
        return {
            'score': score,
            'topics': {
                'consistency': consistency,
                'shift_ratio': shift_ratio,
                'num_shifts': shifts,
                'main_topics': topics
            }
        }
    
    def _score_info_density(self, text: str) -> Dict[str, Any]:
        """
        Measure information density and efficiency.
        """
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        if not sentences:
            return {'score': 0.5}
        
        # Word counts per sentence
        word_counts = [len(s.split()) for s in sentences]
        
        # Ideal sentence length (avoid too short or too long)
        length_scores = []
        for wc in word_counts:
            if wc < self.config.MIN_WORDS_PER_SENTENCE:
                score = wc / self.config.MIN_WORDS_PER_SENTENCE
            elif wc > self.config.MAX_WORDS_PER_SENTENCE:
                score = self.config.MAX_WORDS_PER_SENTENCE / wc
            else:
                # Peak at ideal length
                deviation = abs(wc - self.config.IDEAL_WORDS_PER_SENTENCE)
                score = math.exp(-deviation / 10)
            length_scores.append(score)
        
        avg_length_score = np.mean(length_scores)
        
        # Lexical diversity (unique words / total words)
        words = text.split()
        unique_words = len(set(w.lower() for w in words))
        lexical_diversity = unique_words / len(words) if words else 0
        
        # Information density (nouns + verbs ratio)
        # Simplified: just count content words
        content_words = sum(1 for w in words if len(w) > 3)  # Approximation
        content_ratio = content_words / len(words) if words else 0
        
        # Combine scores
        score = 0.4 * avg_length_score + 0.3 * lexical_diversity + 0.3 * content_ratio
        
        return {
            'score': score,
            'metrics': {
                'avg_sentence_length': np.mean(word_counts),
                'lexical_diversity': lexical_diversity,
                'content_ratio': content_ratio,
                'unique_words': unique_words
            }
        }
    
    def _score_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment and tone.
        
        Simplified - in production, use a proper sentiment model.
        """
        
        # Simple lexicon-based sentiment
        positive_words = {'good', 'great', 'excellent', 'amazing', 'wonderful', 
                         'best', 'love', 'perfect', 'awesome', 'fantastic'}
        negative_words = {'bad', 'worst', 'terrible', 'awful', 'horrible',
                         'hate', 'poor', 'mediocre', 'disappointing'}
        
        words = set(w.lower() for w in text.split())
        
        pos_count = len(words & positive_words)
        neg_count = len(words & negative_words)
        
        if pos_count + neg_count > 0:
            sentiment = pos_count / (pos_count + neg_count)
        else:
            sentiment = 0.5  # Neutral
        
        # Score: balanced sentiment (not too extreme) is better for UX
        # Slightly positive is ideal
        ideal = 0.6
        score = 1 - abs(sentiment - ideal) * 2
        score = max(0, min(1, score))
        
        return {
            'score': score,
            'metrics': {
                'sentiment': sentiment,
                'positive_words': pos_count,
                'negative_words': neg_count
            }
        }
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]
    
    def _split_into_chunks(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + chunk_size, len(text))
            
            # Try to end at sentence boundary
            if end < len(text):
                # Look for sentence end
                sentence_end = text.rfind('. ', start, end)
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunks.append(text[start:end].strip())
            start = end - overlap
        
        return [c for c in chunks if c]
    
    def _count_syllables(self, word: str) -> int:
        """Count syllables in a word (simplified)."""
        word = word.lower()
        syllables = len(self.syllable_pattern.findall(word))
        
        # Adjust for common patterns
        if word.endswith('e'):
            syllables -= 1
        if word.endswith('le') and len(word) > 2:
            syllables += 1
        
        return max(1, syllables)
    
    def _extract_topics(
        self,
        sentences: List[str],
        distances: List[float],
        embeddings: torch.Tensor
    ) -> List[str]:
        """Extract main topics (simplified)."""
        
        # Take sentences closest to centroid as topic representatives
        top_indices = np.argsort(distances)[-self.config.MAX_TOPICS:][::-1]
        
        topics = []
        for idx in top_indices:
            # Take first few words as topic
            words = sentences[idx].split()[:5]
            topic = ' '.join(words)
            topics.append(topic)
        
        return topics
    
    def _compute_text_stats(self, text: str) -> Dict[str, Any]:
        """Compute basic text statistics."""
        
        sentences = self._split_sentences(text)
        words = text.split()
        chars = len(text)
        
        return {
            'num_sentences': len(sentences),
            'num_words': len(words),
            'num_chars': chars,
            'avg_word_length': chars / len(words) if words else 0,
            'avg_sentence_length': len(words) / len(sentences) if sentences else 0,
        }
    
    def _get_default_result(self, warnings: List[str] = None) -> SemanticScoreResult:
        """Get default result for empty/invalid text."""
        return SemanticScoreResult(
            overall_score=0.5,
            readability_score=0.5,
            coherence_score=0.5,
            topic_score=0.5,
            info_density_score=0.5,
            sentiment_score=0.5,
            stats=self._compute_text_stats(""),
            warnings=warnings or []
        )


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def compute_semantic_score(text: str) -> float:
    """
    Legacy function for backward compatibility.
    
    Returns overall semantic score.
    """
    scorer = SemanticScorer()
    return scorer.score(text, return_details=False)


# =====================================================
# Enhanced Scoring Functions
# =====================================================

def compute_semantic_score_enhanced(
    text: str,
    return_details: bool = True
) -> Union[float, SemanticScoreResult]:
    """
    Enhanced semantic scoring with detailed metrics.
    """
    scorer = SemanticScorer()
    return scorer.score(text, return_details)


def get_readability_metrics(text: str) -> Dict[str, float]:
    """
    Get detailed readability metrics.
    """
    scorer = SemanticScorer()
    result = scorer.score(text, return_details=True)
    return result.readability_metrics


def analyze_coherence(text: str) -> Dict[str, float]:
    """
    Analyze text coherence.
    """
    scorer = SemanticScorer()
    result = scorer.score(text, return_details=True)
    return result.coherence_metrics


def compare_texts_semantically(
    text1: str,
    text2: str
) -> Dict[str, float]:
    """
    Compare two texts semantically.
    """
    scorer = SemanticScorer()
    
    score1 = scorer.score(text1, return_details=True)
    score2 = scorer.score(text2, return_details=True)
    
    # Compute embedding similarity
    emb1 = encode_text(text1)
    emb2 = encode_text(text2)
    similarity = torch.cosine_similarity(
        emb1.unsqueeze(0),
        emb2.unsqueeze(0)
    ).item()
    
    return {
        'text1_score': score1.overall_score,
        'text2_score': score2.overall_score,
        'similarity': similarity,
        'readability_diff': abs(score1.readability_score - score2.readability_score),
        'coherence_diff': abs(score1.coherence_score - score2.coherence_score)
    }


# =====================================================
# Singleton instance
# =====================================================

_default_scorer: Optional[SemanticScorer] = None


def get_scorer() -> SemanticScorer:
    """Get or create default scorer instance."""
    global _default_scorer
    if _default_scorer is None:
        _default_scorer = SemanticScorer()
    return _default_scorer