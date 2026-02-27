"""
Enhanced Semantic Embedding Model

Responsible for:
- Multiple embedding model support (configurable)
- Batch processing for efficiency
- Caching embeddings to avoid recomputation
- Pooling strategies and normalization options
- Similarity computation
- Model warmup and management
- Memory-efficient processing for long texts
"""

from typing import List, Union, Optional, Dict, Any
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

from app.core.config import settings
from app.core.logger import get_logger, PerformanceLogger
from app.services.cache.embedding_cache import EmbeddingCache


# =====================================================
# Configuration
# =====================================================

@dataclass
class EmbeddingConfig:
    """Configuration for embedding model."""
    
    # Model name or path
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Alternative models:
    # "sentence-transformers/all-mpnet-base-v2" (larger, better)
    # "sentence-transformers/paraphrase-MiniLM-L3-v2" (smaller, faster)
    # "intfloat/e5-small-v2" (better for retrieval)
    
    # Pooling strategy
    pooling: str = "mean"  # 'mean', 'cls', 'max'
    
    # Normalization
    normalize_embeddings: bool = True
    
    # Batch size for encoding
    batch_size: int = 32
    
    # Max sequence length
    max_length: int = 512
    
    # Truncation strategy
    truncation: bool = True
    
    # Cache settings
    use_cache: bool = True
    cache_ttl: int = 86400  # 24 hours
    
    # Device settings
    device: Optional[str] = None


# =====================================================
# Enhanced Embedding Model
# =====================================================

class EmbeddingModel:
    """
    Enhanced embedding model with caching and batch processing.
    """
    
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.logger = get_logger(__name__)
        self.config = config or EmbeddingConfig()
        
        # Set device
        if self.config.device is None:
            self.config.device = settings.DEVICE
        
        # Initialize cache
        self.cache = EmbeddingCache() if self.config.use_cache else None
        
        # Model will be loaded on first use
        self.model = None
        self.model_dim = None
        
        self.logger.info(
            f"EmbeddingModel initialized with config: {self.config.model_name}"
        )
    
    def _load_model(self):
        """Load the embedding model (lazy loading)."""
        if self.model is not None:
            return
        
        with PerformanceLogger(self.logger, "load_embedding_model"):
            self.logger.info(f"Loading embedding model: {self.config.model_name}")
            
            self.model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device
            )
            
            # Get model dimension
            test_embedding = self.model.encode(
                "test",
                convert_to_tensor=True,
                normalize_embeddings=self.config.normalize_embeddings
            )
            self.model_dim = test_embedding.shape[-1]
            
            self.logger.info(
                f"Embedding model loaded. Dimension: {self.model_dim}, "
                f"Device: {self.config.device}"
            )
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        return f"emb:{self.config.model_name}:{text_hash}"
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        show_progress: bool = False,
        return_numpy: bool = False
    ) -> Union[torch.Tensor, np.ndarray, List[Union[torch.Tensor, np.ndarray]]]:
        """
        Encode text(s) to embeddings.
        
        Args:
            texts: Single text string or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            return_numpy: Return numpy array instead of torch tensor
            
        Returns:
            Embedding tensor(s)
        """
        
        # Handle single text
        single_input = isinstance(texts, str)
        if single_input:
            texts = [texts]
        
        # Check cache for each text
        embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        if self.cache:
            for i, text in enumerate(texts):
                cache_key = self._get_cache_key(text)
                cached_emb = self.cache.get(cache_key)
                
                if cached_emb is not None:
                    embeddings.append((i, cached_emb))
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i)
        else:
            uncached_texts = texts
            uncached_indices = list(range(len(texts)))
        
        # Encode uncached texts
        if uncached_texts:
            self._load_model()
            
            batch_size = batch_size or self.config.batch_size
            
            with torch.no_grad():
                encoded = self.model.encode(
                    uncached_texts,
                    batch_size=batch_size,
                    show_progress_bar=show_progress,
                    convert_to_tensor=True,
                    normalize_embeddings=self.config.normalize_embeddings
                )
            
            # Cache results
            if self.cache:
                for text, emb in zip(uncached_texts, encoded):
                    cache_key = self._get_cache_key(text)
                    self.cache.set(cache_key, emb.cpu(), self.config.cache_ttl)
            
            # Combine with cached results
            for i, emb in zip(uncached_indices, encoded):
                embeddings.append((i, emb))
        
        # Sort by original index
        embeddings.sort(key=lambda x: x[0])
        
        # Extract embeddings in original order
        result = [emb for _, emb in embeddings]
        
        # Stack if all are same device
        if all(isinstance(emb, torch.Tensor) for emb in result):
            result = torch.stack(result)
        elif all(isinstance(emb, np.ndarray) for emb in result):
            result = np.stack(result)
        
        # Convert to requested format
        if return_numpy and isinstance(result, torch.Tensor):
            result = result.cpu().numpy()
        elif not return_numpy and isinstance(result, np.ndarray):
            result = torch.from_numpy(result)
        
        # Return single embedding if input was single
        if single_input:
            return result[0]
        
        return result
    
    def encode_queries(
        self,
        queries: Union[str, List[str]],
        **kwargs
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        Encode queries (may use different pooling).
        """
        return self.encode(queries, **kwargs)
    
    def encode_corpus(
        self,
        documents: Union[str, List[str]],
        **kwargs
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        Encode documents (may use different pooling).
        """
        return self.encode(documents, **kwargs)
    
    def similarity(
        self,
        embeddings1: Union[torch.Tensor, np.ndarray],
        embeddings2: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        Compute similarity between embeddings.
        
        Args:
            embeddings1: Shape (n, dim) or (dim,)
            embeddings2: Shape (m, dim) or (dim,)
            
        Returns:
            Similarity matrix or scalar
        """
        
        # Convert to tensors if needed
        if isinstance(embeddings1, np.ndarray):
            embeddings1 = torch.from_numpy(embeddings1)
        if isinstance(embeddings2, np.ndarray):
            embeddings2 = torch.from_numpy(embeddings2)
        
        # Ensure 2D
        if embeddings1.dim() == 1:
            embeddings1 = embeddings1.unsqueeze(0)
        if embeddings2.dim() == 1:
            embeddings2 = embeddings2.unsqueeze(0)
        
        # Normalize if not already
        if self.config.normalize_embeddings:
            embeddings1 = torch.nn.functional.normalize(embeddings1, p=2, dim=1)
            embeddings2 = torch.nn.functional.normalize(embeddings2, p=2, dim=1)
        
        # Compute cosine similarity
        similarity = torch.mm(embeddings1, embeddings2.t())
        
        return similarity
    
    def most_similar(
        self,
        query: str,
        candidates: List[str],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Find most similar texts to query from candidates.
        """
        
        # Encode query and candidates
        query_emb = self.encode(query)
        candidate_embs = self.encode(candidates)
        
        # Compute similarities
        similarities = self.similarity(query_emb, candidate_embs).squeeze()
        
        # Get top k
        if isinstance(similarities, torch.Tensor):
            similarities = similarities.cpu().numpy()
        
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'text': candidates[idx],
                'similarity': float(similarities[idx]),
                'rank': len(results) + 1
            })
        
        return results
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        self._load_model()
        return self.model_dim
    
    def warmup(self):
        """Warm up the model with a dummy encoding."""
        self.logger.info("Warming up embedding model...")
        self.encode("warmup")
        self.logger.info("Warmup complete")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        self._load_model()
        
        return {
            'model_name': self.config.model_name,
            'dimension': self.model_dim,
            'device': self.config.device,
            'normalize': self.config.normalize_embeddings,
            'max_length': self.config.max_length,
            'pooling': self.config.pooling,
        }


# =====================================================
# Multi-Model Support
# =====================================================

class EmbeddingModelRegistry:
    """
    Registry for managing multiple embedding models.
    """
    
    def __init__(self):
        self.models = {}
        self.logger = get_logger(__name__)
    
    def get_model(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        config: Optional[EmbeddingConfig] = None
    ) -> EmbeddingModel:
        """
        Get or create an embedding model.
        """
        if model_name not in self.models:
            if config is None:
                config = EmbeddingConfig(model_name=model_name)
            else:
                config.model_name = model_name
            
            self.models[model_name] = EmbeddingModel(config)
            self.logger.info(f"Registered model: {model_name}")
        
        return self.models[model_name]
    
    def list_models(self) -> List[str]:
        """List all registered models."""
        return list(self.models.keys())
    
    def clear(self):
        """Clear all models."""
        self.models.clear()
        self.logger.info("Cleared all models")


# =====================================================
# Legacy Functions (for backward compatibility)
# =====================================================

_legacy_model = None


def get_embedding_model() -> SentenceTransformer:
    """
    Legacy function for backward compatibility.
    
    Returns raw SentenceTransformer model.
    """
    global _legacy_model
    
    if _legacy_model is None:
        logger = get_logger(__name__)
        logger.info("Loading legacy semantic embedding model...")
        
        _legacy_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device=settings.DEVICE
        )
    
    return _legacy_model


def generate_embedding(text: str) -> torch.Tensor:
    """
    Legacy function for backward compatibility.
    
    Returns torch tensor embedding.
    """
    if not text:
        return torch.zeros(384)
    
    model = get_embedding_model()
    
    embedding = model.encode(
        text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )
    
    return embedding.detach().cpu()


# =====================================================
# Enhanced Embedding Functions
# =====================================================

def encode_text(
    text: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    return_numpy: bool = False
) -> Union[torch.Tensor, np.ndarray]:
    """
    Encode a single text with specified model.
    """
    registry = get_registry()
    model = registry.get_model(model_name)
    return model.encode(text, return_numpy=return_numpy)


def encode_batch(
    texts: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 32,
    return_numpy: bool = False
) -> Union[torch.Tensor, np.ndarray]:
    """
    Encode a batch of texts efficiently.
    """
    registry = get_registry()
    model = registry.get_model(model_name)
    return model.encode(
        texts,
        batch_size=batch_size,
        return_numpy=return_numpy
    )


def compute_text_similarity(
    text1: str,
    text2: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> float:
    """
    Compute similarity between two texts.
    """
    registry = get_registry()
    model = registry.get_model(model_name)
    
    emb1 = model.encode(text1)
    emb2 = model.encode(text2)
    
    similarity = model.similarity(emb1, emb2)
    
    if isinstance(similarity, torch.Tensor):
        similarity = similarity.item()
    
    return float(similarity)


def find_similar_texts(
    query: str,
    candidates: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Find most similar texts to query.
    """
    registry = get_registry()
    model = registry.get_model(model_name)
    
    return model.most_similar(query, candidates, top_k)


# =====================================================
# Utility Functions
# =====================================================

def get_embedding_dimension(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> int:
    """Get embedding dimension for a model."""
    registry = get_registry()
    model = registry.get_model(model_name)
    return model.get_dimension()


def compare_embeddings(
    emb1: Union[torch.Tensor, np.ndarray],
    emb2: Union[torch.Tensor, np.ndarray]
) -> Dict[str, float]:
    """
    Compare two embeddings with multiple metrics.
    """
    
    # Convert to numpy for calculations
    if isinstance(emb1, torch.Tensor):
        emb1 = emb1.cpu().numpy()
    if isinstance(emb2, torch.Tensor):
        emb2 = emb2.cpu().numpy()
    
    # Ensure 1D
    emb1 = emb1.flatten()
    emb2 = emb2.flatten()
    
    # Cosine similarity
    dot_product = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    cosine = dot_product / (norm1 * norm2) if norm1 * norm2 > 0 else 0
    
    # Euclidean distance
    euclidean = np.linalg.norm(emb1 - emb2)
    
    # Manhattan distance
    manhattan = np.sum(np.abs(emb1 - emb2))
    
    # Correlation
    correlation = np.corrcoef(emb1, emb2)[0, 1] if len(emb1) > 1 else 0
    
    return {
        'cosine_similarity': float(cosine),
        'euclidean_distance': float(euclidean),
        'manhattan_distance': float(manhattan),
        'correlation': float(correlation)
    }


# =====================================================
# Singleton instances
# =====================================================

_default_model: Optional[EmbeddingModel] = None
_model_registry: Optional[EmbeddingModelRegistry] = None


def get_model(config: Optional[EmbeddingConfig] = None) -> EmbeddingModel:
    """Get or create default embedding model."""
    global _default_model
    if _default_model is None or config is not None:
        _default_model = EmbeddingModel(config)
    
    # Warm up on first use
    if not hasattr(_default_model, '_warmed_up'):
        _default_model.warmup()
        _default_model._warmed_up = True
    
    return _default_model


def get_registry() -> EmbeddingModelRegistry:
    """Get or create model registry."""
    global _model_registry
    if _model_registry is None:
        _model_registry = EmbeddingModelRegistry()
    return _model_registry


# =====================================================
# Cleanup
# =====================================================

async def cleanup():
    """Clean up embedding models."""
    global _default_model, _model_registry
    
    _default_model = None
    
    if _model_registry:
        _model_registry.clear()
        _model_registry = None
    
    get_logger(__name__).info("Embedding models cleaned up")