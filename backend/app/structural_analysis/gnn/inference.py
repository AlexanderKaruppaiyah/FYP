"""
Enhanced GNN Inference Module

Responsible for:
- Loading and managing trained GNN models
- Running inference on single or batched graphs
- Returning structural scores + embeddings
- Caching inference results
- Handling edge cases and errors gracefully
- Providing confidence estimates
"""

import torch
import numpy as np
from torch_geometric.data import Data, Batch
from typing import Union, List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import time
import hashlib
import pickle

from app.core.logger import get_logger, PerformanceLogger
from app.core.config import settings
from app.services.structural_analysis.gnn.model import (
    load_gnn_model, 
    create_model_for_inference,
    UXGraphNetEnhanced,
    UXGraphEnsemble
)
from app.services.cache.inference_cache import InferenceCache


# =====================================================
# Data Classes
# =====================================================

@dataclass
class GNNInferenceResult:
    """Result of GNN inference."""
    
    structural_score: float
    embedding: np.ndarray
    confidence: float
    model_version: str
    processing_time_ms: float
    graph_stats: Dict[str, Any]
    cached: bool = False
    warnings: List[str] = None


@dataclass
class GNNInferenceConfig:
    """Configuration for GNN inference."""
    
    model_type: str = "enhanced"  # "enhanced", "legacy", or "ensemble"
    use_cache: bool = True
    cache_ttl: int = 3600  # 1 hour
    return_embeddings: bool = True
    return_attention: bool = False
    return_node_importance: bool = False
    batch_size: int = 32
    confidence_threshold: float = 0.0
    device: str = None


# =====================================================
# Enhanced GNN Inference
# =====================================================

class GNNInferenceEngine:
    """Main class for GNN inference with caching and batching."""
    
    def __init__(self, config: Optional[GNNInferenceConfig] = None):
        self.logger = get_logger(__name__)
        self.config = config or GNNInferenceConfig()
        
        # Set device
        if self.config.device is None:
            self.config.device = settings.DEVICE
        
        # Initialize cache
        self.cache = InferenceCache() if self.config.use_cache else None
        
        # Model will be loaded on first use
        self.model = None
        self.model_version = self._get_model_version()
        
        self.logger.info(
            f"GNNInferenceEngine initialized (device: {self.config.device}, "
            f"model_type: {self.config.model_type})"
        )
    
    def _get_model_version(self) -> str:
        """Get model version identifier."""
        model_path = settings.MODEL_DIR / "gnn" / "gnn_model.pt"
        if model_path.exists():
            # Use file modification time as version
            mtime = model_path.stat().st_mtime
            return f"gnn_v{int(mtime)}"
        return "gnv_v0"
    
    def _load_model(self):
        """Load the model (lazy loading)."""
        if self.model is not None:
            return
        
        with PerformanceLogger(self.logger, "load_model"):
            if self.config.model_type == "ensemble":
                # Load ensemble model
                self.model = UXGraphEnsemble(
                    input_dim=self._get_input_dim(),
                    num_models=5
                )
                # Load individual models
                model_paths = []
                for i in range(5):
                    path = settings.MODEL_DIR / "gnn" / f"gnn_model_{i}.pt"
                    if path.exists():
                        model_paths.append(path)
                
                if model_paths:
                    self.model.load_models(model_paths)
                
            else:
                # Load single model
                self.model = load_gnn_model(
                    input_dim=self._get_input_dim(),
                    model_type=self.config.model_type,
                    device=self.config.device
                )
            
            self.logger.info(f"Model loaded successfully (version: {self.model_version})")
    
    def _get_input_dim(self) -> int:
        """Get input dimension from a sample graph."""
        # This would need to be configured or passed in
        # For now, return a default
        return 128  # TODO: Make configurable
    
    def _get_cache_key(self, graph: Data) -> str:
        """Generate cache key for a graph."""
        # Create a hash based on graph structure and features
        graph_hash = hashlib.md5()
        
        # Hash node features
        if graph.x is not None:
            graph_hash.update(graph.x.numpy().tobytes())
        
        # Hash edge indices
        if graph.edge_index is not None:
            graph_hash.update(graph.edge_index.numpy().tobytes())
        
        # Add model version
        graph_hash.update(self.model_version.encode())
        
        return graph_hash.hexdigest()
    
    def run(
        self,
        graph: Union[Data, List[Data]],
        return_embeddings: bool = None,
        return_attention: bool = None,
        return_node_importance: bool = None
    ) -> Union[GNNInferenceResult, List[GNNInferenceResult]]:
        """
        Run inference on single graph or batch of graphs.
        
        Args:
            graph: Single PyG Data object or list of Data objects
            return_embeddings: Override config for this call
            return_attention: Override config for this call
            return_node_importance: Override config for this call
            
        Returns:
            Single result or list of results
        """
        
        # Handle batch
        if isinstance(graph, list):
            return self._run_batch(
                graph,
                return_embeddings,
                return_attention,
                return_node_importance
            )
        
        return self._run_single(
            graph,
            return_embeddings,
            return_attention,
            return_node_importance
        )
    
    def _run_single(
        self,
        graph: Data,
        return_embeddings: Optional[bool],
        return_attention: Optional[bool],
        return_node_importance: Optional[bool]
    ) -> GNNInferenceResult:
        """Run inference on a single graph."""
        
        start_time = time.time()
        warnings = []
        
        # Check for empty graph
        if graph.x is None or graph.x.shape[0] == 0:
            warnings.append("Empty graph detected")
            return GNNInferenceResult(
                structural_score=0.5,
                embedding=np.zeros(64),
                confidence=0.0,
                model_version=self.model_version,
                processing_time_ms=(time.time() - start_time) * 1000,
                graph_stats={'num_nodes': 0},
                cached=False,
                warnings=warnings
            )
        
        # Check cache
        cache_key = self._get_cache_key(graph)
        if self.cache:
            cached_result = self.cache.get(cache_key)
            if cached_result:
                self.logger.debug(f"Cache hit for graph")
                cached_result.cached = True
                return cached_result
        
        # Load model if needed
        self._load_model()
        
        # Move graph to device
        graph = graph.to(self.config.device)
        
        # Set return flags
        ret_emb = return_embeddings if return_embeddings is not None else self.config.return_embeddings
        ret_attn = return_attention if return_attention is not None else self.config.return_attention
        ret_imp = return_node_importance if return_node_importance is not None else self.config.return_node_importance
        
        # Run inference
        with torch.no_grad(), PerformanceLogger(self.logger, "gnn_inference_single"):
            try:
                if isinstance(self.model, UXGraphNetEnhanced):
                    result = self.model(
                        graph,
                        return_embeddings=ret_emb,
                        return_attention=ret_attn,
                        return_node_importance=ret_imp
                    )
                    
                    score = result['score'].item()
                    embedding = result['embedding'].cpu().numpy() if ret_emb and result['embedding'] is not None else None
                    confidence = 1.0 - result.get('uncertainty', torch.tensor(0.0)).item()
                    
                elif isinstance(self.model, UXGraphEnsemble):
                    result = self.model(graph)
                    score = result['score'].item()
                    embedding = result['embedding'].cpu().numpy() if ret_emb else None
                    confidence = 1.0 - result['score_std'].item()  # Use std as inverse confidence
                    
                else:  # Legacy model
                    score_tensor, embedding_tensor = self.model(graph)
                    score = score_tensor.item()
                    embedding = embedding_tensor.cpu().numpy() if ret_emb else None
                    confidence = 1.0  # Default confidence
                
                # Collect graph stats
                graph_stats = {
                    'num_nodes': graph.num_nodes,
                    'num_edges': graph.edge_index.shape[1] if hasattr(graph, 'edge_index') else 0,
                }
                
                # Create result
                result_obj = GNNInferenceResult(
                    structural_score=float(score),
                    embedding=embedding,
                    confidence=float(confidence),
                    model_version=self.model_version,
                    processing_time_ms=(time.time() - start_time) * 1000,
                    graph_stats=graph_stats,
                    cached=False,
                    warnings=warnings
                )
                
                # Cache result
                if self.cache and confidence > self.config.confidence_threshold:
                    self.cache.set(cache_key, result_obj, self.config.cache_ttl)
                
                self.logger.info(
                    f"GNN inference complete: score={score:.4f}, "
                    f"confidence={confidence:.4f}, nodes={graph.num_nodes}"
                )
                
                return result_obj
                
            except Exception as e:
                self.logger.error(f"GNN inference failed: {str(e)}", exc_info=True)
                warnings.append(f"Inference error: {str(e)}")
                
                return GNNInferenceResult(
                    structural_score=0.5,
                    embedding=np.zeros(64) if ret_emb else None,
                    confidence=0.0,
                    model_version=self.model_version,
                    processing_time_ms=(time.time() - start_time) * 1000,
                    graph_stats={'num_nodes': graph.num_nodes if hasattr(graph, 'num_nodes') else 0},
                    cached=False,
                    warnings=warnings
                )
    
    def _run_batch(
        self,
        graphs: List[Data],
        return_embeddings: Optional[bool],
        return_attention: Optional[bool],
        return_node_importance: Optional[bool]
    ) -> List[GNNInferenceResult]:
        """Run inference on a batch of graphs."""
        
        start_time = time.time()
        
        # Load model if needed
        self._load_model()
        
        # Process in batches
        results = []
        num_batches = (len(graphs) + self.config.batch_size - 1) // self.config.batch_size
        
        for i in range(num_batches):
            batch_start = i * self.config.batch_size
            batch_end = min((i + 1) * self.config.batch_size, len(graphs))
            batch_graphs = graphs[batch_start:batch_end]
            
            self.logger.debug(f"Processing batch {i+1}/{num_batches}")
            
            # Create batch
            batch = Batch.from_data_list(batch_graphs)
            batch = batch.to(self.config.device)
            
            # Set return flags
            ret_emb = return_embeddings if return_embeddings is not None else self.config.return_embeddings
            
            # Run inference
            with torch.no_grad():
                if isinstance(self.model, UXGraphNetEnhanced):
                    result = self.model(batch, return_embeddings=ret_emb)
                    
                    # Split batch results
                    scores = result['score']
                    if ret_emb:
                        embeddings = result['embedding']
                        
                        # Split by graph
                        for j, score in enumerate(scores):
                            results.append(GNNInferenceResult(
                                structural_score=score.item(),
                                embedding=embeddings[j].cpu().numpy() if embeddings is not None else None,
                                confidence=1.0,
                                model_version=self.model_version,
                                processing_time_ms=(time.time() - start_time) * 1000 / len(graphs),
                                graph_stats={'num_nodes': batch_graphs[j].num_nodes},
                                cached=False
                            ))
                    else:
                        for j, score in enumerate(scores):
                            results.append(GNNInferenceResult(
                                structural_score=score.item(),
                                embedding=None,
                                confidence=1.0,
                                model_version=self.model_version,
                                processing_time_ms=(time.time() - start_time) * 1000 / len(graphs),
                                graph_stats={'num_nodes': batch_graphs[j].num_nodes},
                                cached=False
                            ))
                
                else:  # Legacy or ensemble
                    # Process individually
                    for graph in batch_graphs:
                        results.append(self._run_single(
                            graph,
                            return_embeddings,
                            return_attention,
                            return_node_importance
                        ))
        
        return results
    
    def get_embedding(self, graph: Data) -> np.ndarray:
        """Convenience method to get only embedding."""
        result = self.run(graph, return_embeddings=True, return_attention=False)
        return result.embedding
    
    def get_score(self, graph: Data) -> float:
        """Convenience method to get only score."""
        result = self.run(graph, return_embeddings=False, return_attention=False)
        return result.structural_score
    
    def warmup(self):
        """Warm up the model with a dummy inference."""
        self.logger.info("Warming up GNN model...")
        
        # Create dummy graph
        dummy_x = torch.randn(10, 128)
        dummy_edge_index = torch.randint(0, 10, (2, 20))
        dummy_graph = Data(x=dummy_x, edge_index=dummy_edge_index)
        
        # Run inference
        self.run(dummy_graph)
        
        self.logger.info("Warmup complete")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self.model is None:
            return {'status': 'not_loaded'}
        
        info = {
            'model_type': self.config.model_type,
            'model_version': self.model_version,
            'device': self.config.device,
        }
        
        if hasattr(self.model, 'config'):
            info['config'] = self.model.config
        
        if hasattr(self.model, 'num_models'):
            info['num_models'] = self.model.num_models
        
        return info


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def run_gnn_inference(
    graph: Data,
    return_embedding: bool = True
) -> Tuple[float, torch.Tensor]:
    """
    Legacy function for backward compatibility.
    
    Returns:
        Tuple of (score, embedding)
    """
    engine = GNNInferenceEngine(config=GNNInferenceConfig(model_type="legacy"))
    result = engine.run(graph, return_embeddings=return_embedding)
    
    if return_embedding:
        embedding = torch.from_numpy(result.embedding) if result.embedding is not None else torch.zeros(64)
    else:
        embedding = torch.zeros(64)
    
    return result.structural_score, embedding


# =====================================================
# Enhanced Inference Functions
# =====================================================

def run_gnn_inference_enhanced(
    graph: Data,
    config: Optional[GNNInferenceConfig] = None
) -> GNNInferenceResult:
    """
    Enhanced inference with full result object.
    """
    engine = GNNInferenceEngine(config)
    return engine.run(graph)


def run_batch_inference(
    graphs: List[Data],
    config: Optional[GNNInferenceConfig] = None
) -> List[GNNInferenceResult]:
    """
    Run inference on multiple graphs.
    """
    engine = GNNInferenceEngine(config)
    return engine.run(graphs)


def get_graph_embedding(
    graph: Data,
    config: Optional[GNNInferenceConfig] = None
) -> np.ndarray:
    """
    Convenience function to get only the embedding.
    """
    engine = GNNInferenceEngine(config)
    return engine.get_embedding(graph)


def get_structural_score(
    graph: Data,
    config: Optional[GNNInferenceConfig] = None
) -> float:
    """
    Convenience function to get only the score.
    """
    engine = GNNInferenceEngine(config)
    return engine.get_score(graph)


# =====================================================
# Analysis Functions
# =====================================================

def analyze_inference_results(
    results: List[GNNInferenceResult]
) -> Dict[str, Any]:
    """
    Analyze a set of inference results.
    """
    
    if not results:
        return {}
    
    scores = [r.structural_score for r in results]
    confidences = [r.confidence for r in results]
    times = [r.processing_time_ms for r in results]
    
    analysis = {
        'num_samples': len(results),
        'score_stats': {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores),
            'median': np.median(scores),
        },
        'confidence_stats': {
            'mean': np.mean(confidences),
            'std': np.std(confidences),
            'min': np.min(confidences),
            'max': np.max(confidences),
        },
        'timing_stats': {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'total_ms': np.sum(times),
        },
        'cached_count': sum(1 for r in results if r.cached),
        'warning_count': sum(1 for r in results if r.warnings),
    }
    
    return analysis


def compare_embeddings(
    embedding1: np.ndarray,
    embedding2: np.ndarray
) -> Dict[str, float]:
    """
    Compare two embeddings and return similarity metrics.
    """
    
    # Cosine similarity
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    cosine_sim = dot_product / (norm1 * norm2) if norm1 * norm2 > 0 else 0
    
    # Euclidean distance
    euclidean_dist = np.linalg.norm(embedding1 - embedding2)
    
    # Correlation
    correlation = np.corrcoef(embedding1, embedding2)[0, 1] if len(embedding1) > 1 else 0
    
    return {
        'cosine_similarity': float(cosine_sim),
        'euclidean_distance': float(euclidean_dist),
        'correlation': float(correlation)
    }


# =====================================================
# Singleton instance
# =====================================================

_default_engine: Optional[GNNInferenceEngine] = None


def get_engine(config: Optional[GNNInferenceConfig] = None) -> GNNInferenceEngine:
    """Get or create default inference engine."""
    global _default_engine
    if _default_engine is None or config is not None:
        _default_engine = GNNInferenceEngine(config)
    
    # Warm up on first use
    if not hasattr(_default_engine, '_warmed_up'):
        _default_engine.warmup()
        _default_engine._warmed_up = True
    
    return _default_engine


# =====================================================
# Cleanup
# =====================================================

async def cleanup():
    """Clean up inference engine resources."""
    global _default_engine
    if _default_engine is not None:
        # Clear cache
        if _default_engine.cache:
            await _default_engine.cache.clear()
        _default_engine = None
        get_logger(__name__).info("GNN inference engine cleaned up")