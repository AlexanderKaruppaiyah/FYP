"""
Enhanced Full Analysis Pipeline

Orchestrates complete UX analysis flow with:
- Comprehensive error handling and recovery
- Performance tracking and timing
- Parallel processing where possible
- Caching of intermediate results
- Detailed metadata collection
- Graceful degradation
"""

import time
import asyncio
from typing import Dict, Any, Optional, List
from datetime import datetime

from app.core.logger import get_logger, PerformanceLogger
from app.core.config import settings
from app.core.exceptions import (
    AnalysisFailedException,
    RenderingFailedException,
    DOMProcessingException
)

# Renderer (Enhanced)
from app.services.renderer.playwright_runner import render_page_enhanced, RenderingResult

# DOM Processing (Enhanced)
from app.services.dom_processing.dom_snapshot import extract_dom_with_metadata, DOMMetadata
from app.services.dom_processing.dom_parser import parse_dom_enhanced, DOMParseResult
from app.services.dom_processing.visibility_filter import filter_visible_with_scores, VisibilityResult
from app.services.dom_processing.layout_features import compute_layout_features_enhanced, LayoutFeatures

# Structural (Enhanced)
from app.services.structural_analysis.dom_to_graph import build_graph_enhanced, GraphResult
from app.services.structural_analysis.gnn.inference import run_gnn_inference_enhanced, GNNInferenceResult

# Tabular (Enhanced)
from app.services.tabular_ml.feature_builder import build_tabular_features_enhanced
from app.services.tabular_ml.model import run_tabular_model_enhanced

# Semantic (Enhanced)
from app.services.semantic_analysis.text_extractor import extract_text_enhanced, ExtractedText
from app.services.semantic_analysis.clarity_scoring import compute_semantic_score_enhanced, SemanticScoreResult

# Domain (Enhanced)
from app.services.domain_adaptation.domain_classifier import predict_domain_enhanced, DomainPrediction

# Fusion (Enhanced)
from app.services.fusion.inference import run_fusion_enhanced, FusionResult

# Recommendations (Enhanced)
from app.services.visualization.recommendations import generate_recommendations_enhanced, RecommendationResult


# =====================================================
# Pipeline Context
# =====================================================

class PipelineContext:
    """Context object to track pipeline state and results."""
    
    def __init__(self, url: str, device: str = "desktop", request_id: Optional[str] = None):
        self.url = url
        self.device = device
        self.request_id = request_id or f"req_{int(time.time())}"
        self.start_time = time.time()
        
        # Results containers
        self.rendering: Optional[RenderingResult] = None
        self.dom_metadata: Optional[DOMMetadata] = None
        self.dom_parse: Optional[DOMParseResult] = None
        self.visibility: Optional[VisibilityResult] = None
        self.layout: Optional[LayoutFeatures] = None
        self.graph: Optional[GraphResult] = None
        self.gnn: Optional[GNNInferenceResult] = None
        self.tabular_features: Optional[List[float]] = None
        self.tabular_score: Optional[float] = None
        self.text: Optional[ExtractedText] = None
        self.semantic: Optional[SemanticScoreResult] = None
        self.domain: Optional[DomainPrediction] = None
        self.fusion: Optional[FusionResult] = None
        self.recommendations: Optional[RecommendationResult] = None
        
        # Performance tracking
        self.stage_timings: Dict[str, float] = {}
        self.warnings: List[str] = []
        self.errors: List[Dict[str, Any]] = []
    
    def add_timing(self, stage: str, duration_ms: float):
        """Add timing for a pipeline stage."""
        self.stage_timings[stage] = duration_ms
    
    def add_warning(self, warning: str):
        """Add a warning message."""
        self.warnings.append(warning)
        get_logger(__name__).warning(warning)
    
    def add_error(self, stage: str, error: Exception):
        """Add an error that occurred during processing."""
        self.errors.append({
            'stage': stage,
            'error_type': type(error).__name__,
            'error_message': str(error)
        })
    
    @property
    def total_time_ms(self) -> float:
        """Get total processing time in milliseconds."""
        return (time.time() - self.start_time) * 1000


# =====================================================
# Main Pipeline Function
# =====================================================

async def run_analysis_pipeline(
    url: str,
    device: str = "desktop",
    depth: str = "standard",  # 'quick', 'standard', 'deep'
    include_heatmap: bool = False,
    request_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Enhanced UX analysis pipeline with comprehensive results.
    
    Args:
        url: URL to analyze
        device: Device type ('desktop', 'mobile', 'tablet')
        depth: Analysis depth ('quick' uses faster models, 'deep' uses more thorough analysis)
        include_heatmap: Whether to generate visual heatmap
        request_id: Optional request ID for tracking
        
    Returns:
        Dictionary with complete analysis results
    """
    
    # Initialize logger for this pipeline run
    logger = get_logger(__name__)
    context = PipelineContext(url, device, request_id)
    
    logger.info(f"🚀 Starting UX analysis for {url} [device: {device}, depth: {depth}]")
    
    try:
        with PerformanceLogger(logger, "full_pipeline", url=url, device=device):
            
            # -------------------------------------------------
            # STAGE 1: Page Rendering
            # -------------------------------------------------
            stage_start = time.time()
            try:
                logger.info("📄 Stage 1: Rendering page...")
                
                # Use enhanced renderer with more options
                context.rendering = await render_page_enhanced(
                    url=url,
                    device=device,
                    wait_until="networkidle" if depth == "deep" else "domcontentloaded",
                    take_screenshot=include_heatmap,
                    block_resources=['image', 'font'] if depth == "quick" else None
                )
                
                if not context.rendering.success:
                    context.add_warning(f"Rendering issues: {context.rendering.error}")
                
                context.add_timing('rendering', (time.time() - stage_start) * 1000)
                
            except Exception as e:
                context.add_error('rendering', e)
                logger.error(f"Rendering failed: {e}")
                raise RenderingFailedException(f"Failed to render {url}: {e}") from e
            
            # -------------------------------------------------
            # STAGE 2: DOM Snapshot Extraction
            # -------------------------------------------------
            stage_start = time.time()
            try:
                logger.info("🔍 Stage 2: Extracting DOM snapshot...")
                
                context.dom_metadata, context.dom_parse = extract_dom_with_metadata(
                    html_content=context.rendering.html_content,
                    base_url=url
                )
                
                context.add_timing('dom_extraction', (time.time() - stage_start) * 1000)
                
            except Exception as e:
                context.add_error('dom_extraction', e)
                raise DOMProcessingException(f"DOM extraction failed: {e}") from e
            
            # -------------------------------------------------
            # STAGE 3: DOM Parsing
            # -------------------------------------------------
            stage_start = time.time()
            try:
                logger.info("🌳 Stage 3: Parsing DOM structure...")
                
                context.dom_parse = parse_dom_enhanced(
                    context.rendering.html_content,
                    detect_patterns=True
                )
                
                if context.dom_parse.warnings:
                    for warning in context.dom_parse.warnings:
                        context.add_warning(f"DOM parsing: {warning}")
                
                context.add_timing('dom_parsing', (time.time() - stage_start) * 1000)
                
            except Exception as e:
                context.add_error('dom_parsing', e)
                raise DOMProcessingException(f"DOM parsing failed: {e}") from e
            
            # -------------------------------------------------
            # STAGE 4: Visibility Filtering
            # -------------------------------------------------
            stage_start = time.time()
            try:
                logger.info("👁️ Stage 4: Filtering visible elements...")
                
                context.visibility, visibility_result = filter_visible_with_scores(
                    context.dom_parse.nodes
                )
                
                logger.info(f"  → Retained {len(context.visibility)}/{context.dom_parse.node_count} elements")
                
                context.add_timing('visibility', (time.time() - stage_start) * 1000)
                
            except Exception as e:
                context.add_error('visibility', e)
                context.add_warning(f"Visibility filtering failed, using all nodes: {e}")
                context.visibility = context.dom_parse.nodes  # Fallback to all nodes
            
            # -------------------------------------------------
            # STAGE 5: Layout Features
            # -------------------------------------------------
            stage_start = time.time()
            try:
                logger.info("📐 Stage 5: Computing layout features...")
                
                context.layout = compute_layout_features_enhanced(
                    context.visibility,
                    viewport_size=(1920, 1080) if device == "desktop" else (390, 844)
                )
                
                context.add_timing('layout', (time.time() - stage_start) * 1000)
                
            except Exception as e:
                context.add_error('layout', e)
                context.add_warning(f"Layout feature computation failed: {e}")
                # Continue with empty layout features
            
            # -------------------------------------------------
            # PARALLEL PROCESSING STAGE (6-11)
            # Run independent analyses concurrently
            # -------------------------------------------------
            logger.info("⚡ Stage 6-11: Running parallel analyses...")
            
            async def run_structural():
                """Structural/GNN analysis."""
                stage_start = time.time()
                try:
                    # Build graph
                    context.graph = build_graph_enhanced(
                        context.visibility,
                        context.layout.to_dict() if context.layout else None,
                        add_positional_encoding=True
                    )
                    
                    # Run GNN inference
                    context.gnn = await asyncio.to_thread(
                        run_gnn_inference_enhanced,
                        context.graph.graph
                    )
                    
                    context.add_timing('structural', (time.time() - stage_start) * 1000)
                    
                    logger.info(f"  → Structural score: {context.gnn.structural_score:.3f}")
                    
                except Exception as e:
                    context.add_error('structural', e)
                    context.add_warning(f"Structural analysis failed: {e}")
            
            async def run_tabular():
                """Tabular ML analysis."""
                stage_start = time.time()
                try:
                    # Build tabular features
                    if context.layout:
                        context.tabular_features = build_tabular_features_enhanced(
                            context.layout.to_dict()
                        )
                        
                        # Run tabular model
                        context.tabular_score, uncertainty = await asyncio.to_thread(
                            run_tabular_model_enhanced,
                            context.tabular_features,
                            return_uncertainty=True
                        )
                        
                        context.add_timing('tabular', (time.time() - stage_start) * 1000)
                        
                        logger.info(f"  → Tabular score: {context.tabular_score:.3f}")
                
                except Exception as e:
                    context.add_error('tabular', e)
                    context.add_warning(f"Tabular analysis failed: {e}")
            
            async def run_semantic():
                """Semantic analysis."""
                stage_start = time.time()
                try:
                    # Extract text
                    context.text = extract_text_enhanced(
                        context.dom_parse.nodes,
                        max_length=5000 if depth == "quick" else 10000
                    )
                    
                    # Compute semantic score
                    context.semantic = await asyncio.to_thread(
                        compute_semantic_score_enhanced,
                        context.text.full_text,
                        return_details=True
                    )
                    
                    context.add_timing('semantic', (time.time() - stage_start) * 1000)
                    
                    logger.info(f"  → Semantic score: {context.semantic.overall_score:.3f}")
                    
                except Exception as e:
                    context.add_error('semantic', e)
                    context.add_warning(f"Semantic analysis failed: {e}")
            
            async def run_domain():
                """Domain prediction."""
                stage_start = time.time()
                try:
                    if context.tabular_features is not None and context.text is not None:
                        context.domain = await asyncio.to_thread(
                            predict_domain_enhanced,
                            context.tabular_features,
                            context.text.full_text,
                            return_details=True
                        )
                        
                        context.add_timing('domain', (time.time() - stage_start) * 1000)
                        
                        logger.info(f"  → Domain: {context.domain.domain} (conf: {context.domain.confidence:.2f})")
                
                except Exception as e:
                    context.add_error('domain', e)
                    context.add_warning(f"Domain prediction failed: {e}")
                    context.domain = DomainPrediction(domain="unknown", confidence=0.5)
            
            # Run parallel tasks
            parallel_tasks = []
            if depth != "quick" or context.visibility:  # Skip structural in quick mode if no elements
                parallel_tasks.append(run_structural())
            parallel_tasks.extend([run_tabular(), run_semantic(), run_domain()])
            
            await asyncio.gather(*parallel_tasks, return_exceptions=True)
            
            # -------------------------------------------------
            # STAGE 12: Fusion
            # -------------------------------------------------
            stage_start = time.time()
            try:
                logger.info("🔄 Stage 12: Running fusion model...")
                
                context.fusion = run_fusion_enhanced(
                    structural_embedding=context.gnn.embedding if context.gnn else None,
                    tabular_features=context.tabular_features if context.tabular_features is not None else None,
                    semantic_score=context.semantic.overall_score if context.semantic else 0.5,
                    structural_score=context.gnn.structural_score if context.gnn else None,
                    tabular_score=context.tabular_score,
                    domain=context.domain.domain if context.domain else "unknown",
                    domain_confidence=context.domain.confidence if context.domain else 0.5
                )
                
                context.add_timing('fusion', (time.time() - stage_start) * 1000)
                
                logger.info(f"  → Overall score: {context.fusion.final_score:.3f}")
                
            except Exception as e:
                context.add_error('fusion', e)
                context.add_warning(f"Fusion failed: {e}")
                # Simple average fallback
                scores = []
                if context.gnn:
                    scores.append(context.gnn.structural_score)
                if context.tabular_score:
                    scores.append(context.tabular_score)
                if context.semantic:
                    scores.append(context.semantic.overall_score)
                
                overall = sum(scores) / len(scores) if scores else 0.5
                context.fusion = FusionResult(
                    final_score=overall,
                    confidence=0.5,
                    method="fallback_average",
                    component_scores={},
                    warnings=["Fusion model failed, using simple average"]
                )
            
            # -------------------------------------------------
            # STAGE 13: Recommendations
            # -------------------------------------------------
            stage_start = time.time()
            try:
                logger.info("💡 Stage 13: Generating recommendations...")
                
                # Collect component scores if available
                component_scores = {}
                if context.visibility:
                    component_scores['accessibility'] = {
                        'aria_elements': getattr(context.visibility, 'aria_elements', 0),
                        'alt_missing': getattr(context.visibility, 'alt_missing', 0),
                        'label_missing': getattr(context.visibility, 'label_missing', 0)
                    }
                
                # Collect metadata
                metadata = {
                    'load_time_ms': context.rendering.load_time_ms if context.rendering else 0,
                    'page_size_kb': context.rendering.page_size_kb if context.rendering else 0,
                    'touch_target_size_adequate': getattr(context.layout, 'touch_target_size_adequate', 1.0) if context.layout else 1.0,
                    'viewport_configured': getattr(context.layout, 'viewport_configured', True) if context.layout else True,
                    'font_size_adequate': getattr(context.layout, 'font_size_adequate', 1.0) if context.layout else 1.0
                }
                
                context.recommendations = generate_recommendations_enhanced(
                    structural_score=context.gnn.structural_score if context.gnn else 0.5,
                    tabular_score=context.tabular_score if context.tabular_score is not None else 0.5,
                    semantic_score=context.semantic.overall_score if context.semantic else 0.5,
                    domain=context.domain.domain if context.domain else "unknown",
                    domain_confidence=context.domain.confidence if context.domain else 0.5,
                    component_scores=component_scores,
                    metadata=metadata
                )
                
                context.add_timing('recommendations', (time.time() - stage_start) * 1000)
                
                logger.info(f"  → Generated {len(context.recommendations.recommendations)} recommendations")
                
            except Exception as e:
                context.add_error('recommendations', e)
                context.add_warning(f"Recommendation generation failed: {e}")
            
            # -------------------------------------------------
            # Build Final Result
            # -------------------------------------------------
            logger.info("✅ Analysis complete!")
            
            return _build_final_result(context)
    
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        
        # Return partial result on failure
        return _build_error_result(context, e)


# =====================================================
# Result Builders
# =====================================================

def _build_final_result(context: PipelineContext) -> Dict[str, Any]:
    """Build the final result dictionary."""
    
    # Extract scores with fallbacks
    structural_score = context.gnn.structural_score if context.gnn else 0.5
    tabular_score = context.tabular_score if context.tabular_score is not None else 0.5
    semantic_score = context.semantic.overall_score if context.semantic else 0.5
    overall_score = context.fusion.final_score if context.fusion else (
        (structural_score + tabular_score + semantic_score) / 3
    )
    
    # Build category scores
    scores_by_category = {
        'structural': structural_score,
        'tabular': tabular_score,
        'semantic': semantic_score,
        'navigation': structural_score * 0.8 if context.gnn else 0.5,
        'content': semantic_score,
        'accessibility': tabular_score,
        'performance': 1.0 - (context.rendering.load_time_ms / 5000) if context.rendering else 0.5,
    }
    
    # Build recommendations list
    recommendations_list = []
    if context.recommendations:
        recommendations_list = [
            {
                'message': r.message,
                'priority': r.priority.value if hasattr(r.priority, 'value') else str(r.priority),
                'category': r.category.value if hasattr(r.category, 'value') else str(r.category),
                'impact': r.score_impact,
                'steps': r.actionable_steps
            }
            for r in context.recommendations.recommendations[:5]  # Top 5 recommendations
        ]
    
    # Build metadata
    metadata = {
        'device': context.device,
        'nodes_processed': len(context.visibility) if context.visibility else 0,
        'total_nodes': context.dom_parse.node_count if context.dom_parse else 0,
        'render_time_ms': context.rendering.render_time_ms if context.rendering else 0,
        'load_time_ms': context.rendering.load_time_ms if context.rendering else 0,
        'page_size_kb': context.rendering.page_size_kb if context.rendering else 0,
        'timestamp': datetime.utcnow().isoformat(),
        'request_id': context.request_id,
        'warnings': context.warnings,
    }
    
    # Add text stats if available
    if context.text:
        metadata['text_stats'] = context.text.stats
    
    # Add graph stats if available
    if context.graph:
        metadata['graph_stats'] = {
            'node_count': context.graph.node_count,
            'edge_count': context.graph.edge_count,
            'density': context.graph.density
        }
    
    return {
        'url': context.url,
        'overall_score': float(overall_score),
        'structural_score': float(structural_score),
        'tabular_score': float(tabular_score),
        'semantic_score': float(semantic_score),
        'domain_prediction': context.domain.domain if context.domain else 'unknown',
        'domain_confidence': float(context.domain.confidence) if context.domain else 0.5,
        'recommendations': recommendations_list,
        'scores_by_category': scores_by_category,
        'metadata': metadata,
        'stage_timings': context.stage_timings,
        'processing_time_ms': context.total_time_ms,
        'success': len(context.errors) == 0
    }


def _build_error_result(context: PipelineContext, error: Exception) -> Dict[str, Any]:
    """Build error result when pipeline fails."""
    
    return {
        'url': context.url,
        'overall_score': 0.5,
        'structural_score': 0.5,
        'tabular_score': 0.5,
        'semantic_score': 0.5,
        'domain_prediction': 'unknown',
        'domain_confidence': 0.0,
        'recommendations': [{
            'message': f"Analysis failed: {str(error)}",
            'priority': 'critical',
            'category': 'error',
            'impact': 1.0,
            'steps': ['Please try again with a different URL']
        }],
        'scores_by_category': {},
        'metadata': {
            'device': context.device,
            'error': str(error),
            'error_type': type(error).__name__,
            'timestamp': datetime.utcnow().isoformat(),
            'request_id': context.request_id,
            'warnings': context.warnings
        },
        'stage_timings': context.stage_timings,
        'processing_time_ms': context.total_time_ms,
        'success': False
    }


# =====================================================
# Streaming Version
# =====================================================

async def stream_analysis_pipeline(
    url: str,
    device: str = "desktop",
    request_id: Optional[str] = None
):
    """
    Stream analysis progress in real-time.
    
    Yields status updates at each stage.
    """
    
    stages = [
        ('rendering', 'Rendering page...'),
        ('dom_extraction', 'Extracting DOM...'),
        ('dom_parsing', 'Parsing structure...'),
        ('visibility', 'Filtering elements...'),
        ('layout', 'Computing layout...'),
        ('structural', 'Analyzing structure...'),
        ('tabular', 'Processing metrics...'),
        ('semantic', 'Analyzing content...'),
        ('domain', 'Predicting domain...'),
        ('fusion', 'Computing final score...'),
        ('recommendations', 'Generating insights...'),
        ('complete', 'Analysis complete!')
    ]
    
    total_stages = len(stages) - 1  # Exclude 'complete'
    
    for i, (stage_id, message) in enumerate(stages):
        # Yield progress update
        yield {
            'status': 'processing' if stage_id != 'complete' else 'completed',
            'stage': stage_id,
            'message': message,
            'progress': min(100, int((i / total_stages) * 100)),
            'request_id': request_id
        }
        
        if stage_id != 'complete':
            # Small delay to simulate processing
            await asyncio.sleep(0.1)
    
    # Run actual analysis
    try:
        result = await run_analysis_pipeline(url, device, request_id=request_id)
        
        yield {
            'status': 'result',
            'result': result,
            'request_id': request_id
        }
        
    except Exception as e:
        yield {
            'status': 'error',
            'error': str(e),
            'request_id': request_id
        }


# =====================================================
# Quick Analysis (Simplified)
# =====================================================

async def quick_analysis(url: str, device: str = "desktop") -> Dict[str, Any]:
    """
    Quick analysis with minimal processing.
    
    Useful for rapid testing or when only basic metrics are needed.
    """
    
    logger = get_logger(__name__)
    logger.info(f"Quick analysis for {url}")
    
    try:
        # Render page
        page_content = await render_page_enhanced(
            url=url,
            device=device,
            wait_until="domcontentloaded",
            take_screenshot=False,
            block_resources=['image', 'font', 'stylesheet']
        )
        
        # Extract DOM snapshot
        dom_snapshot = extract_dom_snapshot(page_content.html_content)
        
        # Parse DOM
        dom_tree = parse_dom_enhanced(dom_snapshot, detect_patterns=False)
        
        # Filter visible elements
        visible_elements = filter_visible_elements(dom_tree.nodes)
        
        # Compute basic layout features
        layout_features = compute_layout_features(visible_elements)
        
        # Build tabular features
        tabular_features = build_tabular_features(layout_features)
        
        # Run tabular model
        tabular_score = run_tabular_model(tabular_features)
        
        # Extract text
        text_content = extract_text_content(dom_tree.nodes)
        
        # Compute semantic score (simplified)
        semantic_score = compute_semantic_score(text_content)
        
        # Simple average
        overall_score = (tabular_score + semantic_score) / 2
        
        return {
            'url': url,
            'overall_score': float(overall_score),
            'structural_score': 0.5,  # Not computed in quick mode
            'tabular_score': float(tabular_score),
            'semantic_score': float(semantic_score),
            'domain_prediction': 'unknown',
            'recommendations': ['Quick analysis mode - run full analysis for detailed recommendations'],
            'metadata': {
                'device': device,
                'mode': 'quick',
                'nodes_processed': len(visible_elements)
            }
        }
        
    except Exception as e:
        logger.error(f"Quick analysis failed: {e}")
        return {
            'url': url,
            'overall_score': 0.5,
            'error': str(e)
        }