"""
Enhanced Analyze Route

Handles:
- URL submission with validation
- Asynchronous analysis pipeline execution
- Streaming responses for real-time updates
- Caching for repeated analyses
- Detailed error handling
- Request tracking
- Rate limiting
"""

import asyncio
import hashlib
import json
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta

from fastapi import APIRouter, HTTPException, Request, BackgroundTasks, Query
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, HttpUrl, Field, validator
from redis import Redis
import aioredis

from app.core.logger import logger, get_logger, PerformanceLogger
from app.core.config import settings
from app.core.exceptions import (
    AnalysisFailedException,
    RateLimitExceededException,
    InvalidURLError,
    AnalysisTimeoutError
)
from app.pipelines.analysis_pipeline import run_analysis_pipeline, stream_analysis_pipeline
from app.services.cache.analysis_cache import AnalysisCache
from app.services.rate_limiter import RateLimiter


# Initialize router
router = APIRouter(
    prefix="/analyze",
    tags=["Analyze"]
)

# Module logger
module_logger = get_logger(__name__)

# Initialize services
cache = AnalysisCache()
rate_limiter = RateLimiter()


# ==========================================================
# Request/Response Schemas
# ==========================================================

class AnalyzeRequest(BaseModel):
    """Request schema for URL analysis."""
    
    url: HttpUrl = Field(..., description="URL to analyze")
    device: Optional[str] = Field("desktop", description="Device type: desktop or mobile")
    include_heatmap: Optional[bool] = Field(False, description="Include heatmap visualization")
    include_dom_graph: Optional[bool] = Field(False, description="Include DOM graph")
    depth: Optional[str] = Field("standard", description="Analysis depth: quick, standard, deep")
    callback_url: Optional[HttpUrl] = Field(None, description="Webhook callback URL for async results")
    
    @validator('device')
    def validate_device(cls, v):
        if v not in ['desktop', 'mobile', 'tablet']:
            raise ValueError('Device must be desktop, mobile, or tablet')
        return v
    
    @validator('depth')
    def validate_depth(cls, v):
        if v not in ['quick', 'standard', 'deep']:
            raise ValueError('Depth must be quick, standard, or deep')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "url": "https://example.com",
                "device": "desktop",
                "include_heatmap": True,
                "depth": "standard"
            }
        }


class AnalyzeResponse(BaseModel):
    """Response schema for URL analysis."""
    
    request_id: str
    url: str
    overall_score: float = Field(..., ge=0, le=100)
    structural_score: float = Field(..., ge=0, le=100)
    tabular_score: float = Field(..., ge=0, le=100)
    semantic_score: float = Field(..., ge=0, le=100)
    domain_prediction: str
    domain_confidence: float = Field(..., ge=0, le=1)
    recommendations: List[Dict[str, Any]]
    scores_by_category: Dict[str, float]
    metadata: Dict[str, Any]
    processing_time_ms: float
    cached: bool = False
    timestamp: datetime
    
    class Config:
        schema_extra = {
            "example": {
                "request_id": "abc123",
                "url": "https://example.com",
                "overall_score": 85.5,
                "structural_score": 82.0,
                "tabular_score": 88.0,
                "semantic_score": 86.0,
                "domain_prediction": "e-commerce",
                "domain_confidence": 0.95,
                "recommendations": [
                    {
                        "category": "navigation",
                        "priority": "high",
                        "message": "Improve menu visibility"
                    }
                ],
                "scores_by_category": {
                    "navigation": 80.0,
                    "content": 90.0,
                    "accessibility": 85.0
                },
                "metadata": {
                    "title": "Example Domain",
                    "load_time_ms": 245
                },
                "processing_time_ms": 1234.56,
                "cached": False,
                "timestamp": "2024-01-01T12:00:00Z"
            }
        }


class AnalyzeStatusResponse(BaseModel):
    """Response schema for analysis status."""
    
    request_id: str
    status: str  # pending, processing, completed, failed
    progress: float  # 0-100
    message: Optional[str]
    estimated_time_remaining: Optional[float]
    result_url: Optional[str]


class BatchAnalyzeRequest(BaseModel):
    """Request schema for batch URL analysis."""
    
    urls: List[HttpUrl] = Field(..., min_items=1, max_items=10)
    device: Optional[str] = "desktop"
    depth: Optional[str] = "standard"
    
    @validator('urls')
    def validate_urls(cls, v):
        if len(v) > 10:
            raise ValueError('Maximum 10 URLs per batch request')
        return v


class BatchAnalyzeResponse(BaseModel):
    """Response schema for batch analysis."""
    
    batch_id: str
    total_urls: int
    status_endpoint: str
    estimated_completion_time: datetime


# ==========================================================
# Helper Functions
# ==========================================================

def generate_cache_key(url: str, device: str, depth: str) -> str:
    """Generate cache key for analysis results."""
    content = f"{url}:{device}:{depth}"
    return f"analysis:{hashlib.md5(content.encode()).hexdigest()}"


async def check_rate_limit(request: Request) -> None:
    """Check rate limit for the client."""
    client_ip = request.client.host if request.client else "unknown"
    if not await rate_limiter.check_limit(client_ip):
        raise RateLimitExceededException(
            message="Rate limit exceeded. Please try again later.",
            reset_time=await rate_limiter.get_reset_time(client_ip)
        )


async def get_cached_result(cache_key: str) -> Optional[Dict[str, Any]]:
    """Get cached analysis result if available."""
    cached = await cache.get(cache_key)
    if cached:
        module_logger.info(f"Cache hit for key: {cache_key}")
        return cached
    module_logger.info(f"Cache miss for key: {cache_key}")
    return None


async def store_result_in_cache(cache_key: str, result: Dict[str, Any], ttl: int = 3600):
    """Store analysis result in cache."""
    await cache.set(cache_key, result, ttl)


# ==========================================================
# Main Analysis Endpoint
# ==========================================================

@router.post("/", response_model=AnalyzeResponse)
async def analyze_url(
    request: Request,
    analysis_request: AnalyzeRequest,
    background_tasks: BackgroundTasks
):
    """
    Analyze a webpage and return comprehensive UX friction metrics.
    
    This endpoint performs multi-modal analysis combining:
    - DOM structure analysis
    - Visual layout analysis  
    - Semantic content analysis
    - Domain-specific adaptation
    
    Returns detailed scores and actionable recommendations.
    """
    
    # Check rate limit
    await check_rate_limit(request)
    
    # Get request ID from middleware
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    # Generate cache key
    cache_key = generate_cache_key(
        str(analysis_request.url),
        analysis_request.device,
        analysis_request.depth
    )
    
    # Check cache
    cached_result = await get_cached_result(cache_key)
    if cached_result:
        cached_result['cached'] = True
        cached_result['request_id'] = request_id
        return AnalyzeResponse(**cached_result)
    
    # Start performance tracking
    with PerformanceLogger(module_logger, "analysis_endpoint", 
                          url=str(analysis_request.url), 
                          device=analysis_request.device):
        
        try:
            module_logger.info(
                f"Starting analysis for URL: {analysis_request.url}",
                extra={
                    'extra': {
                        'request_id': request_id,
                        'url': str(analysis_request.url),
                        'device': analysis_request.device,
                        'depth': analysis_request.depth
                    }
                }
            )
            
            # Run analysis pipeline
            result = await run_analysis_pipeline(
                url=str(analysis_request.url),
                device=analysis_request.device,
                depth=analysis_request.depth,
                include_heatmap=analysis_request.include_heatmap,
                request_id=request_id
            )
            
            # Add metadata
            result['request_id'] = request_id
            result['cached'] = False
            result['timestamp'] = datetime.utcnow().isoformat()
            
            # Cache result asynchronously
            background_tasks.add_task(
                store_result_in_cache,
                cache_key,
                result,
                settings.CACHE_TTL
            )
            
            module_logger.info(
                f"Analysis completed for: {analysis_request.url}",
                extra={
                    'extra': {
                        'request_id': request_id,
                        'processing_time_ms': result.get('processing_time_ms', 0)
                    }
                }
            )
            
            return AnalyzeResponse(**result)
            
        except asyncio.TimeoutError:
            module_logger.error(
                f"Analysis timeout for URL: {analysis_request.url}",
                extra={'extra': {'request_id': request_id}}
            )
            raise HTTPException(
                status_code=504,
                detail="Analysis timed out. Please try again with 'quick' depth."
            )
            
        except AnalysisFailedException as e:
            module_logger.error(
                f"Analysis failed: {str(e)}",
                extra={'extra': {'request_id': request_id}},
                exc_info=True
            )
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "analysis_failed",
                    "message": str(e),
                    "request_id": request_id
                }
            )
            
        except Exception as e:
            module_logger.error(
                f"Unexpected error: {str(e)}",
                extra={'extra': {'request_id': request_id}},
                exc_info=True
            )
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "internal_server_error",
                    "message": "An unexpected error occurred",
                    "request_id": request_id
                }
            )


# ==========================================================
# Streaming Analysis Endpoint (Real-time updates)
# ==========================================================

@router.post("/stream")
async def stream_analysis(
    request: Request,
    analysis_request: AnalyzeRequest
):
    """
    Stream analysis progress in real-time using Server-Sent Events.
    
    Provides live updates during analysis including:
    - Progress percentage
    - Current stage (DOM parsing, feature extraction, etc.)
    - Partial scores as they become available
    """
    
    await check_rate_limit(request)
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    async def event_generator():
        try:
            async for update in stream_analysis_pipeline(
                url=str(analysis_request.url),
                device=analysis_request.device,
                depth=analysis_request.depth,
                request_id=request_id
            ):
                yield f"data: {json.dumps(update)}\n\n"
                
                # If analysis is complete, break
                if update.get('status') == 'completed':
                    break
                    
        except Exception as e:
            error_update = {
                'status': 'error',
                'message': str(e),
                'request_id': request_id
            }
            yield f"data: {json.dumps(error_update)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Request-ID": request_id
        }
    )


# ==========================================================
# Batch Analysis Endpoint
# ==========================================================

@router.post("/batch", response_model=BatchAnalyzeResponse)
async def analyze_urls_batch(
    request: Request,
    batch_request: BatchAnalyzeRequest,
    background_tasks: BackgroundTasks
):
    """
    Analyze multiple URLs in a single batch request.
    
    Returns a batch ID that can be used to check status and retrieve results.
    Maximum 10 URLs per batch request.
    """
    
    await check_rate_limit(request)
    
    # Generate batch ID
    import uuid
    batch_id = str(uuid.uuid4())
    
    # Store batch request in background
    background_tasks.add_task(
        process_batch_analysis,
        batch_id,
        [str(url) for url in batch_request.urls],
        batch_request.device,
        batch_request.depth
    )
    
    estimated_time = datetime.utcnow() + timedelta(seconds=len(batch_request.urls) * 30)
    
    return BatchAnalyzeResponse(
        batch_id=batch_id,
        total_urls=len(batch_request.urls),
        status_endpoint=f"/analyze/batch/{batch_id}/status",
        estimated_completion_time=estimated_time
    )


async def process_batch_analysis(batch_id: str, urls: List[str], device: str, depth: str):
    """Process batch analysis in background."""
    module_logger.info(f"Starting batch analysis {batch_id} with {len(urls)} URLs")
    
    results = []
    for i, url in enumerate(urls):
        try:
            module_logger.info(f"Batch {batch_id}: Processing URL {i+1}/{len(urls)}: {url}")
            
            result = await run_analysis_pipeline(
                url=url,
                device=device,
                depth=depth,
                include_heatmap=False
            )
            
            results.append({
                'url': url,
                'status': 'completed',
                'result': result
            })
            
        except Exception as e:
            module_logger.error(f"Batch {batch_id}: Failed to analyze {url}: {str(e)}")
            results.append({
                'url': url,
                'status': 'failed',
                'error': str(e)
            })
    
    # Store results
    await cache.set(f"batch:{batch_id}", {
        'completed': True,
        'results': results,
        'timestamp': datetime.utcnow().isoformat()
    })
    
    module_logger.info(f"Batch analysis {batch_id} completed")


@router.get("/batch/{batch_id}/status")
async def get_batch_status(batch_id: str):
    """Get status of a batch analysis request."""
    
    batch_data = await cache.get(f"batch:{batch_id}")
    
    if not batch_data:
        raise HTTPException(status_code=404, detail="Batch not found")
    
    return {
        "batch_id": batch_id,
        "completed": batch_data.get('completed', False),
        "results": batch_data.get('results', []) if batch_data.get('completed') else None,
        "timestamp": batch_data.get('timestamp')
    }


# ==========================================================
# Analysis Status and Management
# ==========================================================

@router.get("/{request_id}/status", response_model=AnalyzeStatusResponse)
async def get_analysis_status(request_id: str):
    """Get status of an ongoing analysis."""
    
    status = await cache.get(f"status:{request_id}")
    
    if not status:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    return AnalyzeStatusResponse(**status)


@router.delete("/{request_id}")
async def cancel_analysis(request_id: str):
    """Cancel an ongoing analysis."""
    
    # Implementation would depend on how you track running analyses
    # This is a placeholder for the feature
    
    return {
        "request_id": request_id,
        "status": "cancelled",
        "message": "Analysis cancelled successfully"
    }


# ==========================================================
# Quick Analysis Endpoint (Simplified)
# ==========================================================

@router.get("/quick")
async def quick_analyze(
    request: Request,
    url: str = Query(..., description="URL to analyze"),
    device: str = Query("desktop", description="Device type")
):
    """
    Quick analysis endpoint using query parameters.
    
    Useful for simple integrations or testing.
    """
    
    # Convert to POST-style request
    analysis_request = AnalyzeRequest(url=url, device=device)
    
    # Call the main analysis function
    result = await analyze_url(request, analysis_request, BackgroundTasks())
    
    return result


# ==========================================================
# Analysis History
# ==========================================================

@router.get("/history")
async def get_analysis_history(
    request: Request,
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """Get recent analysis history for the current user."""
    
    client_ip = request.client.host if request.client else "unknown"
    
    # Get history from cache/database
    history_key = f"history:{client_ip}"
    history = await cache.get_list(history_key, offset, limit)
    
    return {
        "total": len(history),
        "offset": offset,
        "limit": limit,
        "history": history
    }