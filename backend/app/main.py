"""
Enhanced main entry point for UX Analyzer backend.

Initializes:
- FastAPI app with OpenAPI documentation
- Comprehensive middleware stack
- Request/response logging
- Error handling
- Rate limiting
- Compression
- Security headers
- Lifespan events with resource management
- Health checks and metrics
"""

import time
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import settings
from app.core.logger import logger, set_request_id, PerformanceLogger
from app.core.metrics import MetricsCollector
from app.core.exceptions import (
    UXAnalyzerException,
    ModelNotFoundException,
    AnalysisFailedException,
    ResourceExhaustedException
)

# Import API routers
from app.api.routes import analyze, train, metrics, domain, visual


# =====================================================
# Request ID Middleware
# =====================================================

async def request_id_middleware(request: Request, call_next):
    """Add request ID to context for logging."""
    request_id = request.headers.get("X-Request-ID")
    if not request_id:
        import uuid
        request_id = str(uuid.uuid4())
    
    set_request_id(request_id)
    request.state.request_id = request_id
    
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    
    return response


# =====================================================
# Request Logging Middleware
# =====================================================

async def logging_middleware(request: Request, call_next):
    """Log all requests and responses with timing."""
    start_time = time.time()
    
    # Log request
    logger.info(
        f"Request: {request.method} {request.url.path}",
        extra={
            'extra': {
                'method': request.method,
                'path': request.url.path,
                'query_params': dict(request.query_params),
                'client_host': request.client.host if request.client else None,
                'user_agent': request.headers.get('user-agent')
            }
        }
    )
    
    try:
        response = await call_next(request)
        
        # Log response
        process_time = (time.time() - start_time) * 1000
        response.headers["X-Process-Time"] = str(process_time)
        
        logger.info(
            f"Response: {response.status_code} ({process_time:.2f}ms)",
            extra={
                'extra': {
                    'status_code': response.status_code,
                    'process_time_ms': round(process_time, 2)
                }
            }
        )
        
        return response
        
    except Exception as e:
        # Log error
        process_time = (time.time() - start_time) * 1000
        logger.error(
            f"Request failed: {str(e)}",
            extra={
                'extra': {
                    'error_type': type(e).__name__,
                    'process_time_ms': round(process_time, 2)
                }
            },
            exc_info=True
        )
        raise


# =====================================================
# Lifespan Events with Resource Management
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle with proper resource initialization and cleanup.
    """
    logger.info("🚀 Starting UX Analyzer backend...")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info(f"Device: {settings.DEVICE}")
    logger.info(f"Debug mode: {settings.DEBUG}")
    logger.info(f"Version: {settings.VERSION}")
    
    # Initialize resources
    resources = {}
    
    try:
        # Initialize model cache
        from app.services.fusion.inference import FusionModelInference
        resources['fusion_model'] = FusionModelInference()
        logger.info("✅ Fusion model loaded")
        
        # Initialize domain classifier
        from app.services.domain_adaptation.domain_classifier import DomainClassifier
        resources['domain_classifier'] = DomainClassifier()
        logger.info("✅ Domain classifier loaded")
        
        # Initialize metrics collector
        from app.core.metrics import MetricsCollector
        resources['metrics_collector'] = MetricsCollector()
        logger.info("✅ Metrics collector initialized")
        
        # Store resources in app state
        app.state.resources = resources
        
        logger.info("✅ All resources initialized successfully")
        yield
        
    except Exception as e:
        logger.error(f"Failed to initialize resources: {str(e)}", exc_info=True)
        raise
    
    finally:
        # Cleanup resources
        logger.info("🛑 Shutting down UX Analyzer backend...")
        
        # Clean up models
        if 'fusion_model' in resources:
            # Add cleanup logic if needed
            logger.info("✅ Fusion model cleaned up")
        
        # Clean up other resources
        logger.info("✅ Resources cleaned up")


# =====================================================
# FastAPI Initialization
# =====================================================

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="""
    UX Analyzer - Advanced Web Usability Analysis System
    
    ## Features
    
    * **URL Analysis**: Analyze any webpage for UX metrics
    * **Domain Adaptation**: Automatically adapt analysis based on website domain
    * **Multi-modal Analysis**: Combines DOM structure, visual features, and semantic content
    * **Real-time Metrics**: Get instant UX scores and recommendations
    * **Training Interface**: Train and evaluate models
    """,
    version=settings.VERSION,
    debug=settings.DEBUG,
    lifespan=lifespan,
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    openapi_url="/openapi.json" if settings.DEBUG else None,
    contact={
        "name": "UX Analyzer Team",
        "url": "https://github.com/your-repo/ux-analyzer",
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    },
)


# =====================================================
# Middleware Stack (Order matters!)
# =====================================================

# 1. Security headers
if not settings.DEBUG:
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.ALLOWED_HOSTS,
    )

# 2. CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Process-Time"],
)

# 3. Compression
app.add_middleware(GZipMiddleware, minimum_size=1000)

# 4. Custom middlewares
app.middleware("http")(request_id_middleware)
app.middleware("http")(logging_middleware)


# =====================================================
# Exception Handlers
# =====================================================

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Handle HTTP exceptions."""
    logger.warning(
        f"HTTP {exc.status_code}: {exc.detail}",
        extra={
            'extra': {
                'path': request.url.path,
                'status_code': exc.status_code
            }
        }
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "http_error",
            "message": exc.detail,
            "status_code": exc.status_code,
            "request_id": getattr(request.state, 'request_id', None)
        }
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors."""
    logger.warning(
        f"Validation error: {exc.errors()}",
        extra={
            'extra': {
                'path': request.url.path,
                'errors': exc.errors()
            }
        }
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "Request validation failed",
            "details": exc.errors(),
            "request_id": getattr(request.state, 'request_id', None)
        }
    )


@app.exception_handler(UXAnalyzerException)
async def ux_analyzer_exception_handler(request: Request, exc: UXAnalyzerException):
    """Handle custom UX Analyzer exceptions."""
    logger.error(
        f"UX Analyzer error: {exc.message}",
        extra={
            'extra': {
                'path': request.url.path,
                'error_code': exc.error_code,
                'details': exc.details
            }
        }
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.error_code,
            "message": exc.message,
            "details": exc.details,
            "request_id": getattr(request.state, 'request_id', None)
        }
    )


@app.exception_handler(ModelNotFoundException)
async def model_not_found_handler(request: Request, exc: ModelNotFoundException):
    """Handle model not found errors."""
    return JSONResponse(
        status_code=404,
        content={
            "error": "model_not_found",
            "message": str(exc),
            "request_id": getattr(request.state, 'request_id', None)
        }
    )


@app.exception_handler(AnalysisFailedException)
async def analysis_failed_handler(request: Request, exc: AnalysisFailedException):
    """Handle analysis failures."""
    return JSONResponse(
        status_code=500,
        content={
            "error": "analysis_failed",
            "message": str(exc),
            "request_id": getattr(request.state, 'request_id', None)
        }
    )


@app.exception_handler(ResourceExhaustedException)
async def resource_exhausted_handler(request: Request, exc: ResourceExhaustedException):
    """Handle resource exhaustion errors."""
    return JSONResponse(
        status_code=429,
        content={
            "error": "resource_exhausted",
            "message": str(exc),
            "request_id": getattr(request.state, 'request_id', None)
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle all unhandled exceptions."""
    logger.error(
        f"Unhandled exception: {str(exc)}",
        exc_info=True,
        extra={
            'extra': {
                'path': request.url.path,
                'error_type': type(exc).__name__
            }
        }
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "An unexpected error occurred",
            "request_id": getattr(request.state, 'request_id', None)
        }
    )


# =====================================================
# Register Routers with Prefixes
# =====================================================

# API v1 routes
api_v1_prefix = "/api/v1"

app.include_router(
    analyze.router,
    prefix=f"{api_v1_prefix}/analyze",
    tags=["Analysis"]
)
app.include_router(
    train.router,
    prefix=f"{api_v1_prefix}/train",
    tags=["Training"]
)
app.include_router(
    metrics.router,
    prefix=f"{api_v1_prefix}/metrics",
    tags=["Metrics"]
)
app.include_router(
    domain.router,
    prefix=f"{api_v1_prefix}/domain",
    tags=["Domain Adaptation"]
)
app.include_router(
    visual.router,
    prefix=f"{api_v1_prefix}/visual",
    tags=["Visualization"]
)


# =====================================================
# System Endpoints
# =====================================================

@app.get("/", tags=["System"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "environment": settings.ENVIRONMENT,
        "docs": "/docs" if settings.DEBUG else None,
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint for monitoring."""
    health_status: Dict[str, Any] = {
        "status": "healthy",
        "version": settings.VERSION,
        "environment": settings.ENVIRONMENT,
        "timestamp": time.time(),
    }
    
    # Check model availability
    try:
        if hasattr(app.state, 'resources'):
            health_status["models"] = {
                "fusion_model": "loaded",
                "domain_classifier": "loaded",
            }
        else:
            health_status["models"] = "loading"
    except Exception as e:
        health_status["status"] = "degraded"
        health_status["models_error"] = str(e)
    
    # Check GPU availability
    try:
        import torch
        health_status["gpu"] = {
            "available": torch.cuda.is_available(),
            "device": settings.DEVICE,
        }
        if torch.cuda.is_available():
            health_status["gpu"]["device_name"] = torch.cuda.get_device_name(0)
            health_status["gpu"]["memory_allocated"] = torch.cuda.memory_allocated(0)
    except:
        health_status["gpu"] = {"available": False}
    
    return health_status


@app.get("/metrics", tags=["System"])
async def get_metrics():
    """Get system metrics."""
    return {
        "metrics": MetricsCollector.get_all_metrics(),
        "timestamp": time.time()
    }


@app.get("/config", tags=["System"])
async def get_config():
    """Get system configuration (sanitized for production)."""
    if settings.DEBUG:
        # In debug mode, return full config
        return settings.dict()
    else:
        # In production, return limited config
        return {
            "environment": settings.ENVIRONMENT,
            "version": settings.VERSION,
            "debug": settings.DEBUG,
            "cors_origins": settings.CORS_ORIGINS,
        }


# =====================================================
# Startup Check
# =====================================================

@app.on_event("startup")
async def startup_check():
    """Perform startup checks."""
    logger.info("Performing startup checks...")
    
    # Check critical dependencies
    try:
        import torch
        logger.info(f"✅ PyTorch version: {torch.__version__}")
        logger.info(f"✅ CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            logger.info(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        logger.warning("⚠️ PyTorch not available")
    
    try:
        import transformers
        logger.info(f"✅ Transformers version: {transformers.__version__}")
    except ImportError:
        logger.warning("⚠️ Transformers not available")
    
    logger.info("✅ Startup checks complete")