"""
Enhanced Playwright Rendering Engine

Responsible for:
- Launching and managing headless browser instances
- Rendering webpages with various device profiles
- Extracting rich page data (HTML, screenshots, metrics)
- Handling dynamic content and lazy loading
- Resource pooling for performance
- Comprehensive error handling and recovery
"""

import asyncio
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from contextlib import asynccontextmanager
import base64
from urllib.parse import urlparse

from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
from playwright.async_api import Browser, BrowserContext, Page

from app.core.logger import get_logger, PerformanceLogger
from app.core.config import settings
from app.core.exceptions import RenderingFailedException


# =====================================================
# Data Classes
# =====================================================

@dataclass
class RenderingResult:
    """Result of page rendering with metadata."""
    
    url: str
    html_content: str
    screenshot: Optional[str] = None  # Base64 encoded
    title: str = ""
    load_time_ms: float = 0.0
    render_time_ms: float = 0.0
    page_size_kb: float = 0.0
    status_code: Optional[int] = None
    headers: Dict[str, str] = field(default_factory=dict)
    console_logs: List[str] = field(default_factory=list)
    network_requests: List[Dict] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    device: str = "desktop"
    success: bool = True
    error: Optional[str] = None


@dataclass
class DeviceProfile:
    """Device profile configuration."""
    
    name: str
    viewport_width: int
    viewport_height: int
    user_agent: str
    device_scale_factor: float = 1.0
    is_mobile: bool = False
    has_touch: bool = False


# =====================================================
# Device Profiles (Enhanced)
# =====================================================

DEVICE_PROFILES = {
    "desktop": DeviceProfile(
        name="Desktop",
        viewport_width=1920,
        viewport_height=1080,
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        device_scale_factor=1.0,
        is_mobile=False,
        has_touch=False
    ),
    "mobile": DeviceProfile(
        name="iPhone 14",
        viewport_width=390,
        viewport_height=844,
        user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1",
        device_scale_factor=3.0,
        is_mobile=True,
        has_touch=True
    ),
    "tablet": DeviceProfile(
        name="iPad Pro",
        viewport_width=1024,
        viewport_height=1366,
        user_agent="Mozilla/5.0 (iPad; CPU OS 16_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1",
        device_scale_factor=2.0,
        is_mobile=True,
        has_touch=True
    ),
    "mobile_small": DeviceProfile(
        name="iPhone SE",
        viewport_width=375,
        viewport_height=667,
        user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.0 Mobile/15E148 Safari/604.1",
        device_scale_factor=2.0,
        is_mobile=True,
        has_touch=True
    ),
    "4k_desktop": DeviceProfile(
        name="4K Desktop",
        viewport_width=3840,
        viewport_height=2160,
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        device_scale_factor=1.0,
        is_mobile=False,
        has_touch=False
    )
}


# =====================================================
# Browser Pool Manager
# =====================================================

class BrowserPool:
    """Manages a pool of browser instances for efficiency."""
    
    def __init__(self, max_instances: int = 3, max_pages_per_instance: int = 5):
        self.max_instances = max_instances
        self.max_pages_per_instance = max_pages_per_instance
        self.browsers: List[Browser] = []
        self.browser_usage: Dict[int, int] = {}  # browser_id -> page count
        self.lock = asyncio.Lock()
        self.logger = get_logger(__name__)
        self._playwright = None
    
    async def initialize(self):
        """Initialize the browser pool."""
        if not self._playwright:
            self._playwright = await async_playwright().start()
            self.logger.info("Browser pool initialized")
    
    async def get_browser(self) -> Browser:
        """Get an available browser instance from the pool."""
        async with self.lock:
            # Find existing browser with capacity
            for browser_id, browser in enumerate(self.browsers):
                if self.browser_usage.get(browser_id, 0) < self.max_pages_per_instance:
                    self.browser_usage[browser_id] = self.browser_usage.get(browser_id, 0) + 1
                    return browser
            
            # Create new browser if under limit
            if len(self.browsers) < self.max_instances:
                browser = await self._launch_browser()
                browser_id = len(self.browsers)
                self.browsers.append(browser)
                self.browser_usage[browser_id] = 1
                self.logger.info(f"Created new browser instance ({browser_id + 1}/{self.max_instances})")
                return browser
            
            # All browsers at capacity, wait for one to become available
            self.logger.warning("All browsers at capacity, waiting...")
            # This is simplified - in production you'd implement a queue system
            raise RenderingFailedException("No browser instances available")
    
    async def _launch_browser(self) -> Browser:
        """Launch a new browser instance."""
        return await self._playwright.chromium.launch(
            headless=True,
            args=[
                '--disable-gpu',
                '--disable-dev-shm-usage',
                '--disable-setuid-sandbox',
                '--no-sandbox',
                '--disable-web-security',  # For cross-origin requests
                '--disable-features=IsolateOrigins,site-per-process',
                '--disable-site-isolation-trials',
            ]
        )
    
    async def release_browser(self, browser: Browser):
        """Release a browser instance back to the pool."""
        async with self.lock:
            for browser_id, b in enumerate(self.browsers):
                if b == browser:
                    self.browser_usage[browser_id] = max(0, self.browser_usage.get(browser_id, 0) - 1)
                    self.logger.debug(f"Released browser {browser_id}")
                    return
    
    async def close_all(self):
        """Close all browser instances."""
        async with self.lock:
            for browser in self.browsers:
                await browser.close()
            self.browsers.clear()
            self.browser_usage.clear()
            if self._playwright:
                await self._playwright.stop()
                self._playwright = None
            self.logger.info("All browser instances closed")


# Global browser pool instance
_browser_pool: Optional[BrowserPool] = None


def get_browser_pool() -> BrowserPool:
    """Get or create the global browser pool."""
    global _browser_pool
    if _browser_pool is None:
        _browser_pool = BrowserPool(
            max_instances=settings.BROWSER_POOL_SIZE,
            max_pages_per_instance=settings.BROWSER_MAX_PAGES
        )
    return _browser_pool


# =====================================================
# Enhanced Rendering Functions
# =====================================================

@asynccontextmanager
async def get_page(device: str = "desktop"):
    """Context manager for getting a page from the pool."""
    pool = get_browser_pool()
    await pool.initialize()
    
    browser = None
    context = None
    page = None
    
    try:
        browser = await pool.get_browser()
        
        # Create context with device profile
        profile = DEVICE_PROFILES.get(device, DEVICE_PROFILES["desktop"])
        context = await browser.new_context(
            viewport={"width": profile.viewport_width, "height": profile.viewport_height},
            user_agent=profile.user_agent,
            device_scale_factor=profile.device_scale_factor,
            is_mobile=profile.is_mobile,
            has_touch=profile.has_touch,
            java_script_enabled=True,
            bypass_csp=True,  # Bypass Content Security Policy for analysis
            ignore_https_errors=True,  # Allow HTTPS errors for testing
        )
        
        # Set up console logging
        page = await context.new_page()
        
        # Enable request/response logging
        requests = []
        page.on("request", lambda request: requests.append({
            'url': request.url,
            'method': request.method,
            'resource_type': request.resource_type,
            'timestamp': time.time()
        }))
        
        console_logs = []
        page.on("console", lambda msg: console_logs.append(f"[{msg.type}] {msg.text}"))
        
        # Store in page object for later retrieval
        page._console_logs = console_logs
        page._network_requests = requests
        
        yield page
        
    finally:
        # Clean up
        if page:
            await page.close()
        if context:
            await context.close()
        if browser:
            await pool.release_browser(browser)


async def render_page(
    url: str,
    device: str = "desktop",
    wait_until: str = "networkidle",
    timeout_ms: int = 60000,
    take_screenshot: bool = False,
    screenshot_selector: Optional[str] = None,
    wait_for_selector: Optional[str] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    cookies: Optional[List[Dict]] = None,
    javascript: Optional[str] = None,
    disable_animations: bool = False,
    block_resources: Optional[List[str]] = None,
) -> RenderingResult:
    """
    Enhanced page rendering with comprehensive options.
    
    Args:
        url: Webpage URL
        device: Device profile name
        wait_until: When to consider navigation complete
        timeout_ms: Navigation timeout in milliseconds
        take_screenshot: Whether to take screenshot
        screenshot_selector: CSS selector for element to screenshot (full page if None)
        wait_for_selector: Wait for specific element to appear
        extra_headers: Additional HTTP headers
        cookies: Cookies to set before navigation
        javascript: Custom JavaScript to execute after page load
        disable_animations: Disable CSS animations for consistent rendering
        block_resources: Resource types to block (e.g., ['image', 'font', 'stylesheet'])
    
    Returns:
        RenderingResult with page data and metadata
    """
    
    logger = get_logger(__name__)
    result = RenderingResult(url=url, device=device)
    
    # Validate URL
    parsed_url = urlparse(url)
    if not parsed_url.scheme:
        url = f"https://{url}"
    
    try:
        with PerformanceLogger(logger, "render_page", url=url, device=device):
            
            async with get_page(device) as page:
                # Set extra headers if provided
                if extra_headers:
                    await page.set_extra_http_headers(extra_headers)
                
                # Set cookies if provided
                if cookies:
                    await page.context.add_cookies(cookies)
                
                # Block specific resource types
                if block_resources:
                    await page.route(
                        "**/*",
                        lambda route: route.abort() if route.request.resource_type in block_resources else route.continue_()
                    )
                
                # Start timing
                start_time = time.time()
                
                # Navigate to page
                logger.info(f"Navigating to {url} on {device}")
                
                response = await page.goto(
                    url,
                    wait_until=wait_until,
                    timeout=timeout_ms
                )
                
                if response:
                    result.status_code = response.status
                    result.headers = dict(response.headers)
                
                # Wait for specific element if requested
                if wait_for_selector:
                    try:
                        await page.wait_for_selector(
                            wait_for_selector,
                            timeout=min(10000, timeout_ms // 2)
                        )
                        logger.info(f"Selector '{wait_for_selector}' found")
                    except Exception as e:
                        logger.warning(f"Selector '{wait_for_selector}' not found: {str(e)}")
                
                # Disable animations if requested
                if disable_animations:
                    await page.add_style_tag(
                        content="""
                            * {
                                animation: none !important;
                                transition: none !important;
                            }
                        """
                    )
                
                # Scroll to trigger lazy loading
                await auto_scroll(page)
                
                # Wait a bit for any final adjustments
                await asyncio.sleep(0.5)
                
                # Execute custom JavaScript if provided
                if javascript:
                    await page.evaluate(javascript)
                
                # Get page title
                result.title = await page.title()
                
                # Get HTML content
                result.html_content = await page.content()
                result.page_size_kb = len(result.html_content.encode('utf-8')) / 1024
                
                # Take screenshot if requested
                if take_screenshot:
                    screenshot_bytes = await take_page_screenshot(page, screenshot_selector)
                    result.screenshot = base64.b64encode(screenshot_bytes).decode('utf-8')
                
                # Get performance metrics
                result.metrics = await get_performance_metrics(page)
                
                # Get console logs
                result.console_logs = getattr(page, '_console_logs', [])
                
                # Get network requests
                result.network_requests = getattr(page, '_network_requests', [])
                
                # Calculate load time
                result.load_time_ms = (time.time() - start_time) * 1000
                
                logger.info(
                    f"Page rendered successfully: {result.title} "
                    f"({result.load_time_ms:.0f}ms, {result.page_size_kb:.1f}KB)"
                )
                
                result.success = True
                
    except PlaywrightTimeoutError as e:
        logger.error(f"Page load timed out for {url}: {str(e)}")
        result.success = False
        result.error = f"Timeout after {timeout_ms}ms"
        raise RenderingFailedException(f"Page load timed out: {url}") from e
        
    except Exception as e:
        logger.error(f"Rendering error for {url}: {str(e)}", exc_info=True)
        result.success = False
        result.error = str(e)
        raise RenderingFailedException(f"Rendering failed: {str(e)}") from e
    
    return result


async def render_page_light(url: str, device: str = "desktop") -> str:
    """
    Lightweight version that only returns HTML content.
    
    Useful for quick analysis where full metadata isn't needed.
    """
    result = await render_page(
        url=url,
        device=device,
        wait_until="domcontentloaded",  # Faster than networkidle
        timeout_ms=30000,
        take_screenshot=False,
        block_resources=['image', 'font', 'stylesheet']  # Block unnecessary resources
    )
    return result.html_content


# =====================================================
# Helper Functions
# =====================================================

async def auto_scroll(page: Page, scroll_pause: float = 0.2, max_scrolls: int = 50):
    """
    Enhanced auto-scroll with better lazy loading detection.
    
    Args:
        page: Playwright page object
        scroll_pause: Time to pause between scrolls
        max_scrolls: Maximum number of scrolls
    """
    
    try:
        # Check if page is scrollable
        is_scrollable = await page.evaluate(
            """
            () => document.body.scrollHeight > window.innerHeight
            """
        )
        
        if not is_scrollable:
            return
        
        # Get initial scroll height
        last_height = await page.evaluate("document.body.scrollHeight")
        
        for i in range(max_scrolls):
            # Scroll down
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            
            # Wait for new content to load
            await asyncio.sleep(scroll_pause)
            
            # Check if we've reached the bottom
            new_height = await page.evaluate("document.body.scrollHeight")
            if new_height == last_height:
                # Try scrolling by a smaller amount to trigger any remaining lazy loaders
                await page.evaluate(f"window.scrollBy(0, -{min(500, new_height)})")
                await asyncio.sleep(0.1)
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await asyncio.sleep(0.1)
                
                # Final height check
                final_height = await page.evaluate("document.body.scrollHeight")
                if final_height == last_height:
                    break
            
            last_height = new_height
            
            # Check for "load more" buttons or infinite scroll indicators
            has_more_button = await page.evaluate(
                """
                () => {
                    const buttons = Array.from(document.querySelectorAll('button'));
                    return buttons.some(b => 
                        b.textContent.toLowerCase().includes('load more') ||
                        b.textContent.toLowerCase().includes('show more')
                    );
                }
                """
            )
            
            if has_more_button:
                # Click load more button
                await page.evaluate(
                    """
                    () => {
                        const buttons = Array.from(document.querySelectorAll('button'));
                        const loadMore = buttons.find(b => 
                            b.textContent.toLowerCase().includes('load more') ||
                            b.textContent.toLowerCase().includes('show more')
                        );
                        if (loadMore) loadMore.click();
                    }
                    """
                )
                await asyncio.sleep(0.5)
    
    except Exception as e:
        logger = get_logger(__name__)
        logger.warning(f"Auto-scroll encountered an issue: {str(e)}")


async def take_page_screenshot(page: Page, selector: Optional[str] = None) -> bytes:
    """
    Take screenshot of page or specific element.
    
    Args:
        page: Playwright page object
        selector: Optional CSS selector for element screenshot
        
    Returns:
        Screenshot as bytes
    """
    try:
        if selector:
            element = await page.query_selector(selector)
            if element:
                return await element.screenshot(type='png')
        
        # Full page screenshot
        return await page.screenshot(type='png', full_page=True)
    
    except Exception as e:
        logger = get_logger(__name__)
        logger.error(f"Screenshot failed: {str(e)}")
        return b''


async def get_performance_metrics(page: Page) -> Dict[str, Any]:
    """
    Get comprehensive performance metrics.
    
    Args:
        page: Playwright page object
        
    Returns:
        Dictionary of performance metrics
    """
    
    metrics = {}
    
    try:
        # Get navigation timing
        navigation_timing = await page.evaluate(
            """
            () => {
                const t = performance.getEntriesByType('navigation')[0];
                return {
                    'dom_content_loaded': t.domContentLoadedEventEnd - t.domContentLoadedEventStart,
                    'load_event': t.loadEventEnd - t.loadEventStart,
                    'dom_interactive': t.domInteractive,
                    'first_paint': performance.getEntriesByType('paint')[0]?.startTime || 0
                };
            }
            """
        )
        metrics.update(navigation_timing)
        
        # Get resource counts
        resource_counts = await page.evaluate(
            """
            () => {
                const resources = performance.getEntriesByType('resource');
                return {
                    'total_resources': resources.length,
                    'total_size_kb': resources.reduce((sum, r) => sum + (r.transferSize || 0), 0) / 1024,
                    'js_count': resources.filter(r => r.initiatorType === 'script').length,
                    'css_count': resources.filter(r => r.initiatorType === 'link' && r.name.includes('.css')).length,
                    'image_count': resources.filter(r => r.initiatorType === 'img').length
                };
            }
            """
        )
        metrics.update(resource_counts)
        
    except Exception as e:
        logger = get_logger(__name__)
        logger.warning(f"Failed to get performance metrics: {str(e)}")
    
    return metrics


# =====================================================
# Cleanup Function
# =====================================================

async def cleanup():
    """Clean up all browser resources."""
    pool = get_browser_pool()
    await pool.close_all()


# =====================================================
# Public Interface
# =====================================================

# Export main functions
__all__ = [
    'render_page',
    'render_page_light',
    'RenderingResult',
    'cleanup'
]