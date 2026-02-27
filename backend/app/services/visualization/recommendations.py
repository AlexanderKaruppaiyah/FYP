"""
Enhanced Recommendation Engine

Responsible for:
- Generating prioritized UX improvement suggestions
- Using multi-factor analysis (scores + submetrics + domain)
- Providing actionable, specific recommendations
- Categorizing by UX dimension and impact
- Supporting confidence-based suggestions
- A/B testing suggestions
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Enums and Data Classes
# =====================================================

class Priority(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class Category(Enum):
    STRUCTURAL = "structural"
    VISUAL = "visual"
    CONTENT = "content"
    NAVIGATION = "navigation"
    ACCESSIBILITY = "accessibility"
    PERFORMANCE = "performance"
    MOBILE = "mobile"
    CONVERSION = "conversion"


@dataclass
class Recommendation:
    """Structured recommendation with metadata."""
    
    message: str
    priority: Priority
    category: Category
    score_impact: float  # Estimated impact on score (0-1)
    confidence: float  # Confidence in this recommendation
    actionable_steps: List[str] = field(default_factory=list)
    code_snippet: Optional[str] = None
    references: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'message': self.message,
            'priority': self.priority.value,
            'category': self.category.value,
            'score_impact': self.score_impact,
            'confidence': self.confidence,
            'actionable_steps': self.actionable_steps,
            'code_snippet': self.code_snippet,
            'references': self.references
        }


@dataclass
class RecommendationResult:
    """Complete recommendation result."""
    
    recommendations: List[Recommendation]
    summary: Dict[str, Any]
    top_priorities: List[str]
    quick_wins: List[Recommendation]
    domain_specific: List[Recommendation]
    processing_time_ms: float = 0.0


# =====================================================
# Recommendation Rules Database
# =====================================================

class RecommendationRules:
    """Database of recommendation rules."""
    
    # Thresholds for different score levels
    THRESHOLDS = {
        'critical': 0.3,
        'poor': 0.5,
        'average': 0.7,
        'good': 0.85
    }
    
    # General recommendations by category and severity
    GENERAL_RULES = [
        # Structural issues
        {
            'condition': lambda s, t, sem, d: s < 0.3,
            'priority': Priority.CRITICAL,
            'category': Category.STRUCTURAL,
            'message': "Critical layout issues detected. The page structure is too complex or broken.",
            'impact': 0.3,
            'steps': [
                "Audit your HTML structure for proper nesting",
                "Reduce DOM depth (aim for < 10 levels)",
                "Ensure main content is directly accessible"
            ],
            'code': "<!-- Use semantic HTML5 elements -->\n<header>...<nav>...</nav></header>\n<main>...</main>\n<footer>...</footer>"
        },
        {
            'condition': lambda s, t, sem, d: 0.3 <= s < 0.5,
            'priority': Priority.HIGH,
            'category': Category.STRUCTURAL,
            'message': "Layout hierarchy needs simplification. Reduce nested elements and improve structure.",
            'impact': 0.2,
            'steps': [
                "Flatten your DOM structure where possible",
                "Use CSS Grid/Flexbox instead of nested tables/divs",
                "Limit heading depth (don't skip from h1 to h4)"
            ]
        },
        {
            'condition': lambda s, t, sem, d: s < 0.5 and s > 0.3,
            'priority': Priority.MEDIUM,
            'category': Category.STRUCTURAL,
            'message': "Consider simplifying your page structure for better usability.",
            'impact': 0.1,
            'steps': [
                "Group related content in sections",
                "Use consistent spacing and alignment",
                "Ensure visual hierarchy matches content importance"
            ]
        },
        
        # Tabular/Interaction issues
        {
            'condition': lambda s, t, sem, d: t < 0.3,
            'priority': Priority.CRITICAL,
            'category': Category.NAVIGATION,
            'message': "Navigation is severely cluttered or confusing. Users may struggle to find key actions.",
            'impact': 0.25,
            'steps': [
                "Audit all navigation elements (links, buttons, menus)",
                "Reduce number of primary navigation items (aim for 5-7)",
                "Ensure consistent navigation across pages"
            ]
        },
        {
            'condition': lambda s, t, sem, d: 0.3 <= t < 0.5,
            'priority': Priority.HIGH,
            'category': Category.NAVIGATION,
            'message': "Interaction density is high. Too many interactive elements compete for attention.",
            'impact': 0.15,
            'steps': [
                "Group related actions together",
                "Use progressive disclosure for advanced options",
                "Consider consolidating duplicate navigation paths"
            ]
        },
        {
            'condition': lambda s, t, sem, d: t < 0.5 and 'form' in d.lower(),
            'priority': Priority.HIGH,
            'category': Category.CONVERSION,
            'message': "Forms may be too complex. Simplify form fields and improve layout.",
            'impact': 0.2,
            'steps': [
                "Reduce number of form fields (aim for 5-7 max)",
                "Use inline validation with clear error messages",
                "Group related fields and use progressive disclosure"
            ]
        },
        
        # Semantic/Content issues
        {
            'condition': lambda s, t, sem, d: sem < 0.3,
            'priority': Priority.CRITICAL,
            'category': Category.CONTENT,
            'message': "Content clarity is critically low. Users may not understand your message.",
            'impact': 0.25,
            'steps': [
                "Rewrite content for clarity and conciseness",
                "Use bullet points and short paragraphs",
                "Ensure key messages appear above the fold"
            ]
        },
        {
            'condition': lambda s, t, sem, d: 0.3 <= sem < 0.5,
            'priority': Priority.HIGH,
            'category': Category.CONTENT,
            'message": "Improve content readability. Use simpler language and better formatting.",
            'impact': 0.15,
            'steps': [
                "Aim for 8th-grade reading level or lower",
                "Break long paragraphs into 2-3 sentences",
                "Use headings to structure content"
            ]
        }
    ]
    
    # Domain-specific recommendations
    DOMAIN_RULES = {
        "ecommerce": [
            {
                'condition': lambda s, t, sem, d: s < 0.6,
                'priority': Priority.HIGH,
                'category': Category.CONVERSION,
                'message': "Product layout may hinder conversions. Ensure products are easy to scan.",
                'impact': 0.2,
                'steps': [
                    "Use grid layout for product listings",
                    "Include high-quality product images",
                    "Make Add to Cart buttons prominent"
                ]
            },
            {
                'condition': lambda s, t, sem, d: t < 0.6,
                'priority': Priority.HIGH,
                'category': Category.CONVERSION,
                'message': "Checkout process may have friction. Simplify and reduce steps.",
                'impact': 0.25,
                'steps': [
                    "Show progress indicator during checkout",
                    "Offer guest checkout option",
                    "Auto-fill information where possible"
                ],
                'references': ["Baymard Institute checkout optimization"]
            },
            {
                'condition': lambda s, t, sem, d: True,  # Always suggest for ecommerce
                'priority': Priority.MEDIUM,
                'category': Category.CONVERSION,
                'message': "Add trust signals to increase conversion confidence.",
                'impact': 0.1,
                'steps': [
                    "Display security badges near checkout",
                    "Show customer reviews and ratings",
                    "Include satisfaction guarantees"
                ]
            }
        ],
        
        "blog": [
            {
                'condition': lambda s, t, sem, d: s < 0.6,
                'priority': Priority.MEDIUM,
                'category': Category.CONTENT,
                'message': "Article layout could be improved for better readability.",
                'impact': 0.15,
                'steps': [
                    "Use wider line spacing (1.5-2)",
                    "Limit line length to 50-75 characters",
                    "Include relevant images every 2-3 paragraphs"
                ]
            },
            {
                'condition': lambda s, t, sem, d: sem < 0.6,
                'priority': Priority.HIGH,
                'category': Category.CONTENT,
                'message': "Content engagement could be improved.",
                'impact': 0.2,
                'steps': [
                    "Start with a compelling hook",
                    "Use subheadings every 300 words",
                    "Include a clear call-to-action at the end"
                ]
            }
        ],
        
        "saas": [
            {
                'condition': lambda s, t, sem, d: s < 0.6,
                'priority': Priority.HIGH,
                'category': Category.CONVERSION,
                'message': "Dashboard layout may confuse new users.",
                'impact': 0.2,
                'steps': [
                    "Provide a guided tour for first-time users",
                    "Highlight key metrics prominently",
                    "Use progressive onboarding"
                ]
            },
            {
                'condition': lambda s, t, sem, d: t < 0.6,
                'priority': Priority.HIGH,
                'category': Category.CONVERSION,
                'message': "Feature discovery could be improved.",
                'impact': 0.15,
                'steps': [
                    "Use tooltips for complex features",
                    "Group related features together",
                    "Consider a feature library/documentation"
                ]
            }
        ],
        
        "education": [
            {
                'condition': lambda s, t, sem, d: s < 0.6,
                'priority': Priority.HIGH,
                'category': Category.CONTENT,
                'message': "Course structure may be hard to follow.",
                'impact': 0.2,
                'steps': [
                    "Show clear progression through modules",
                    "Use consistent formatting for lessons",
                    "Include progress indicators"
                ]
            },
            {
                'condition': lambda s, t, sem, d: sem < 0.6,
                'priority': Priority.HIGH,
                'category': Category.CONTENT,
                'message': "Learning content could be more engaging.",
                'impact': 0.2,
                'steps": [
                    "Break content into bite-sized chunks",
                    "Include interactive quizzes",
                    "Use real-world examples"
                ]
            }
        ],
        
        "news": [
            {
                'condition': lambda s, t, sem, d: s < 0.6,
                'priority': Priority.MEDIUM,
                'category': Category.CONTENT,
                'message': "Article layout needs improvement for quick scanning.",
                'impact': 0.15,
                'steps': [
                    "Use larger headlines",
                    "Include article summaries",
                    "Highlight breaking news"
                ]
            },
            {
                'condition': lambda s, t, sem, d: t < 0.6,
                'priority': Priority.HIGH,
                'category': Category.NAVIGATION,
                'message': "Navigation between articles could be smoother.",
                'impact': 0.15,
                'steps': [
                    "Add 'Next Article' and 'Previous Article' buttons",
                    "Show related articles at the end",
                    "Use infinite scroll carefully"
                ]
            }
        ]
    }
    
    # Accessibility recommendations
    ACCESSIBILITY_RULES = [
        {
            'condition': lambda has_alt_missing, has_label_missing, has_aria: has_alt_missing > 0,
            'priority': Priority.HIGH,
            'category': Category.ACCESSIBILITY,
            'message': "Add alt text to images for screen reader users.",
            'impact': 0.15,
            'steps': [
                "Add descriptive alt text to all images",
                "Use empty alt='' for decorative images",
                "Ensure alt text conveys image purpose"
            ],
            'code': '<img src="product.jpg" alt="Red running shoes on grass">'
        },
        {
            'condition': lambda has_alt_missing, has_label_missing, has_aria: has_label_missing > 0,
            'priority': Priority.HIGH,
            'category': Category.ACCESSIBILITY,
            'message': "Add labels to form inputs for better accessibility.",
            'impact': 0.15,
            'steps': [
                "Use <label> elements for all form inputs",
                "Or use aria-label for icon-only buttons",
                "Ensure labels are descriptive"
            ],
            'code': '<label for="email">Email address:</label>\n<input type="email" id="email">'
        },
        {
            'condition': lambda has_alt_missing, has_label_missing, has_aria: has_aria == 0,
            'priority': Priority.MEDIUM,
            'category': Category.ACCESSIBILITY,
            'message': "Consider adding ARIA landmarks for better screen reader navigation.",
            'impact': 0.1,
            'steps': [
                "Add role='main' to main content",
                "Use role='navigation' for menus",
                "Add skip-to-content links"
            ]
        }
    ]
    
    # Mobile-specific recommendations
    MOBILE_RULES = [
        {
            'condition': lambda touch_targets, viewport, fonts: touch_targets < 0.7,
            'priority': Priority.HIGH,
            'category': Category.MOBILE,
            'message': "Touch targets are too small for mobile users.",
            'impact': 0.2,
            'steps': [
                "Ensure buttons are at least 44x44px",
                "Add padding to increase tap area",
                "Space interactive elements apart"
            ],
            'code': '.button {\n  min-width: 44px;\n  min-height: 44px;\n  padding: 12px;\n}'
        },
        {
            'condition': lambda touch_targets, viewport, fonts: not viewport,
            'priority': Priority.HIGH,
            'category': Category.MOBILE,
            'message': "Viewport meta tag is missing. Mobile display may be broken.",
            'impact': 0.25,
            'steps': [
                "Add viewport meta tag to head",
                "Set width=device-width",
                "Set initial-scale=1"
            ],
            'code': '<meta name="viewport" content="width=device-width, initial-scale=1">'
        },
        {
            'condition': lambda touch_targets, viewport, fonts: fonts < 0.7,
            'priority': Priority.MEDIUM,
            'category': Category.MOBILE,
            'message': "Font sizes may be too small on mobile.",
            'impact': 0.15,
            'steps': [
                "Use minimum 16px font size for body text",
                "Use relative units (rem) instead of px",
                "Test on actual mobile devices"
            ]
        }
    ]
    
    # Performance recommendations
    PERFORMANCE_RULES = [
        {
            'condition': lambda load_time, page_size: load_time > 3000,
            'priority': Priority.HIGH,
            'category': Category.PERFORMANCE,
            'message': "Page load time is too slow (>3s). Users may leave.",
            'impact': 0.3,
            'steps': [
                "Optimize and compress images",
                "Minify CSS and JavaScript",
                "Enable browser caching",
                "Use a CDN"
            ]
        },
        {
            'condition': lambda load_time, page_size: page_size > 2000,
            'priority': Priority.MEDIUM,
            'category': Category.PERFORMANCE,
            'message': "Page size is large (>2MB). Consider optimization.",
            'impact': 0.2,
            'steps': [
                "Compress images with tools like TinyPNG",
                "Use modern image formats (WebP)",
                "Lazy load below-the-fold images"
            ]
        }
    ]


# =====================================================
# Enhanced Recommendation Engine
# =====================================================

class RecommendationEngine:
    """Main engine for generating UX recommendations."""
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self.rules = RecommendationRules()
    
    def generate(
        self,
        structural_score: float,
        tabular_score: float,
        semantic_score: float,
        domain: str,
        domain_confidence: float = 1.0,
        component_scores: Optional[Dict[str, Dict[str, float]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        max_recommendations: int = 10,
        min_impact: float = 0.05
    ) -> RecommendationResult:
        """
        Generate prioritized UX recommendations.
        
        Args:
            structural_score: Overall structural score
            tabular_score: Overall tabular score
            semantic_score: Overall semantic score
            domain: Predicted domain
            domain_confidence: Confidence in domain prediction
            component_scores: Detailed component scores
            metadata: Additional metadata (load time, page size, etc.)
            max_recommendations: Maximum number to return
            min_impact: Minimum impact score to include
            
        Returns:
            RecommendationResult with prioritized recommendations
        """
        
        with PerformanceLogger(self.logger, "generate_recommendations"):
            
            recommendations = []
            
            # 1. Add general recommendations based on scores
            recommendations.extend(self._get_general_recommendations(
                structural_score, tabular_score, semantic_score, domain
            ))
            
            # 2. Add domain-specific recommendations
            recommendations.extend(self._get_domain_recommendations(
                domain, structural_score, tabular_score, semantic_score, domain_confidence
            ))
            
            # 3. Add accessibility recommendations if we have the data
            if component_scores and 'accessibility' in component_scores:
                recommendations.extend(self._get_accessibility_recommendations(
                    component_scores['accessibility']
                ))
            
            # 4. Add mobile recommendations if we have the data
            if metadata:
                recommendations.extend(self._get_mobile_recommendations(metadata))
                recommendations.extend(self._get_performance_recommendations(metadata))
            
            # 5. Add positive reinforcement for good scores
            if all(s > 0.75 for s in [structural_score, tabular_score, semantic_score]):
                recommendations.append(self._get_positive_reinforcement())
            
            # Deduplicate and prioritize
            recommendations = self._deduplicate_recommendations(recommendations)
            recommendations = self._prioritize_recommendations(recommendations)
            
            # Filter by impact
            recommendations = [r for r in recommendations if r.score_impact >= min_impact]
            
            # Limit to max_recommendations
            if len(recommendations) > max_recommendations:
                recommendations = recommendations[:max_recommendations]
            
            # Identify quick wins (high impact, low effort)
            quick_wins = [r for r in recommendations if r.priority in [Priority.HIGH, Priority.CRITICAL] and r.score_impact > 0.15][:3]
            
            # Generate summary
            summary = self._generate_summary(recommendations, structural_score, tabular_score, semantic_score)
            
            # Get top priorities
            top_priorities = [r.message for r in recommendations[:3]]
            
            self.logger.info(f"Generated {len(recommendations)} recommendations")
            
            return RecommendationResult(
                recommendations=recommendations,
                summary=summary,
                top_priorities=top_priorities,
                quick_wins=quick_wins,
                domain_specific=[r for r in recommendations if r.category in [Category.CONVERSION, Category.NAVIGATION]]
            )
    
    def _get_general_recommendations(
        self,
        structural: float,
        tabular: float,
        semantic: float,
        domain: str
    ) -> List[Recommendation]:
        """Get general recommendations based on scores."""
        
        recommendations = []
        
        for rule in self.rules.GENERAL_RULES:
            if rule['condition'](structural, tabular, semantic, domain):
                rec = Recommendation(
                    message=rule['message'],
                    priority=rule['priority'],
                    category=rule['category'],
                    score_impact=rule['impact'],
                    confidence=0.8,  # General rules have good confidence
                    actionable_steps=rule.get('steps', []),
                    code_snippet=rule.get('code')
                )
                recommendations.append(rec)
        
        return recommendations
    
    def _get_domain_recommendations(
        self,
        domain: str,
        structural: float,
        tabular: float,
        semantic: float,
        confidence: float
    ) -> List[Recommendation]:
        """Get domain-specific recommendations."""
        
        recommendations = []
        
        if domain in self.rules.DOMAIN_RULES:
            for rule in self.rules.DOMAIN_RULES[domain]:
                if rule['condition'](structural, tabular, semantic, domain):
                    rec = Recommendation(
                        message=rule['message'],
                        priority=rule['priority'],
                        category=rule['category'],
                        score_impact=rule['impact'],
                        confidence=confidence * 0.9,  # Scale by domain confidence
                        actionable_steps=rule.get('steps', []),
                        references=rule.get('references', [])
                    )
                    recommendations.append(rec)
        
        return recommendations
    
    def _get_accessibility_recommendations(
        self,
        accessibility_scores: Dict[str, float]
    ) -> List[Recommendation]:
        """Get accessibility recommendations."""
        
        recommendations = []
        
        has_alt_missing = accessibility_scores.get('alt_missing', 0)
        has_label_missing = accessibility_scores.get('label_missing', 0)
        has_aria = accessibility_scores.get('aria_elements', 0)
        
        for rule in self.rules.ACCESSIBILITY_RULES:
            if rule['condition'](has_alt_missing, has_label_missing, has_aria):
                rec = Recommendation(
                    message=rule['message'],
                    priority=rule['priority'],
                    category=rule['category'],
                    score_impact=rule['impact'],
                    confidence=0.9,
                    actionable_steps=rule.get('steps', []),
                    code_snippet=rule.get('code')
                )
                recommendations.append(rec)
        
        return recommendations
    
    def _get_mobile_recommendations(
        self,
        metadata: Dict[str, Any]
    ) -> List[Recommendation]:
        """Get mobile-specific recommendations."""
        
        recommendations = []
        
        touch_targets = metadata.get('touch_target_size_adequate', 1.0)
        viewport = metadata.get('viewport_configured', True)
        fonts = metadata.get('font_size_adequate', 1.0)
        
        for rule in self.rules.MOBILE_RULES:
            if rule['condition'](touch_targets, viewport, fonts):
                rec = Recommendation(
                    message=rule['message'],
                    priority=rule['priority'],
                    category=rule['category'],
                    score_impact=rule['impact'],
                    confidence=0.85,
                    actionable_steps=rule.get('steps', []),
                    code_snippet=rule.get('code')
                )
                recommendations.append(rec)
        
        return recommendations
    
    def _get_performance_recommendations(
        self,
        metadata: Dict[str, Any]
    ) -> List[Recommendation]:
        """Get performance recommendations."""
        
        recommendations = []
        
        load_time = metadata.get('load_time_ms', 0)
        page_size = metadata.get('page_size_kb', 0)
        
        for rule in self.rules.PERFORMANCE_RULES:
            if rule['condition'](load_time, page_size):
                rec = Recommendation(
                    message=rule['message'],
                    priority=rule['priority'],
                    category=rule['category'],
                    score_impact=rule['impact'],
                    confidence=0.9,
                    actionable_steps=rule.get('steps', [])
                )
                recommendations.append(rec)
        
        return recommendations
    
    def _get_positive_reinforcement(self) -> Recommendation:
        """Get positive reinforcement for good UX."""
        return Recommendation(
            message="Overall UX quality is excellent! Focus on micro-interactions and animations to enhance delight.",
            priority=Priority.INFO,
            category=Category.VISUAL,
            score_impact=0.05,
            confidence=0.95,
            actionable_steps=[
                "Add subtle hover effects to interactive elements",
                "Consider micro-interactions for feedback",
                "Test with real users for qualitative insights"
            ]
        )
    
    def _deduplicate_recommendations(
        self,
        recommendations: List[Recommendation]
    ) -> List[Recommendation]:
        """Remove duplicate recommendations."""
        
        seen_messages = set()
        unique = []
        
        for rec in recommendations:
            # Normalize message for comparison
            norm_message = rec.message.lower().strip()
            if norm_message not in seen_messages:
                seen_messages.add(norm_message)
                unique.append(rec)
        
        return unique
    
    def _prioritize_recommendations(
        self,
        recommendations: List[Recommendation]
    ) -> List[Recommendation]:
        """Sort recommendations by priority and impact."""
        
        priority_order = {
            Priority.CRITICAL: 0,
            Priority.HIGH: 1,
            Priority.MEDIUM: 2,
            Priority.LOW: 3,
            Priority.INFO: 4
        }
        
        return sorted(
            recommendations,
            key=lambda r: (priority_order[r.priority], -r.score_impact)
        )
    
    def _generate_summary(
        self,
        recommendations: List[Recommendation],
        structural: float,
        tabular: float,
        semantic: float
    ) -> Dict[str, Any]:
        """Generate summary of recommendations."""
        
        # Count by priority
        priority_counts = {}
        for priority in Priority:
            count = sum(1 for r in recommendations if r.priority == priority)
            if count > 0:
                priority_counts[priority.value] = count
        
        # Count by category
        category_counts = {}
        for rec in recommendations:
            category_counts[rec.category.value] = category_counts.get(rec.category.value, 0) + 1
        
        # Overall assessment
        avg_score = (structural + tabular + semantic) / 3
        if avg_score >= 0.8:
            assessment = "Excellent"
        elif avg_score >= 0.6:
            assessment = "Good"
        elif avg_score >= 0.4:
            assessment = "Fair"
        else:
            assessment = "Poor"
        
        return {
            'total_recommendations': len(recommendations),
            'by_priority': priority_counts,
            'by_category': category_counts,
            'overall_assessment': assessment,
            'average_score': avg_score,
            'has_critical_issues': Priority.CRITICAL.value in priority_counts
        }


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def generate_recommendations(
    structural_score: float,
    tabular_score: float,
    semantic_score: float,
    domain: str
) -> List[str]:
    """
    Legacy function for backward compatibility.
    
    Returns list of recommendation strings.
    """
    engine = get_engine()
    result = engine.generate(
        structural_score,
        tabular_score,
        semantic_score,
        domain,
        max_recommendations=10
    )
    return [r.message for r in result.recommendations]


# =====================================================
# Enhanced Recommendation Functions
# =====================================================

def generate_recommendations_enhanced(
    structural_score: float,
    tabular_score: float,
    semantic_score: float,
    domain: str,
    domain_confidence: float = 1.0,
    component_scores: Optional[Dict[str, Dict[str, float]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    max_recommendations: int = 10
) -> RecommendationResult:
    """
    Enhanced recommendation generation with detailed results.
    """
    engine = get_engine()
    return engine.generate(
        structural_score,
        tabular_score,
        semantic_score,
        domain,
        domain_confidence,
        component_scores,
        metadata,
        max_recommendations
    )


def get_quick_wins(
    structural_score: float,
    tabular_score: float,
    semantic_score: float,
    domain: str
) -> List[Dict[str, Any]]:
    """
    Get only high-impact, easy-to-implement recommendations.
    """
    engine = get_engine()
    result = engine.generate(
        structural_score,
        tabular_score,
        semantic_score,
        domain,
        max_recommendations=5
    )
    
    quick_wins = [
        {
            'message': r.message,
            'impact': r.score_impact,
            'steps': r.actionable_steps
        }
        for r in result.quick_wins
    ]
    
    return quick_wins


def get_ux_summary(
    structural_score: float,
    tabular_score: float,
    semantic_score: float
) -> Dict[str, Any]:
    """
    Get a summary of UX quality without full recommendations.
    """
    avg_score = (structural_score + tabular_score + semantic_score) / 3
    
    if avg_score >= 0.8:
        grade = "A"
        description = "Excellent UX - users should have a smooth experience"
    elif avg_score >= 0.7:
        grade = "B"
        description = "Good UX - minor improvements could enhance experience"
    elif avg_score >= 0.6:
        grade = "C"
        description = "Average UX - several areas need attention"
    elif avg_score >= 0.5:
        grade = "D"
        description = "Below average UX - users may experience friction"
    else:
        grade = "F"
        description = "Poor UX - immediate improvements needed"
    
    return {
        'overall_score': avg_score,
        'grade': grade,
        'description': description,
        'component_scores': {
            'structural': structural_score,
            'tabular': tabular_score,
            'semantic': semantic_score
        }
    }


# =====================================================
# Singleton instance
# =====================================================

_default_engine: Optional[RecommendationEngine] = None


def get_engine() -> RecommendationEngine:
    """Get or create default recommendation engine."""
    global _default_engine
    if _default_engine is None:
        _default_engine = RecommendationEngine()
    return _default_engine