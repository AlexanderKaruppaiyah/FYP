"""
Enhanced DOM to Graph Converter

Responsible for:
- Converting DOM nodes into rich PyTorch Geometric graph
- Creating comprehensive node features (structural, positional, semantic)
- Creating multiple edge types (parent-child, sibling, adjacency)
- Adding graph-level features
- Supporting batched graphs for training
"""

from typing import List, Dict, Any, Optional, Tuple
import torch
import numpy as np
from torch_geometric.data import Data, Batch
from collections import defaultdict
import math

from app.core.logger import get_logger, PerformanceLogger


# =====================================================
# Configuration
# =====================================================

class GraphConfig:
    """Configuration for graph building."""
    
    # Tag vocabulary (expanded)
    TAG_VOCAB = {
        # Structure
        "div": 0, "section": 1, "article": 2, "nav": 3,
        "header": 4, "footer": 5, "main": 6, "aside": 7,
        
        # Interactive
        "button": 8, "a": 9, "input": 10, "form": 11,
        "textarea": 12, "select": 13, "option": 14, "label": 15,
        "datalist": 16, "fieldset": 17, "legend": 18,
        
        # Media
        "img": 19, "picture": 20, "figure": 21, "figcaption": 22,
        "video": 23, "audio": 24, "source": 25, "track": 26,
        "canvas": 27, "svg": 28,
        
        # Lists
        "ul": 29, "ol": 30, "li": 31, "dl": 32, "dt": 33, "dd": 34,
        
        # Text
        "p": 35, "span": 36, "strong": 37, "em": 38, "b": 39,
        "i": 40, "u": 41, "small": 42, "mark": 43, "del": 44,
        "ins": 45, "sub": 46, "sup": 47,
        
        # Headings
        "h1": 48, "h2": 49, "h3": 50, "h4": 51, "h5": 52, "h6": 53,
        
        # Tables
        "table": 54, "thead": 55, "tbody": 56, "tfoot": 57,
        "tr": 58, "td": 59, "th": 60, "caption": 61,
        
        # Forms
        "progress": 62, "meter": 63, "output": 64,
        
        # Semantic
        "time": 65, "address": 66, "blockquote": 67,
        "details": 68, "summary": 69, "dialog": 70,
        "menu": 71, "menuitem": 72,
    }
    
    # Edge types
    EDGE_TYPES = {
        'parent_child': 0,
        'sibling': 1,
        'adjacent': 2,  # Next sibling
    }
    
    # Node feature dimensions
    NODE_FEATURE_DIMS = {
        'tag_embedding': 32,  # Learned embedding
        'structural': 16,      # Structural features
        'positional': 12,      # Positional encoding
        'semantic': 24,        # Semantic features
        'visual': 16,          # Visual features
    }
    
    # Maximum number of nodes before warning
    MAX_NODES_WARNING = 5000
    
    # Whether to add self-loops
    ADD_SELF_LOOPS = True
    
    # Whether to add reverse edges
    ADD_REVERSE_EDGES = True


# =====================================================
# Data Classes
# =====================================================

@dataclass
class GraphResult:
    """Result of graph building with metadata."""
    
    graph: Data
    node_count: int
    edge_count: int
    edge_types: Dict[str, int]
    avg_degree: float
    density: float
    has_isolated_nodes: bool
    max_depth: int
    graph_features: Dict[str, float]
    processing_time_ms: float
    warnings: List[str] = field(default_factory=list)


# =====================================================
# Enhanced DOM to Graph Converter
# =====================================================

class DOMToGraphConverter:
    """Main class for converting DOM to graph."""
    
    def __init__(self, config: GraphConfig = None):
        self.logger = get_logger(__name__)
        self.config = config or GraphConfig()
        
        # Precompute tag vocab size
        self.vocab_size = len(self.config.TAG_VOCAB)
    
    def convert(
        self,
        nodes: List[Dict[str, Any]],
        layout_features: Optional[Dict[str, float]] = None,
        add_positional_encoding: bool = True,
        add_semantic_features: bool = True,
        add_visual_features: bool = False  # Requires computed styles
    ) -> GraphResult:
        """
        Convert DOM nodes to PyTorch Geometric graph.
        
        Args:
            nodes: Filtered DOM nodes with features
            layout_features: Optional layout features from previous step
            add_positional_encoding: Add Laplacian positional encoding
            add_semantic_features: Add semantic features from text
            add_visual_features: Add visual features (requires styles)
            
        Returns:
            GraphResult with graph and metadata
        """
        
        with PerformanceLogger(self.logger, "dom_to_graph"):
            
            if not nodes:
                return self._get_empty_result()
            
            # Check node count warning
            warnings = []
            if len(nodes) > self.config.MAX_NODES_WARNING:
                warnings.append(f"Large graph: {len(nodes)} nodes")
            
            # Create node index mapping
            id_to_idx = self._create_id_mapping(nodes)
            
            # Build node features
            node_features = self._build_node_features(
                nodes,
                id_to_idx,
                add_positional_encoding,
                add_semantic_features,
                add_visual_features
            )
            
            # Build edges (multiple types)
            edge_indices, edge_types = self._build_edges(nodes, id_to_idx)
            
            # Create PyG Data object
            x = torch.tensor(node_features, dtype=torch.float)
            
            # Concatenate all edges
            if edge_indices:
                edge_index = torch.cat(edge_indices, dim=1)
                edge_attr = torch.cat(edge_types, dim=0)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty((0,), dtype=torch.long)
            
            # Add self-loops if configured
            if self.config.ADD_SELF_LOOPS:
                self_loops = torch.arange(len(nodes)).repeat(2, 1)
                edge_index = torch.cat([edge_index, self_loops], dim=1)
                self_loop_types = torch.full((len(nodes),), -1, dtype=torch.long)
                edge_attr = torch.cat([edge_attr, self_loop_types])
            
            graph = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                num_nodes=len(nodes)
            )
            
            # Add graph-level features
            graph_features = self._compute_graph_features(
                graph,
                nodes,
                layout_features
            )
            
            # Add to graph object
            for key, value in graph_features.items():
                if isinstance(value, torch.Tensor):
                    graph[key] = value
                else:
                    graph[key] = torch.tensor([value], dtype=torch.float)
            
            # Compute statistics
            stats = self._compute_statistics(graph, edge_indices)
            
            self.logger.info(
                f"Graph built: {stats.node_count} nodes, {stats.edge_count} edges, "
                f"avg degree: {stats.avg_degree:.2f}"
            )
            
            return GraphResult(
                graph=graph,
                node_count=stats.node_count,
                edge_count=stats.edge_count,
                edge_types={
                    name: edge_indices[i].shape[1]
                    for i, name in enumerate(self.config.EDGE_TYPES.keys())
                    if i < len(edge_indices)
                },
                avg_degree=stats.avg_degree,
                density=stats.density,
                has_isolated_nodes=stats.has_isolated_nodes,
                max_depth=stats.max_depth,
                graph_features=graph_features,
                processing_time_ms=0.0,
                warnings=warnings
            )
    
    def _create_id_mapping(self, nodes: List[Dict]) -> Dict[int, int]:
        """Create mapping from DOM node ID to graph index."""
        return {node['id']: idx for idx, node in enumerate(nodes)}
    
    def _build_node_features(
        self,
        nodes: List[Dict],
        id_to_idx: Dict[int, int],
        add_positional: bool,
        add_semantic: bool,
        add_visual: bool
    ) -> np.ndarray:
        """Build comprehensive node features."""
        
        feature_list = []
        
        for node in nodes:
            features = []
            
            # 1. Tag one-hot encoding
            tag = node.get('tag', '')
            tag_idx = self.config.TAG_VOCAB.get(tag, -1)
            tag_one_hot = [0] * self.vocab_size
            if tag_idx >= 0:
                tag_one_hot[tag_idx] = 1
            features.extend(tag_one_hot)
            
            # 2. Structural features
            depth = node.get('depth', 0)
            text_length = len(node.get('text', ''))
            has_children = any(
                child.get('parent_id') == node['id']
                for child in nodes
            )
            
            # Normalize features
            depth_norm = depth / 20.0  # Max expected depth
            text_length_norm = min(1.0, text_length / 500.0)
            
            features.extend([
                depth_norm,
                text_length_norm,
                1.0 if has_children else 0.0,
                1.0 if node.get('is_interactive', False) else 0.0,
                1.0 if node.get('is_heading', False) else 0.0,
                1.0 if node.get('is_link', False) else 0.0,
                1.0 if node.get('is_form_element', False) else 0.0,
            ])
            
            # 3. Attribute-based features
            attrs = node.get('attributes', {})
            features.extend([
                1.0 if 'id' in attrs else 0.0,
                min(1.0, len(attrs.get('class', [])) / 10.0) if isinstance(attrs.get('class'), list) else 0.0,
                1.0 if 'role' in attrs else 0.0,
                1.0 if any(k.startswith('aria-') for k in attrs) else 0.0,
                1.0 if 'data-' in str(attrs) else 0.0,
            ])
            
            # 4. Text-based features (if semantic enabled)
            if add_semantic:
                text = node.get('text', '')
                features.extend([
                    min(1.0, len(text.split()) / 50.0),  # Word count
                    1.0 if any(c.isupper() for c in text) else 0.0,  # Has uppercase
                    1.0 if any(c.isdigit() for c in text) else 0.0,  # Has digits
                ])
            
            # 5. Visual features (if available)
            if add_visual and 'styles' in node:
                styles = node.get('styles', {})
                font_size = self._parse_font_size(styles.get('font-size', '16px'))
                features.extend([
                    min(1.0, font_size / 32.0),
                    1.0 if styles.get('font-weight') == 'bold' else 0.0,
                    1.0 if styles.get('text-decoration') == 'underline' else 0.0,
                ])
            
            # 6. Positional encoding (added later if requested)
            # We'll add this as separate features
            
            feature_list.append(features)
        
        # Convert to numpy array
        features_array = np.array(feature_list, dtype=np.float32)
        
        # Add positional encoding if requested
        if add_positional:
            pos_encoding = self._compute_positional_encoding(nodes, id_to_idx)
            features_array = np.concatenate([features_array, pos_encoding], axis=1)
        
        return features_array
    
    def _build_edges(
        self,
        nodes: List[Dict],
        id_to_idx: Dict[int, int]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Build multiple types of edges.
        
        Returns:
            Tuple of (edge_indices list, edge_types list)
        """
        
        edge_indices = []
        edge_types = []
        
        # Group nodes by parent for sibling relationships
        children_by_parent = defaultdict(list)
        for node in nodes:
            parent_id = node.get('parent_id', -1)
            if parent_id != -1:
                children_by_parent[parent_id].append(node['id'])
        
        # Sort children by DOM order (approximated by node index)
        for parent_id in children_by_parent:
            children_by_parent[parent_id].sort(
                key=lambda child_id: id_to_idx.get(child_id, 0)
            )
        
        # Collect edges
        parent_child_edges = []
        sibling_edges = []
        adjacent_edges = []
        
        for node in nodes:
            node_id = node['id']
            node_idx = id_to_idx.get(node_id)
            
            if node_idx is None:
                continue
            
            # Parent-child edges
            parent_id = node.get('parent_id', -1)
            if parent_id != -1 and parent_id in id_to_idx:
                parent_idx = id_to_idx[parent_id]
                parent_child_edges.append([parent_idx, node_idx])
                
                # Add reverse edge if configured
                if self.config.ADD_REVERSE_EDGES:
                    parent_child_edges.append([node_idx, parent_idx])
            
            # Sibling and adjacent edges
            parent_id = node.get('parent_id', -1)
            if parent_id in children_by_parent:
                siblings = children_by_parent[parent_id]
                if len(siblings) > 1:
                    # Find position of current node
                    try:
                        pos = siblings.index(node_id)
                        
                        # Adjacent sibling (next)
                        if pos < len(siblings) - 1:
                            next_id = siblings[pos + 1]
                            if next_id in id_to_idx:
                                next_idx = id_to_idx[next_id]
                                adjacent_edges.append([node_idx, next_idx])
                        
                        # Previous sibling (for reverse)
                        if pos > 0 and self.config.ADD_REVERSE_EDGES:
                            prev_id = siblings[pos - 1]
                            if prev_id in id_to_idx:
                                prev_idx = id_to_idx[prev_id]
                                adjacent_edges.append([node_idx, prev_idx])
                        
                        # All siblings (for full connectivity)
                        for i, sibling_id in enumerate(siblings):
                            if i != pos and sibling_id in id_to_idx:
                                sibling_idx = id_to_idx[sibling_id]
                                sibling_edges.append([node_idx, sibling_idx])
                    except ValueError:
                        pass
        
        # Convert to tensors with edge types
        if parent_child_edges:
            edge_indices.append(torch.tensor(parent_child_edges, dtype=torch.long).t())
            edge_types.append(torch.full((len(parent_child_edges),), 
                                        self.config.EDGE_TYPES['parent_child'], 
                                        dtype=torch.long))
        
        if sibling_edges:
            edge_indices.append(torch.tensor(sibling_edges, dtype=torch.long).t())
            edge_types.append(torch.full((len(sibling_edges),), 
                                        self.config.EDGE_TYPES['sibling'], 
                                        dtype=torch.long))
        
        if adjacent_edges:
            edge_indices.append(torch.tensor(adjacent_edges, dtype=torch.long).t())
            edge_types.append(torch.full((len(adjacent_edges),), 
                                        self.config.EDGE_TYPES['adjacent'], 
                                        dtype=torch.long))
        
        return edge_indices, edge_types
    
    def _compute_positional_encoding(
        self,
        nodes: List[Dict],
        id_to_idx: Dict[int, int]
    ) -> np.ndarray:
        """
        Compute Laplacian positional encoding for nodes.
        
        This helps the GNN understand the node's position in the graph.
        """
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigsh
        
        n = len(nodes)
        if n < 2:
            return np.zeros((n, 8))  # Return zeros if too small
        
        # Build adjacency matrix
        row, col = [], []
        for node in nodes:
            node_id = node['id']
            node_idx = id_to_idx.get(node_id)
            
            if node_idx is None:
                continue
            
            # Parent-child edges
            parent_id = node.get('parent_id', -1)
            if parent_id != -1 and parent_id in id_to_idx:
                parent_idx = id_to_idx[parent_id]
                row.extend([node_idx, parent_idx])
                col.extend([parent_idx, node_idx])
        
        if not row:  # No edges
            return np.zeros((n, 8))
        
        # Create adjacency matrix
        adj = csr_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
        
        # Compute degree matrix
        deg = np.array(adj.sum(axis=1)).flatten()
        deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0)
        deg_inv_sqrt_mat = csr_matrix((deg_inv_sqrt, (range(n), range(n))))
        
        # Compute normalized Laplacian
        laplacian = csr_matrix(np.eye(n)) - deg_inv_sqrt_mat @ adj @ deg_inv_sqrt_mat
        
        # Compute eigenvectors (smallest non-zero)
        try:
            k = min(8, n-1)
            eigenvalues, eigenvectors = eigsh(laplacian, k=k, which='SM')
            
            # Sort by eigenvalue
            idx = eigenvalues.argsort()
            pos_encoding = eigenvectors[:, idx]
            
            # Pad if we got fewer than 8
            if pos_encoding.shape[1] < 8:
                pad = np.zeros((n, 8 - pos_encoding.shape[1]))
                pos_encoding = np.hstack([pos_encoding, pad])
            
            return pos_encoding
            
        except Exception as e:
            self.logger.warning(f"Failed to compute positional encoding: {e}")
            return np.zeros((n, 8))
    
    def _compute_graph_features(
        self,
        graph: Data,
        nodes: List[Dict],
        layout_features: Optional[Dict[str, float]]
    ) -> Dict[str, float]:
        """Compute graph-level features."""
        
        features = {}
        
        # Basic graph statistics
        features['num_nodes'] = graph.num_nodes
        features['num_edges'] = graph.edge_index.shape[1]
        features['avg_degree'] = graph.edge_index.shape[1] / graph.num_nodes if graph.num_nodes > 0 else 0
        
        # Density
        max_edges = graph.num_nodes * (graph.num_nodes - 1)
        features['density'] = graph.edge_index.shape[1] / max_edges if max_edges > 0 else 0
        
        # Depth statistics from nodes
        depths = [node.get('depth', 0) for node in nodes]
        if depths:
            features['max_depth'] = max(depths)
            features['avg_depth'] = sum(depths) / len(depths)
            features['depth_variance'] = np.var(depths)
        
        # Interactive ratio
        interactive = sum(1 for node in nodes if node.get('is_interactive', False))
        features['interactive_ratio'] = interactive / len(nodes) if nodes else 0
        
        # Text coverage
        total_text = sum(len(node.get('text', '')) for node in nodes)
        features['text_coverage'] = total_text / len(nodes) if nodes else 0
        
        # Layout features from previous step
        if layout_features:
            features.update({
                f'layout_{k}': v
                for k, v in layout_features.items()
                if isinstance(v, (int, float))
            })
        
        return features
    
    def _compute_statistics(self, graph: Data, edge_indices: List[torch.Tensor]) -> 'GraphStats':
        """Compute graph statistics."""
        
        from collections import namedtuple
        GraphStats = namedtuple('GraphStats', 
                               ['node_count', 'edge_count', 'avg_degree', 
                                'density', 'has_isolated_nodes', 'max_depth'])
        
        node_count = graph.num_nodes
        edge_count = graph.edge_index.shape[1]
        
        # Compute degree
        if edge_count > 0:
            degree = torch.bincount(graph.edge_index[0], minlength=node_count)
            avg_degree = degree.float().mean().item()
            has_isolated = (degree == 0).any().item()
        else:
            avg_degree = 0
            has_isolated = True
        
        # Density
        max_edges = node_count * (node_count - 1)
        density = edge_count / max_edges if max_edges > 0 else 0
        
        return GraphStats(
            node_count=node_count,
            edge_count=edge_count,
            avg_degree=avg_degree,
            density=density,
            has_isolated_nodes=has_isolated,
            max_depth=0  # Will be filled from nodes
        )
    
    def _parse_font_size(self, font_size_str: str) -> float:
        """Parse font size string to pixels."""
        try:
            if font_size_str.endswith('px'):
                return float(font_size_str[:-2])
            elif font_size_str.endswith('em'):
                return float(font_size_str[:-2]) * 16  # Rough conversion
            elif font_size_str.endswith('rem'):
                return float(font_size_str[:-3]) * 16
            else:
                return 16  # Default
        except:
            return 16
    
    def _get_empty_result(self) -> GraphResult:
        """Return empty result for empty input."""
        empty_graph = Data(
            x=torch.empty((0, 1)),
            edge_index=torch.empty((2, 0), dtype=torch.long)
        )
        
        return GraphResult(
            graph=empty_graph,
            node_count=0,
            edge_count=0,
            edge_types={},
            avg_degree=0,
            density=0,
            has_isolated_nodes=False,
            max_depth=0,
            graph_features={},
            processing_time_ms=0.0,
            warnings=["Empty node list"]
        )
    
    def batch_graphs(self, graphs: List[Data]) -> Batch:
        """Batch multiple graphs for training."""
        return Batch.from_data_list(graphs)


# =====================================================
# Legacy Function (for backward compatibility)
# =====================================================

def build_graph(
    nodes: List[Dict[str, Any]],
    layout_features: Optional[Dict[str, float]] = None
) -> Data:
    """
    Legacy function for backward compatibility.
    
    Returns simple PyG Data object.
    """
    converter = DOMToGraphConverter()
    result = converter.convert(nodes, layout_features)
    return result.graph


# =====================================================
# Enhanced Graph Functions
# =====================================================

def build_graph_enhanced(
    nodes: List[Dict[str, Any]],
    layout_features: Optional[Dict[str, float]] = None,
    add_positional_encoding: bool = True,
    add_semantic_features: bool = True
) -> GraphResult:
    """
    Enhanced graph building with full result object.
    """
    converter = DOMToGraphConverter()
    return converter.convert(
        nodes,
        layout_features,
        add_positional_encoding=add_positional_encoding,
        add_semantic_features=add_semantic_features
    )


def get_graph_statistics(graph: Data) -> Dict[str, Any]:
    """Get comprehensive graph statistics."""
    
    stats = {
        'num_nodes': graph.num_nodes,
        'num_edges': graph.edge_index.shape[1],
        'has_edge_features': hasattr(graph, 'edge_attr'),
        'node_feature_dim': graph.x.shape[1] if hasattr(graph, 'x') else 0,
    }
    
    if graph.num_nodes > 0:
        # Degree distribution
        if graph.edge_index.shape[1] > 0:
            degree = torch.bincount(graph.edge_index[0], minlength=graph.num_nodes)
            stats.update({
                'min_degree': degree.min().item(),
                'max_degree': degree.max().item(),
                'avg_degree': degree.float().mean().item(),
                'std_degree': degree.float().std().item(),
                'isolated_nodes': (degree == 0).sum().item(),
            })
        
        # Density
        max_edges = graph.num_nodes * (graph.num_nodes - 1)
        stats['density'] = graph.edge_index.shape[1] / max_edges if max_edges > 0 else 0
    
    return stats


def visualize_graph(graph: Data, max_nodes: int = 100) -> Optional['nx.Graph']:
    """
    Convert to NetworkX graph for visualization.
    
    Args:
        graph: PyG Data object
        max_nodes: Maximum nodes to include (for large graphs)
        
    Returns:
        NetworkX graph or None if conversion fails
    """
    try:
        import networkx as nx
        from torch_geometric.utils import to_networkx
        
        # Sample if too large
        if graph.num_nodes > max_nodes:
            # Simple random sampling
            perm = torch.randperm(graph.num_nodes)[:max_nodes]
            sub_graph = graph.subgraph(perm)
            return to_networkx(sub_graph, to_undirected=True)
        
        return to_networkx(graph, to_undirected=True)
        
    except ImportError:
        return None
    except Exception as e:
        get_logger(__name__).warning(f"Failed to visualize graph: {e}")
        return None


# =====================================================
# Singleton instance
# =====================================================

_default_converter: Optional[DOMToGraphConverter] = None


def get_converter() -> DOMToGraphConverter:
    """Get or create default converter instance."""
    global _default_converter
    if _default_converter is None:
        _default_converter = DOMToGraphConverter()
    return _default_converter