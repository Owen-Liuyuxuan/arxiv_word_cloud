"""
Co-occurrence network analysis for term relationships.
"""

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
from loguru import logger


class CooccurrenceNetwork:
    """
    Builds and analyzes term co-occurrence networks.
    
    Nodes: Terms
    Edges: Co-occurrence frequency (appearing in same document)
    """
    
    def __init__(
        self,
        min_edge_weight: int = 2,
        max_nodes: int = 100,
        window_size: Optional[int] = None,
    ):
        """
        Initialize the co-occurrence network builder.
        
        Args:
            min_edge_weight: Minimum co-occurrence count for edge
            max_nodes: Maximum nodes in the network
            window_size: Context window size (None = entire document)
        """
        self.min_edge_weight = min_edge_weight
        self.max_nodes = max_nodes
        self.window_size = window_size
    
    def build_network(
        self,
        documents: List[List[str]],
        top_terms: Optional[Set[str]] = None,
    ) -> nx.Graph:
        """
        Build co-occurrence graph from documents.
        
        Args:
            documents: List of token lists (one per document)
            top_terms: Optional set of terms to include (filters others)
        
        Returns:
            NetworkX graph with term nodes and weighted edges
        """
        # Count co-occurrences
        cooccurrence = Counter()
        term_freq = Counter()
        
        for doc_terms in documents:
            # Filter to top terms if specified
            if top_terms:
                doc_terms = [t for t in doc_terms if t in top_terms]
            
            # Count term frequencies
            term_freq.update(doc_terms)
            
            # Get unique terms in document
            unique_terms = list(set(doc_terms))
            
            # Count co-occurrences (all pairs)
            for i, term1 in enumerate(unique_terms):
                for term2 in unique_terms[i + 1:]:
                    # Ensure consistent ordering
                    pair = tuple(sorted([term1, term2]))
                    cooccurrence[pair] += 1
        
        # Build graph
        G = nx.Graph()
        
        # Add nodes (top terms by frequency)
        sorted_terms = sorted(
            term_freq.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:self.max_nodes]
        
        for term, freq in sorted_terms:
            G.add_node(term, frequency=freq)
        
        # Add edges
        node_set = set(G.nodes())
        for (term1, term2), weight in cooccurrence.items():
            if (term1 in node_set and 
                term2 in node_set and 
                weight >= self.min_edge_weight):
                G.add_edge(term1, term2, weight=weight)
        
        logger.info(
            f"Built co-occurrence network: {G.number_of_nodes()} nodes, "
            f"{G.number_of_edges()} edges"
        )
        
        return G
    
    def build_window_network(
        self,
        documents: List[List[str]],
        window_size: int = 5,
    ) -> nx.Graph:
        """
        Build co-occurrence graph using sliding window.
        
        Only terms within `window_size` of each other are considered.
        
        Args:
            documents: List of token lists
            window_size: Size of sliding window
        
        Returns:
            NetworkX graph
        """
        cooccurrence = Counter()
        term_freq = Counter()
        
        for doc_terms in documents:
            term_freq.update(doc_terms)
            
            # Sliding window
            for i, term1 in enumerate(doc_terms):
                start = max(0, i - window_size)
                end = min(len(doc_terms), i + window_size + 1)
                
                for j in range(start, end):
                    if i != j:
                        term2 = doc_terms[j]
                        pair = tuple(sorted([term1, term2]))
                        cooccurrence[pair] += 1
        
        # Build graph (similar to build_network)
        G = nx.Graph()
        
        sorted_terms = sorted(
            term_freq.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:self.max_nodes]
        
        for term, freq in sorted_terms:
            G.add_node(term, frequency=freq)
        
        node_set = set(G.nodes())
        for (term1, term2), weight in cooccurrence.items():
            if (term1 in node_set and 
                term2 in node_set and 
                weight >= self.min_edge_weight):
                G.add_edge(term1, term2, weight=weight)
        
        return G
    
    def compute_centrality(
        self,
        G: nx.Graph,
        method: str = "degree",
    ) -> Dict[str, float]:
        """
        Compute node centrality scores.
        
        Args:
            G: NetworkX graph
            method: Centrality method ("degree", "betweenness", "eigenvector", "pagerank")
        
        Returns:
            Dict mapping node to centrality score
        """
        if method == "degree":
            return dict(nx.degree_centrality(G))
        elif method == "betweenness":
            return dict(nx.betweenness_centrality(G))
        elif method == "eigenvector":
            try:
                return dict(nx.eigenvector_centrality(G, max_iter=1000))
            except nx.PowerIterationFailedConvergence:
                logger.warning("Eigenvector centrality failed, using degree")
                return dict(nx.degree_centrality(G))
        elif method == "pagerank":
            return dict(nx.pagerank(G))
        else:
            raise ValueError(f"Unknown centrality method: {method}")
    
    def detect_communities(
        self,
        G: nx.Graph,
        method: str = "louvain",
    ) -> Dict[str, int]:
        """
        Detect communities in the network.
        
        Args:
            G: NetworkX graph
            method: Community detection method ("louvain", "label_propagation")
        
        Returns:
            Dict mapping node to community ID
        """
        if method == "louvain":
            try:
                from networkx.algorithms.community import louvain_communities
                communities = louvain_communities(G)
                node_to_community = {}
                for i, community in enumerate(communities):
                    for node in community:
                        node_to_community[node] = i
                return node_to_community
            except ImportError:
                logger.warning("Louvain not available, using label propagation")
                method = "label_propagation"
        
        if method == "label_propagation":
            from networkx.algorithms.community import label_propagation_communities
            communities = label_propagation_communities(G)
            node_to_community = {}
            for i, community in enumerate(communities):
                for node in community:
                    node_to_community[node] = i
            return node_to_community
        
        raise ValueError(f"Unknown community method: {method}")
    
    def get_network_stats(self, G: nx.Graph) -> Dict:
        """Get network statistics."""
        if G.number_of_nodes() == 0:
            return {"empty": True}
        
        return {
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "density": nx.density(G),
            "avg_clustering": nx.average_clustering(G),
            "n_components": nx.number_connected_components(G),
            "avg_degree": sum(dict(G.degree()).values()) / G.number_of_nodes(),
        }
    
    def to_json(
        self,
        G: nx.Graph,
        centrality: Optional[Dict[str, float]] = None,
        communities: Optional[Dict[str, int]] = None,
    ) -> Dict:
        """
        Convert network to JSON-serializable format for D3.js.
        
        Args:
            G: NetworkX graph
            centrality: Optional centrality scores
            communities: Optional community assignments
        
        Returns:
            Dict with nodes and links arrays
        """
        nodes = []
        for node in G.nodes():
            node_data = {
                "id": node,
                "frequency": G.nodes[node].get("frequency", 0),
            }
            if centrality:
                node_data["centrality"] = centrality.get(node, 0)
            if communities:
                node_data["community"] = communities.get(node, 0)
            nodes.append(node_data)
        
        links = []
        for source, target, data in G.edges(data=True):
            links.append({
                "source": source,
                "target": target,
                "weight": data.get("weight", 1),
            })
        
        return {
            "nodes": nodes,
            "links": links,
            "stats": self.get_network_stats(G),
        }
    
    def get_term_neighbors(
        self,
        G: nx.Graph,
        term: str,
        top_n: int = 10,
    ) -> List[Tuple[str, int]]:
        """
        Get most connected neighbors of a term.
        
        Args:
            G: NetworkX graph
            term: Term to find neighbors for
            top_n: Number of neighbors to return
        
        Returns:
            List of (neighbor, edge_weight) tuples
        """
        if term not in G:
            return []
        
        neighbors = []
        for neighbor in G.neighbors(term):
            weight = G[term][neighbor].get("weight", 1)
            neighbors.append((neighbor, weight))
        
        neighbors.sort(key=lambda x: x[1], reverse=True)
        return neighbors[:top_n]
