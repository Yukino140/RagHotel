"""
Retrieval system with dense retrieval and optional reranking.
Handles document retrieval and metadata-based scoring boosts.
"""

from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
import re

from app.core.config import config
from app.rag.vectorstore import get_vector_store


class HotelRetriever:
    """Advanced retriever with hotel-specific enhancements."""
    
    def __init__(self):
        self.vector_store = get_vector_store()
        
        # Query enhancement patterns
        self.enhancement_patterns = {
            'beach': ['beach', 'ocean', 'sea', 'seaside', 'waterfront', 'coastal'],
            'budget': ['budget', 'cheap', 'affordable', 'economy', 'low cost', 'inexpensive'],
            'luxury': ['luxury', 'premium', 'high-end', 'upscale', 'deluxe', 'exclusive'],
            'family': ['family', 'kids', 'children', 'child-friendly', 'family-friendly'],
            'romantic': ['romantic', 'couples', 'honeymoon', 'adults only', 'intimate'],
            'food': ['restaurant', 'dining', 'cuisine', 'food', 'culinary', 'meals'],
            'spa': ['spa', 'wellness', 'massage', 'relaxation', 'treatment'],
            'pool': ['pool', 'swimming', 'poolside', 'aquatic'],
            'business': ['business', 'conference', 'meeting', 'corporate', 'work']
        }
    
    def _analyze_query(self, query: str) -> Dict[str, float]:
        """Analyze query to extract intent and scoring weights."""
        query_lower = query.lower()
        intent_scores = {}
        
        for intent, keywords in self.enhancement_patterns.items():
            score = sum(1.0 for keyword in keywords if keyword in query_lower)
            if score > 0:
                intent_scores[intent] = min(score / len(keywords), 1.0)
        
        return intent_scores
    
    def _boost_score_by_metadata(
        self, 
        base_score: float, 
        metadata: Dict[str, Any], 
        query_intents: Dict[str, float]
    ) -> float:
        """Apply metadata-based score boosts."""
        boosted_score = base_score
        
        for intent, intent_weight in query_intents.items():
            boost_multiplier = 1.0
            
            if intent == 'beach':
                # Boost hotels with beach proximity or sea view
                if any(keyword in str(metadata.get('amenities', [])).lower() + 
                      str(metadata.get('features', [])).lower() + 
                      str(metadata.get('location', '')).lower()
                      for keyword in ['beach', 'sea', 'ocean', 'waterfront']):
                    boost_multiplier += 0.3
                
                # Check beach distance
                beach_dist = metadata.get('beach_distance', '')
                if beach_dist and any(term in beach_dist.lower() 
                                    for term in ['direct', 'private', 'access', 'front']):
                    boost_multiplier += 0.4
            
            elif intent == 'budget':
                price_cat = metadata.get('price_category', '').lower()
                if any(term in price_cat for term in ['budget', 'economy', 'affordable']):
                    boost_multiplier += 0.3
            
            elif intent == 'luxury':
                price_cat = metadata.get('price_category', '').lower()
                if any(term in price_cat for term in ['luxury', 'premium', 'high-end']):
                    boost_multiplier += 0.3
                
                # Check for luxury amenities
                amenities_str = str(metadata.get('amenities', [])).lower()
                if any(term in amenities_str for term in ['spa', 'concierge', 'butler']):
                    boost_multiplier += 0.2
            
            elif intent == 'family':
                if metadata.get('family_friendly', False):
                    boost_multiplier += 0.3
                
                # Check for family amenities
                features = metadata.get('features', [])
                if any(feature in features for feature in ['pool', 'playground', 'kids club']):
                    boost_multiplier += 0.2
            
            elif intent == 'romantic':
                if metadata.get('family_friendly', True) == False:  # Adults only
                    boost_multiplier += 0.4
            
            elif intent == 'food':
                food_type = metadata.get('food_type', '')
                if food_type:
                    boost_multiplier += 0.2
                
                # Check for dining amenities
                amenities_str = str(metadata.get('amenities', [])).lower()
                if any(term in amenities_str for term in ['restaurant', 'dining', 'cuisine']):
                    boost_multiplier += 0.2
            
            elif intent in ['spa', 'pool']:
                features = metadata.get('features', [])
                if intent in features:
                    boost_multiplier += 0.3
            
            # Apply boost
            boosted_score *= (boost_multiplier * intent_weight + (1 - intent_weight))
        
        # Rating boost
        rating = metadata.get('rating')
        if rating and isinstance(rating, (int, float)) and rating > 0:
            rating_boost = min((rating - 3.0) / 2.0, 0.2)  # Up to 20% boost for 5-star
            boosted_score *= (1 + rating_boost)
        
        return boosted_score
    
    def retrieve(
        self, 
        query: str, 
        k: int = None, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float, Dict[str, Any]]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            filters: Optional metadata filters
            
        Returns:
            List of tuples (Document, score, debug_info)
        """
        k = k or config.retrieval.default_top_k
        
        # Analyze query for intent detection
        query_intents = self._analyze_query(query)
        
        # Retrieve candidates (get more than k for reranking)
        retrieval_k = min(k * 3, 20)  # Get 3x more candidates for reranking
        
        raw_results = self.vector_store.similarity_search(
            query=query,
            k=retrieval_k,
            filter_metadata=filters
        )
        
        # Apply metadata-based reranking
        reranked_results = []
        
        for doc, base_score in raw_results:
            # Apply metadata boosting
            boosted_score = self._boost_score_by_metadata(
                base_score, 
                doc.metadata, 
                query_intents
            )
            
            # Create debug info
            debug_info = {
                'original_score': base_score,
                'boosted_score': boosted_score,
                'query_intents': query_intents,
                'hotel_name': doc.metadata.get('hotel_name', 'Unknown'),
                'boost_applied': abs(boosted_score - base_score) > 0.001
            }
            
            reranked_results.append((doc, boosted_score, debug_info))
        
        # Sort by boosted score and return top k
        reranked_results.sort(key=lambda x: x[1], reverse=True)
        
        return reranked_results[:k]
    
    def raw_retrieve(
        self, 
        query: str, 
        k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Raw retrieval without reranking (for debugging).
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            List of raw retrieval results with metadata
        """
        k = k or config.retrieval.default_top_k
        
        raw_results = self.vector_store.similarity_search(query=query, k=k)
        
        formatted_results = []
        for doc, score in raw_results:
            formatted_results.append({
                'content': doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                'score': score,
                'metadata': doc.metadata,
                'document_id': doc.metadata.get('doc_id', 'unknown')
            })
        
        return formatted_results
    
    def get_status(self) -> Dict[str, Any]:
        """Get retriever status information."""
        vector_store_status = self.vector_store.get_status()
        
        return {
            'vector_store': vector_store_status,
            'enhancement_patterns': list(self.enhancement_patterns.keys()),
            'default_top_k': config.retrieval.default_top_k
        }


# Global retriever instance
retriever = None


def get_retriever() -> HotelRetriever:
    """Get or create the global retriever instance."""
    global retriever
    if retriever is None:
        retriever = HotelRetriever()
    return retriever