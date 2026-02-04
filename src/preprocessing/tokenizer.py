"""
Tokenization using spaCy with lemmatization and POS filtering.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

import spacy
from loguru import logger


@dataclass
class Token:
    """
    Represents a processed token.
    
    Attributes:
        text: Original token text
        lemma: Lemmatized form
        pos: Part-of-speech tag
        is_stop: Whether it's a stopword
    """
    text: str
    lemma: str
    pos: str
    is_stop: bool
    
    def __hash__(self):
        return hash((self.text, self.lemma, self.pos))
    
    def __eq__(self, other):
        if not isinstance(other, Token):
            return False
        return self.text == other.text and self.lemma == other.lemma


class SpacyTokenizer:
    """
    Tokenizes text using spaCy with lemmatization and POS filtering.
    
    Optimized for academic text processing with configurable
    part-of-speech filtering and custom stopwords.
    """
    
    # Default allowed POS tags (content words)
    DEFAULT_ALLOWED_POS = {"NOUN", "PROPN", "ADJ", "VERB"}
    ALLOWED_DIGIT_TOKENS = {"2d", "3d", "4d", "5g", "6d"}
    
    def __init__(
        self,
        model: str = "en_core_web_sm",
        allowed_pos: Optional[Set[str]] = None,
        min_token_length: int = 2,
        custom_stopwords: Optional[Set[str]] = None,
    ):
        """
        Initialize the tokenizer.
        
        Args:
            model: spaCy model name
            allowed_pos: Set of POS tags to keep
            min_token_length: Minimum token length
            custom_stopwords: Additional stopwords to filter
        """
        self.model_name = model
        self.allowed_pos = allowed_pos or self.DEFAULT_ALLOWED_POS
        self.min_token_length = min_token_length
        self.custom_stopwords = custom_stopwords or set()
        
        # Load spaCy model with minimal pipeline for speed
        try:
            self.nlp = spacy.load(model, disable=["parser", "ner"])
        except OSError:
            logger.warning(f"Model {model} not found, downloading...")
            spacy.cli.download(model)
            self.nlp = spacy.load(model, disable=["parser", "ner"])
        
        # Add sentencizer for potential sentence-level processing
        if "sentencizer" not in self.nlp.pipe_names:
            self.nlp.add_pipe("sentencizer")
        
        logger.info(f"Loaded spaCy model: {model}")
    
    @classmethod
    def from_config(cls, config) -> "SpacyTokenizer":
        """
        Create SpacyTokenizer from configuration.
        
        Args:
            config: Config object
            
        Returns:
            SpacyTokenizer instance
        """
        tok_config = config.preprocessing.tokenization
        stop_config = config.preprocessing.stopwords
        
        # Load custom stopwords
        custom_stopwords = set()
        if stop_config.custom_file:
            stopwords_path = config.get_path(stop_config.custom_file)
            if stopwords_path.exists():
                custom_stopwords = cls._load_stopwords_file(stopwords_path)
        
        return cls(
            model=tok_config.model,
            allowed_pos=set(tok_config.allowed_pos),
            min_token_length=tok_config.min_token_length,
            custom_stopwords=custom_stopwords,
        )
    
    @staticmethod
    def _load_stopwords_file(path: Path) -> Set[str]:
        """Load stopwords from a text file."""
        stopwords = set()
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    stopwords.add(line.lower())
        return stopwords
    
    def tokenize(
        self,
        text: str,
        allowed_pos: Optional[Set[str]] = None,
    ) -> List[Token]:
        """
        Tokenize and lemmatize text.
        
        Args:
            text: Input text to tokenize
            allowed_pos: Override default POS filter
            
        Returns:
            List of Token objects
        """
        if not text:
            return []
        
        allowed = allowed_pos or self.allowed_pos
        doc = self.nlp(text)
        tokens = []
        
        for token in doc:
            # Skip based on criteria
            if token.is_space:
                continue
            if token.is_punct:
                continue
            if len(token.text) < self.min_token_length:
                continue
            if token.pos_ not in allowed:
                continue
            
            # Check stopwords (spaCy built-in + custom)
            is_stop = token.is_stop or token.lemma_.lower() in self.custom_stopwords
            
            if is_stop:
                continue
            
            # Skip tokens that are all digits
            if token.text.isdigit():
                continue
            
            # Skip digit-heavy tokens unless whitelisted (e.g., 3d)
            token_text = token.text.lower()
            digit_ratio = sum(c.isdigit() for c in token_text) / max(len(token_text), 1)
            if digit_ratio >= 0.5 and token_text not in self.ALLOWED_DIGIT_TOKENS:
                continue
            
            tokens.append(Token(
                text=token_text,
                lemma=token.lemma_.lower(),
                pos=token.pos_,
                is_stop=is_stop,
            ))
        
        return tokens
    
    def tokenize_batch(
        self,
        texts: List[str],
        batch_size: int = 100,
    ) -> List[List[Token]]:
        """
        Tokenize multiple texts efficiently using spaCy's pipe.
        
        Args:
            texts: List of texts to tokenize
            batch_size: Batch size for processing
            
        Returns:
            List of token lists
        """
        results = []
        
        for doc in self.nlp.pipe(texts, batch_size=batch_size):
            tokens = []
            for token in doc:
                if (not token.is_space and 
                    not token.is_punct and
                    len(token.text) >= self.min_token_length and
                    token.pos_ in self.allowed_pos and
                    not token.is_stop and
                    token.lemma_.lower() not in self.custom_stopwords and
                    not token.text.isdigit()):
                    
                    tokens.append(Token(
                        text=token.text.lower(),
                        lemma=token.lemma_.lower(),
                        pos=token.pos_,
                        is_stop=False,
                    ))
            results.append(tokens)
        
        return results
    
    def get_lemmas(self, text: str) -> List[str]:
        """
        Get just the lemmas from text (convenience method).
        
        Args:
            text: Input text
            
        Returns:
            List of lemma strings
        """
        tokens = self.tokenize(text)
        return [t.lemma for t in tokens]
    
    def add_stopwords(self, words: Set[str]) -> None:
        """
        Add words to the custom stopwords set.
        
        Args:
            words: Set of words to add as stopwords
        """
        self.custom_stopwords.update(w.lower() for w in words)
    
    def get_stats(self) -> dict:
        """Get tokenizer statistics."""
        return {
            "model": self.model_name,
            "allowed_pos": list(self.allowed_pos),
            "min_token_length": self.min_token_length,
            "custom_stopwords_count": len(self.custom_stopwords),
        }
