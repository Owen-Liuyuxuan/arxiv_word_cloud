"""
Text cleaning for academic papers.
"""

import re
import unicodedata
from typing import List, Tuple

from loguru import logger


class TextCleaner:
    """
    Cleans LaTeX, HTML, and special characters from academic text.
    
    Designed specifically for ArXiv paper abstracts and titles.
    """
    
    # LaTeX patterns to remove
    LATEX_PATTERNS: List[Tuple[str, str]] = [
        # Inline math (preserve content where sensible)
        (r'\$([^$]+)\$', r'\1'),  # $x$ -> x
        # Display math
        (r'\\\[.*?\\\]', ''),
        (r'\\\(.*?\\\)', ''),
        # Equation environments
        (r'\\begin\{equation\*?\}.*?\\end\{equation\*?\}', '', ),
        (r'\\begin\{align\*?\}.*?\\end\{align\*?\}', ''),
        (r'\\begin\{eqnarray\*?\}.*?\\end\{eqnarray\*?\}', ''),
        # LaTeX commands with arguments
        (r'\\textbf\{([^}]*)\}', r'\1'),
        (r'\\textit\{([^}]*)\}', r'\1'),
        (r'\\emph\{([^}]*)\}', r'\1'),
        (r'\\text\{([^}]*)\}', r'\1'),
        (r'\\mathrm\{([^}]*)\}', r'\1'),
        (r'\\mathbf\{([^}]*)\}', r'\1'),
        (r'\\mathit\{([^}]*)\}', r'\1'),
        (r'\\mathcal\{([^}]*)\}', r'\1'),
        # Citations and references
        (r'\\cite\{[^}]*\}', ''),
        (r'\\citep?\{[^}]*\}', ''),
        (r'\\ref\{[^}]*\}', ''),
        (r'\\eqref\{[^}]*\}', ''),
        (r'\\label\{[^}]*\}', ''),
        # Other LaTeX commands without arguments
        (r'\\[a-zA-Z]+', ''),
        # Remaining braces
        (r'\{', ''),
        (r'\}', ''),
        # Backslashes
        (r'\\', ''),
    ]
    
    # HTML pattern
    HTML_PATTERN = re.compile(r'<[^>]+>')
    
    # URL pattern
    URL_PATTERN = re.compile(
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    )
    
    # Email pattern
    EMAIL_PATTERN = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+')
    
    # Multiple whitespace
    WHITESPACE_PATTERN = re.compile(r'\s+')
    
    def __init__(
        self,
        remove_latex: bool = True,
        remove_html: bool = True,
        remove_urls: bool = True,
        remove_emails: bool = True,
        normalize_unicode: bool = True,
        lowercase: bool = True,
        title_weight: float = 1.0,
        abstract_weight: float = 0.2,
    ):
        """
        Initialize the text cleaner.
        
        Args:
            remove_latex: Remove LaTeX math and commands
            remove_html: Remove HTML tags
            remove_urls: Remove URLs
            remove_emails: Remove email addresses
            normalize_unicode: Normalize unicode characters
            lowercase: Convert to lowercase
            title_weight: Weight for title (default 1.0)
            abstract_weight: Weight for abstract (default 0.2)
        """
        self.remove_latex = remove_latex
        self.remove_html = remove_html
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.normalize_unicode = normalize_unicode
        self.lowercase = lowercase
        self.title_weight = title_weight
        self.abstract_weight = abstract_weight
        
        # Compile LaTeX patterns
        self._latex_compiled = [
            (re.compile(pattern, re.DOTALL), repl)
            for pattern, repl in self.LATEX_PATTERNS
        ]
    
    @classmethod
    def from_config(cls, config) -> "TextCleaner":
        """
        Create TextCleaner from configuration.
        
        Args:
            config: Config object
            
        Returns:
            TextCleaner instance
        """
        cleaning_config = config.preprocessing.text_cleaning
        return cls(
            remove_latex=cleaning_config.remove_latex,
            remove_html=cleaning_config.remove_html,
            normalize_unicode=cleaning_config.normalize_unicode,
            lowercase=cleaning_config.lowercase,
        )
    
    def clean(self, text: str) -> str:
        """
        Clean text by removing LaTeX, HTML, and normalizing.
        
        Pipeline:
            1. Remove URLs and emails
            2. Remove LaTeX math and commands
            3. Remove HTML tags
            4. Normalize unicode (NFD → NFC)
            5. Normalize whitespace
            6. Optionally lowercase
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove URLs
        if self.remove_urls:
            text = self.URL_PATTERN.sub('', text)
        
        # Remove emails
        if self.remove_emails:
            text = self.EMAIL_PATTERN.sub('', text)
        
        # Remove LaTeX
        if self.remove_latex:
            text = self._clean_latex(text)
        
        # Remove HTML
        if self.remove_html:
            text = self.HTML_PATTERN.sub('', text)
        
        # Normalize unicode
        if self.normalize_unicode:
            text = unicodedata.normalize('NFC', text)
        
        # Normalize whitespace
        text = self.WHITESPACE_PATTERN.sub(' ', text)
        text = text.strip()
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        return text
    
    def _clean_latex(self, text: str) -> str:
        """Remove LaTeX math and commands from text."""
        for pattern, repl in self._latex_compiled:
            text = pattern.sub(repl, text)
        return text
    
    def clean_batch(self, texts: List[str]) -> List[str]:
        """
        Clean multiple texts.
        
        Args:
            texts: List of texts to clean
            
        Returns:
            List of cleaned texts
        """
        return [self.clean(text) for text in texts]
    
    def clean_paper(self, title: str, abstract: str) -> str:
        """
        Clean and combine paper title and abstract with weighting.
        
        Title is weighted more heavily than abstract (default: 1.0 vs 0.2)
        to emphasize the most important keywords.
        
        Args:
            title: Paper title
            abstract: Paper abstract
            
        Returns:
            Combined cleaned text with title repeated based on weight
        """
        clean_title = self.clean(title)
        clean_abstract = self.clean(abstract)
        
        # Repeat title based on weight ratio to increase its term frequency
        title_repeat = max(1, int(self.title_weight / self.abstract_weight))
        repeated_title = " ".join([clean_title] * title_repeat)
        
        return f"{repeated_title} {clean_abstract}"


def remove_latex_simple(text: str) -> str:
    """
    Simple LaTeX removal for quick processing.
    
    Less thorough than TextCleaner but much faster.
    
    Args:
        text: Input text
        
    Returns:
        Text with basic LaTeX removed
    """
    # Remove inline math
    text = re.sub(r'\$[^$]+\$', '', text)
    # Remove commands
    text = re.sub(r'\\[a-zA-Z]+\{[^}]*\}', '', text)
    text = re.sub(r'\\[a-zA-Z]+', '', text)
    # Remove braces
    text = text.replace('{', '').replace('}', '')
    return text
