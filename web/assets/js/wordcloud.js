/**
 * Word Cloud Renderer using D3.js
 */

export class WordCloudRenderer {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.svg = null;
        this.width = 1200;
        this.height = 600;
        this.currentLayout = null;
        this.layoutToken = 0;
        this.padding = 3;
        this.fontFamily = "'Space Grotesk', sans-serif";
        
        this.init();
    }
    
    init() {
        // Create SVG
        this.svg = d3.select(this.container)
            .append('svg')
            .attr('preserveAspectRatio', 'xMidYMid meet');
        
        // Group for words
        this.wordsGroup = this.svg.append('g')
            .attr('transform', `translate(${this.width / 2}, ${this.height / 2})`);
    }
    
    render(layout, callbacks = {}) {
        if (!layout || !layout.words) {
            console.warn('No layout data to render');
            return;
        }
        const words = layout.words;
        const { onWordClick, onWordHover, onWordLeave } = callbacks;
        
        this.currentLayout = layout;
        this._updateDimensions();
        
        // If d3-cloud is unavailable, fall back to static rendering
        if (!d3.layout || !d3.layout.cloud) {
            this._renderStatic(words, { onWordClick, onWordHover, onWordLeave });
            return;
        }
        
        const token = ++this.layoutToken;
        const layoutWords = this._buildLayoutWords(words);
        const windowId = layout.window_id || '';
        const random = this._seededRandom(windowId);
        
        d3.layout.cloud()
            .size([this.width, this.height])
            .words(layoutWords)
            .padding(this.padding)
            .rotate(() => 0)
            .font(this.fontFamily)
            .fontSize(d => d.size)
            .spiral('archimedean')
            .random(random)
            .on('end', placed => {
                if (token !== this.layoutToken) return;
                this._renderPlaced(placed, { onWordClick, onWordHover, onWordLeave });
            })
            .start();
    }
    
    clear() {
        this.wordsGroup.selectAll('text').remove();
        this.currentLayout = null;
    }
    
    highlightWord(term) {
        this.wordsGroup.selectAll('text')
            .transition()
            .duration(300)
            .style('opacity', d => d.text === term ? 1 : 0.3);
    }
    
    resetHighlight() {
        this.wordsGroup.selectAll('text')
            .transition()
            .duration(300)
            .style('opacity', 1);
    }
    
    getWordElement(term) {
        return this.wordsGroup.selectAll('text')
            .filter(d => d.text === term)
            .node();
    }
    
    _updateDimensions() {
        const rect = this.container.getBoundingClientRect();
        const width = Math.max(1, Math.floor(rect.width));
        const height = Math.max(1, Math.floor(rect.height));
        
        // Fallback to parent container when hidden
        if (width <= 1 || height <= 1) {
            const parent = this.container.parentElement;
            if (parent) {
                const parentRect = parent.getBoundingClientRect();
                this.width = Math.max(1, Math.floor(parentRect.width));
                this.height = Math.max(1, Math.floor(parentRect.height));
            }
        } else {
            this.width = width;
            this.height = height;
        }
        
        this.svg.attr('viewBox', `0 0 ${this.width} ${this.height}`);
        this.wordsGroup.attr('transform', `translate(${this.width / 2}, ${this.height / 2})`);
    }
    
    _buildLayoutWords(words) {
        // Ensure size exists; compute from score if missing
        const scores = words.map(w => w.score).filter(s => typeof s === 'number');
        const minScore = scores.length ? Math.min(...scores) : 0;
        const maxScore = scores.length ? Math.max(...scores) : 1;
        const range = maxScore - minScore || 1;
        const minSize = 12;
        const maxSize = 80;
        
        return words.map(word => {
            let size = word.size;
            if (!size || Number.isNaN(size)) {
                const normalized = (word.score - minScore) / range;
                size = minSize + normalized * (maxSize - minSize);
            }
            return {
                ...word,
                size,
                rotate: 0,
            };
        });
    }
    
    _renderPlaced(words, callbacks) {
        const { onWordClick, onWordHover, onWordLeave } = callbacks;
        
        const text = this.wordsGroup.selectAll('text')
            .data(words, d => d.text);
        
        text.exit()
            .transition()
            .duration(400)
            .style('opacity', 0)
            .attr('font-size', 0)
            .remove();
        
        const textEnter = text.enter()
            .append('text')
            .attr('class', 'word')
            .attr('text-anchor', 'middle')
            .style('font-family', this.fontFamily)
            .style('font-weight', '600')
            .style('cursor', 'pointer')
            .style('opacity', 0)
            .attr('font-size', 0)
            .text(d => d.text);
        
        if (onWordClick) {
            textEnter.on('click', (event, d) => onWordClick(d));
        }
        if (onWordHover) {
            textEnter.on('mouseover', (event, d) => onWordHover(d, event));
        }
        if (onWordLeave) {
            textEnter.on('mouseout', onWordLeave);
        }
        
        const textUpdate = textEnter.merge(text);
        textUpdate
            .transition()
            .duration(1000)
            .ease(d3.easeCubicInOut)
            .attr('transform', d => `translate(${d.x}, ${d.y}) rotate(${d.rotate || 0})`)
            .attr('font-size', d => `${d.size}px`)
            .style('fill', d => d.color)
            .style('opacity', 1);
    }
    
    _renderStatic(words, callbacks) {
        const { onWordClick, onWordHover, onWordLeave } = callbacks;
        const text = this.wordsGroup.selectAll('text')
            .data(words, d => d.text);
        
        text.exit().remove();
        
        const textEnter = text.enter()
            .append('text')
            .attr('class', 'word')
            .attr('text-anchor', 'middle')
            .style('font-family', this.fontFamily)
            .style('font-weight', '600')
            .style('cursor', 'pointer')
            .text(d => d.text);
        
        if (onWordClick) {
            textEnter.on('click', (event, d) => onWordClick(d));
        }
        if (onWordHover) {
            textEnter.on('mouseover', (event, d) => onWordHover(d, event));
        }
        if (onWordLeave) {
            textEnter.on('mouseout', onWordLeave);
        }
        
        textEnter.merge(text)
            .attr('transform', d => `translate(${d.x || 0}, ${d.y || 0})`)
            .attr('font-size', d => `${d.size || 12}px`)
            .style('fill', d => d.color)
            .style('opacity', 1);
    }
    
    _seededRandom(seedText) {
        const seed = this._hashString(seedText || 'seed');
        let state = seed;
        return () => {
            state += 0x6D2B79F5;
            let t = state;
            t = Math.imul(t ^ (t >>> 15), t | 1);
            t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
    }
    
    _hashString(text) {
        let hash = 2166136261;
        for (let i = 0; i < text.length; i++) {
            hash ^= text.charCodeAt(i);
            hash = Math.imul(hash, 16777619);
        }
        return hash >>> 0;
    }
}
