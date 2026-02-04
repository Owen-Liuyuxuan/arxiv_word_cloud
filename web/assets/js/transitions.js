/**
 * Transition Manager for smooth animations
 */

export class TransitionManager {
    constructor() {
        this.duration = 1000;
        this.easing = 'easeInOutCubic';
    }
    
    setDuration(ms) {
        this.duration = ms;
    }
    
    setEasing(easing) {
        this.easing = easing;
    }
    
    /**
     * Get D3 easing function
     */
    getEasingFunction() {
        const easings = {
            'linear': d3.easeLinear,
            'easeInOutCubic': d3.easeCubicInOut,
            'easeInOutQuad': d3.easeQuadInOut,
            'easeInOutBack': d3.easeBackInOut,
            'easeElastic': d3.easeElasticOut,
        };
        return easings[this.easing] || d3.easeCubicInOut;
    }
    
    /**
     * Animate word cloud transition
     */
    animateWordCloud(oldWords, newWords, duration = this.duration) {
        return {
            duration,
            easing: this.getEasingFunction(),
        };
    }
    
    /**
     * Stagger animation for word entrance
     */
    staggeredEntrance(selection, baseDelay = 50) {
        return selection
            .transition()
            .duration(this.duration)
            .delay((d, i) => i * baseDelay)
            .ease(this.getEasingFunction());
    }
    
    /**
     * Animate element with anime.js
     */
    animateElement(element, properties, options = {}) {
        if (typeof anime === 'undefined') {
            console.warn('Anime.js not loaded');
            return;
        }
        
        return anime({
            targets: element,
            ...properties,
            duration: options.duration || this.duration,
            easing: options.easing || 'easeInOutCubic',
            ...options,
        });
    }
    
    /**
     * Pulse animation for highlighting
     */
    pulse(element) {
        return this.animateElement(element, {
            scale: [1, 1.1, 1],
            duration: 600,
        });
    }
    
    /**
     * Fade in animation
     */
    fadeIn(element, duration = 500) {
        return this.animateElement(element, {
            opacity: [0, 1],
            translateY: [20, 0],
            duration,
        });
    }
    
    /**
     * Fade out animation
     */
    fadeOut(element, duration = 500) {
        return this.animateElement(element, {
            opacity: [1, 0],
            translateY: [0, -20],
            duration,
        });
    }
}
