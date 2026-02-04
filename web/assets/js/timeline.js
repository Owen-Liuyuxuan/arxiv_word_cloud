/**
 * Timeline Controller for time navigation
 */

export class TimelineController {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.svg = null;
        this.width = 0;
        this.height = 60;
        this.windows = [];
        this.currentIndex = 0;
        this.listeners = {};
        
        this.margin = { left: 40, right: 40, top: 10, bottom: 25 };
    }
    
    init(windows) {
        this.windows = windows || [];
        if (this.windows.length === 0) return;
        
        this.container.innerHTML = '';
        this.width = this.container.clientWidth || 800;
        
        this.svg = d3.select(this.container)
            .append('svg')
            .attr('width', this.width)
            .attr('height', this.height);
        
        this.render();
    }
    
    render() {
        const innerWidth = this.width - this.margin.left - this.margin.right;
        
        // X scale
        this.xScale = d3.scaleLinear()
            .domain([0, this.windows.length - 1])
            .range([this.margin.left, this.width - this.margin.right]);
        
        // Track background
        this.svg.append('rect')
            .attr('class', 'timeline-track')
            .attr('x', this.margin.left)
            .attr('y', this.height / 2 - 3)
            .attr('width', innerWidth)
            .attr('height', 6)
            .attr('rx', 3)
            .attr('fill', 'rgba(255, 255, 255, 0.1)');
        
        // Tick marks
        const tickGroup = this.svg.append('g')
            .attr('class', 'timeline-ticks');
        
        this.windows.forEach((window, i) => {
            const x = this.xScale(i);
            
            // Tick line
            tickGroup.append('line')
                .attr('x1', x)
                .attr('x2', x)
                .attr('y1', this.height / 2 - 8)
                .attr('y2', this.height / 2 + 8)
                .attr('stroke', 'rgba(255, 255, 255, 0.3)')
                .attr('stroke-width', 1);
            
            // Label (show every other or every 4th based on count)
            const showLabel = this.windows.length <= 12 
                ? true 
                : i % Math.ceil(this.windows.length / 12) === 0;
            
            if (showLabel) {
                tickGroup.append('text')
                    .attr('x', x)
                    .attr('y', this.height - 5)
                    .attr('text-anchor', 'middle')
                    .attr('fill', 'rgba(255, 255, 255, 0.5)')
                    .attr('font-size', '10px')
                    .text(window.label || window.id);
            }
        });
        
        // Clickable area
        this.svg.append('rect')
            .attr('x', this.margin.left)
            .attr('y', 0)
            .attr('width', innerWidth)
            .attr('height', this.height - this.margin.bottom)
            .attr('fill', 'transparent')
            .attr('cursor', 'pointer')
            .on('click', (event) => this.onClick(event));
        
        // Scrubber
        this.scrubber = this.svg.append('circle')
            .attr('class', 'timeline-scrubber')
            .attr('cx', this.xScale(this.currentIndex))
            .attr('cy', this.height / 2)
            .attr('r', 10)
            .attr('fill', '#06b6d4')
            .attr('cursor', 'grab')
            .call(d3.drag()
                .on('start', () => this.scrubber.attr('cursor', 'grabbing'))
                .on('drag', (event) => this.onDrag(event))
                .on('end', () => this.scrubber.attr('cursor', 'grab'))
            );
        
        // Glow effect
        const defs = this.svg.append('defs');
        const filter = defs.append('filter')
            .attr('id', 'scrubber-glow');
        filter.append('feGaussianBlur')
            .attr('stdDeviation', '3')
            .attr('result', 'coloredBlur');
        const feMerge = filter.append('feMerge');
        feMerge.append('feMergeNode').attr('in', 'coloredBlur');
        feMerge.append('feMergeNode').attr('in', 'SourceGraphic');
        
        this.scrubber.style('filter', 'url(#scrubber-glow)');
    }
    
    onClick(event) {
        const [mouseX] = d3.pointer(event);
        const index = this.getIndexFromX(mouseX);
        this.setPosition(index);
        this.emit('change', index);
    }
    
    onDrag(event) {
        const x = Math.max(
            this.margin.left,
            Math.min(this.width - this.margin.right, event.x)
        );
        
        const index = this.getIndexFromX(x);
        
        // Update scrubber position
        this.scrubber
            .attr('cx', this.xScale(index));
        
        if (index !== this.currentIndex) {
            this.currentIndex = index;
            this.emit('change', index);
        }
    }
    
    getIndexFromX(x) {
        const rawIndex = this.xScale.invert(x);
        return Math.round(Math.max(0, Math.min(this.windows.length - 1, rawIndex)));
    }
    
    setPosition(index) {
        if (index < 0 || index >= this.windows.length) return;
        
        this.currentIndex = index;
        
        if (this.scrubber) {
            this.scrubber
                .transition()
                .duration(300)
                .attr('cx', this.xScale(index));
        }
    }
    
    on(event, callback) {
        if (!this.listeners[event]) {
            this.listeners[event] = [];
        }
        this.listeners[event].push(callback);
    }
    
    emit(event, data) {
        if (this.listeners[event]) {
            this.listeners[event].forEach(callback => callback(data));
        }
    }
    
    getCurrentWindow() {
        return this.windows[this.currentIndex];
    }
    
    getWindowCount() {
        return this.windows.length;
    }
}
