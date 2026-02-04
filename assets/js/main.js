/**
 * ArXiv Word Cloud Evolution - Main Application
 */

import { WordCloudRenderer } from './wordcloud.js';
import { TimelineController } from './timeline.js';
import { TransitionManager } from './transitions.js';

class WordCloudApp {
    constructor() {
        this.data = {
            cv: null,
            ro: null,
        };
        
        this.renderers = {
            cv: new WordCloudRenderer('wordcloud-cv'),
            ro: new WordCloudRenderer('wordcloud-ro'),
        };
        
        this.timeline = new TimelineController('timeline');
        this.transitionManager = new TransitionManager();
        
        this.currentCategory = 'cv';
        this.currentWindowIndex = 0;
        this.isPlaying = false;
        this.playInterval = null;
    }
    
    async init() {
        console.log('Initializing Word Cloud App...');
        
        // Load data
        await this.loadData();
        
        // Setup UI
        this.setupEventListeners();
        
        // Initialize timeline
        if (this.data.cv) {
            this.timeline.init(this.data.cv.metadata.time_windows);
            this.timeline.on('change', (index) => this.onTimelineChange(index));
        }
        
        // Initial render
        this.render(0);
        
        // Hide loading
        this.hideLoading();
        
        // Update footer
        this.updateFooter();
    }
    
    async loadData() {
        const loading = document.getElementById('loading');
        
        try {
            // Try to load both datasets
            const [cvResponse, roResponse] = await Promise.allSettled([
                fetch('assets/data/wordcloud_cs_cv.json'),
                fetch('assets/data/wordcloud_cs_ro.json'),
            ]);
            
            if (cvResponse.status === 'fulfilled' && cvResponse.value.ok) {
                this.data.cv = await cvResponse.value.json();
                console.log('Loaded cs.CV data:', this.data.cv.layouts?.length, 'windows');
            } else {
                console.warn('Could not load cs.CV data, using sample data');
                this.data.cv = this.generateSampleData('cs.CV');
            }
            
            if (roResponse.status === 'fulfilled' && roResponse.value.ok) {
                this.data.ro = await roResponse.value.json();
                console.log('Loaded cs.RO data:', this.data.ro.layouts?.length, 'windows');
            } else {
                console.warn('Could not load cs.RO data, using sample data');
                this.data.ro = this.generateSampleData('cs.RO');
            }
            
        } catch (error) {
            console.error('Error loading data:', error);
            // Generate sample data for demo
            this.data.cv = this.generateSampleData('cs.CV');
            this.data.ro = this.generateSampleData('cs.RO');
        }
    }
    
    generateSampleData(category) {
        // Generate sample data for demonstration
        const windows = [];
        const terms = category === 'cs.CV' 
            ? ['deep learning', 'neural network', 'object detection', 'image segmentation', 
               'convolutional', 'attention', 'transformer', 'generative', 'GAN', 'ResNet',
               'YOLO', 'feature extraction', 'classification', 'semantic', 'instance']
            : ['robot', 'autonomous', 'navigation', 'SLAM', 'planning', 'manipulation',
               'perception', 'control', 'reinforcement learning', 'sensor', 'lidar',
               'motion', 'trajectory', 'localization', 'mapping'];
        
        for (let year = 2020; year <= 2025; year++) {
            for (const half of ['H1', 'H2']) {
                const windowId = `${year}_${half}`;
                const words = [];
                
                terms.forEach((term, i) => {
                    const baseScore = Math.random() * 0.5 + 0.3;
                    const yearFactor = (year - 2020) / 5;
                    const score = i < 5 ? baseScore + yearFactor * 0.2 : baseScore - yearFactor * 0.1;
                    
                    words.push({
                        text: term,
                        size: Math.floor(20 + score * 60),
                        x: Math.floor(Math.random() * 800 + 200),
                        y: Math.floor(Math.random() * 400 + 100),
                        rotation: 0,
                        color: this.scoreToColor(Math.max(0, Math.min(1, score))),
                        score: score,
                        rank: i + 1,
                    });
                });
                
                windows.push({
                    window_id: windowId,
                    words: words,
                });
            }
        }
        
        return {
            metadata: {
                category: category,
                time_windows: windows.map((w, i) => ({
                    id: w.window_id,
                    label: w.window_id.replace('_', ' '),
                    index: i,
                    n_papers: Math.floor(Math.random() * 500 + 500),
                })),
                generation_date: new Date().toISOString(),
            },
            layouts: windows,
        };
    }
    
    scoreToColor(score) {
        // Interpolate between blue (#3b82f6) and red (#ef4444)
        const r = Math.floor(59 + score * (239 - 59));
        const g = Math.floor(130 + score * (68 - 130));
        const b = Math.floor(246 + score * (68 - 246));
        return `#${r.toString(16).padStart(2, '0')}${g.toString(16).padStart(2, '0')}${b.toString(16).padStart(2, '0')}`;
    }
    
    setupEventListeners() {
        // Category tabs
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const category = e.currentTarget.dataset.category;
                this.switchCategory(category);
            });
        });
        
        // Timeline controls
        document.getElementById('btn-prev').addEventListener('click', () => this.prevWindow());
        document.getElementById('btn-next').addEventListener('click', () => this.nextWindow());
        document.getElementById('btn-play').addEventListener('click', () => this.togglePlay());
        
        // Modal
        document.getElementById('modal-close').addEventListener('click', () => this.hideModal());
        document.querySelector('.modal-backdrop').addEventListener('click', () => this.hideModal());
        
        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => {
            if (e.key === 'ArrowLeft') this.prevWindow();
            if (e.key === 'ArrowRight') this.nextWindow();
            if (e.key === ' ') this.togglePlay();
            if (e.key === 'Escape') this.hideModal();
        });
        
        // Reflow on resize (debounced)
        let resizeTimer = null;
        window.addEventListener('resize', () => {
            if (resizeTimer) {
                clearTimeout(resizeTimer);
            }
            resizeTimer = setTimeout(() => {
                this.render(this.currentWindowIndex);
            }, 150);
        });
    }
    
    switchCategory(category) {
        if (category === this.currentCategory) return;
        
        // Update tabs
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.category === category);
        });
        
        // Update canvases
        document.getElementById('wordcloud-cv').classList.toggle('hidden', category !== 'cv');
        document.getElementById('wordcloud-ro').classList.toggle('hidden', category !== 'ro');
        
        this.currentCategory = category;
        
        // Update timeline
        const data = this.data[category];
        if (data) {
            this.timeline.init(data.metadata.time_windows);
        }
        
        // Re-render
        this.render(this.currentWindowIndex);
    }
    
    render(windowIndex) {
        const data = this.data[this.currentCategory];
        if (!data || !data.layouts) return;
        
        // Clamp index
        windowIndex = Math.max(0, Math.min(data.layouts.length - 1, windowIndex));
        this.currentWindowIndex = windowIndex;
        
        const layout = data.layouts[windowIndex];
        const renderer = this.renderers[this.currentCategory];
        
        // Render word cloud
        renderer.render(layout, {
            onWordClick: (word) => this.showWordDetail(word),
            onWordHover: (word, event) => this.showTooltip(word, event),
            onWordLeave: () => this.hideTooltip(),
        });
        
        // Update timeline
        this.timeline.setPosition(windowIndex);
        
        // Update stats
        this.updateStats(layout, data.metadata);
        
        // Update current period display
        this.updatePeriodDisplay(data.metadata.time_windows[windowIndex]);
    }
    
    updateStats(layout, metadata) {
        const windowInfo = metadata.time_windows[this.currentWindowIndex];
        
        document.getElementById('stat-papers').textContent = 
            windowInfo?.n_papers?.toLocaleString() || '-';
        document.getElementById('stat-terms').textContent = 
            layout?.words?.length?.toLocaleString() || '-';
        
        // Find emerging/declining
        const emerging = layout?.words?.find(w => w.rank === 1)?.text || '-';
        const declining = layout?.words?.slice(-1)[0]?.text || '-';
        
        document.getElementById('stat-emerging').textContent = emerging;
        document.getElementById('stat-declining').textContent = declining;
    }
    
    updatePeriodDisplay(windowInfo) {
        if (!windowInfo) return;
        
        document.querySelector('.period-label').textContent = 
            windowInfo.label || windowInfo.id.replace('_', ' ');
        document.querySelector('.period-papers').textContent = 
            `${windowInfo.n_papers?.toLocaleString() || '-'} papers`;
    }
    
    onTimelineChange(index) {
        this.render(index);
    }
    
    prevWindow() {
        if (this.currentWindowIndex > 0) {
            this.render(this.currentWindowIndex - 1);
        }
    }
    
    nextWindow() {
        const data = this.data[this.currentCategory];
        if (data && this.currentWindowIndex < data.layouts.length - 1) {
            this.render(this.currentWindowIndex + 1);
        }
    }
    
    togglePlay() {
        const btn = document.getElementById('btn-play');
        
        if (this.isPlaying) {
            this.isPlaying = false;
            btn.textContent = '▶';
            if (this.playInterval) {
                clearInterval(this.playInterval);
                this.playInterval = null;
            }
        } else {
            this.isPlaying = true;
            btn.textContent = '⏸';
            
            this.playInterval = setInterval(() => {
                const data = this.data[this.currentCategory];
                if (data && this.currentWindowIndex < data.layouts.length - 1) {
                    this.render(this.currentWindowIndex + 1);
                } else {
                    this.togglePlay(); // Stop at end
                }
            }, 2000);
        }
    }
    
    showWordDetail(word) {
        const modal = document.getElementById('word-modal');
        const data = this.data[this.currentCategory];
        
        document.getElementById('modal-term').textContent = word.text;
        
        // Try to get trajectory data
        const trajectory = data?.term_trajectories?.[word.text];
        
        if (trajectory) {
            document.getElementById('term-first').textContent = trajectory.first_appearance || '-';
            document.getElementById('term-peak').textContent = trajectory.peak_window || '-';
            document.getElementById('term-growth').textContent = 
                trajectory.total_growth ? `${(trajectory.total_growth * 100).toFixed(1)}%` : '-';
            document.getElementById('term-category').textContent = trajectory.category || '-';
            
            // Draw evolution chart
            this.drawEvolutionChart(trajectory);
        } else {
            document.getElementById('term-first').textContent = '-';
            document.getElementById('term-peak').textContent = '-';
            document.getElementById('term-growth').textContent = '-';
            document.getElementById('term-category').textContent = '-';
        }
        
        modal.classList.add('visible');
    }
    
    drawEvolutionChart(trajectory) {
        const container = document.getElementById('evolution-chart');
        container.innerHTML = '';
        
        if (!trajectory?.frequencies) return;
        
        const width = container.clientWidth;
        const height = container.clientHeight;
        const margin = { top: 20, right: 20, bottom: 30, left: 40 };
        
        const svg = d3.select(container)
            .append('svg')
            .attr('width', width)
            .attr('height', height);
        
        const data = trajectory.frequencies.map((f, i) => ({
            index: i,
            value: f,
            label: trajectory.window_ids?.[i] || `${i}`,
        }));
        
        const x = d3.scaleLinear()
            .domain([0, data.length - 1])
            .range([margin.left, width - margin.right]);
        
        const y = d3.scaleLinear()
            .domain([0, d3.max(data, d => d.value)])
            .nice()
            .range([height - margin.bottom, margin.top]);
        
        // Line
        const line = d3.line()
            .x(d => x(d.index))
            .y(d => y(d.value))
            .curve(d3.curveMonotoneX);
        
        svg.append('path')
            .datum(data)
            .attr('fill', 'none')
            .attr('stroke', '#3b82f6')
            .attr('stroke-width', 2)
            .attr('d', line);
        
        // Points
        svg.selectAll('circle')
            .data(data)
            .join('circle')
            .attr('cx', d => x(d.index))
            .attr('cy', d => y(d.value))
            .attr('r', 4)
            .attr('fill', '#3b82f6');
    }
    
    hideModal() {
        document.getElementById('word-modal').classList.remove('visible');
    }
    
    showTooltip(word, event) {
        let tooltip = document.querySelector('.tooltip');
        if (!tooltip) {
            tooltip = document.createElement('div');
            tooltip.className = 'tooltip';
            document.body.appendChild(tooltip);
        }
        
        tooltip.innerHTML = `
            <div class="tooltip-title">${word.text}</div>
            <div class="tooltip-score">Score: ${word.score.toFixed(3)}</div>
            <div class="tooltip-score">Rank: #${word.rank}</div>
        `;
        
        tooltip.style.left = `${event.pageX + 10}px`;
        tooltip.style.top = `${event.pageY + 10}px`;
        tooltip.style.display = 'block';
    }
    
    hideTooltip() {
        const tooltip = document.querySelector('.tooltip');
        if (tooltip) {
            tooltip.style.display = 'none';
        }
    }
    
    hideLoading() {
        const loading = document.getElementById('loading');
        loading.classList.add('hidden');
    }
    
    updateFooter() {
        const footer = document.getElementById('footer-info');
        if (!footer || !this.data[this.currentCategory]) return;
        
        const meta = this.data[this.currentCategory].metadata;
        const buildInfo = meta.build_info || {};
        
        const parts = [
            `Generated: ${new Date(meta.generation_date).toLocaleDateString()}`,
        ];
        
        if (buildInfo.git_hash && buildInfo.git_hash !== 'unknown') {
            const dirtyFlag = buildInfo.git_dirty ? ' (modified)' : '';
            parts.push(`Build: <a href="https://github.com/Owen-Liuyuxuan/arxiv_word_cloud/commit/${buildInfo.git_hash}" target="_blank">${buildInfo.git_hash}</a>${dirtyFlag}`);
        }
        
        footer.innerHTML = parts.join(' | ');
    }
}

// Initialize on DOM ready
document.addEventListener('DOMContentLoaded', () => {
    const app = new WordCloudApp();
    app.init();
});

export { WordCloudApp };
