# ArXiv Word Cloud Evolution (2016-2026)

Interactive visualization of research term evolution in Computer Vision (cs.CV) and Robotics (cs.RO) papers from ArXiv.

## Features

- **Temporal Analysis**: 20 bi-annual time windows from 2016-2026
- **Multiple Metrics**: TF-IDF, burst detection, entropy for comprehensive term scoring
- **Citation-Weighted Sampling**: Higher impact papers prioritized
- **Interactive Visualization**: D3.js word clouds with smooth transitions
- **Incremental Updates**: 6-month refresh capability
- **Advanced Analysis**: Co-occurrence networks, semantic clustering
- **Modern Tooling**: Uses uv for fast, reliable dependency management

## Quick Start

### Prerequisites

- Python 3.10+
- 8GB RAM minimum
- Internet connection (for ArXiv API)

### Installation

```bash
# Clone repository
cd arxiv_word_cloud

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies (creates virtualenv and installs packages)
uv sync

# Download spaCy model
uv run python -m spacy download en_core_web_sm
```

### Usage

```bash
# Run full pipeline (takes 2-4 hours for full data)
uv run scripts/run_pipeline.py

# Run in test mode (faster, reduced data)
uv run scripts/run_pipeline.py --test

# Run specific steps
uv run scripts/run_pipeline.py --step fetch

# Incremental update (6-month refresh)
uv run scripts/update_latest.py

# View visualization
cd web && python -m http.server 8000
# Open http://localhost:8000
```

## Configuration

Edit `config/config.yaml` to customize time ranges, sampling strategies, and metric weights.

## Deployment to GitHub Pages

The project uses a two-branch strategy:

- **`master` branch**: Full development environment (Python code, configs, pipeline)
- **`gh-pages` branch**: Static website only (auto-deployed)

### Deploy Updated Data

After regenerating word cloud data:

```bash
# 1. Ensure all changes are committed on master
git add .
git commit -m "Update configurations and analysis"
git push origin master

# 2. Run the deployment script
bash scripts/deploy_to_gh_pages.sh
```

The script will:
1. Verify you're on master with clean working directory
2. Check that data files exist
3. Switch to `gh-pages` branch (creates if needed)
4. Copy only `web/` folder contents to root
5. Include JSON data files with git metadata
6. Push to GitHub
7. Return to master

### View Live Site

After deployment (2-3 minutes): https://owen-liuyuxuan.github.io/arxiv_word_cloud/

### Metadata Tracking

Each generated JSON file includes build information:

```json
{
  "metadata": {
    "build_info": {
      "git_hash": "a1b2c3d4",
      "git_branch": "master",
      "git_dirty": false,
      "python_version": "3.10.12",
      "uv_version": "0.4.0"
    },
    "generation_date": "2026-02-04T10:30:00"
  }
}
```

This allows tracking which code version generated the visualization.

## Dependency Management with UV

### Common Commands

```bash
# Sync dependencies
uv sync

# Update dependencies (6-month cycle)
uv lock --upgrade

# Run tests
uv run pytest tests/ -v
```

## Project Structure

```
arxiv_word_cloud/
├── config/          # Configuration files
├── src/             # Python source code
├── scripts/         # Pipeline orchestration
├── web/             # Interactive D3.js frontend
├── tests/           # Unit tests
├── pyproject.toml   # Dependencies & metadata
└── uv.lock          # Locked versions
```

## Running Tests

```bash
uv run pytest tests/ -v --cov=src
```

## License

MIT License - see LICENSE file for details.
