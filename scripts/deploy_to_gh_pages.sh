#!/bin/bash
set -e

echo "🚀 Deploying ArXiv Word Cloud to GitHub Pages..."

# Save current branch
ORIGINAL_BRANCH=$(git rev-parse --abbrev-ref HEAD)

# Cleanup function to restore branch on error
cleanup() {
    if [ "$(git rev-parse --abbrev-ref HEAD)" != "$ORIGINAL_BRANCH" ]; then
        echo "⚠️  Restoring original branch..."
        git checkout "$ORIGINAL_BRANCH" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# 1. Ensure we're on master and committed
CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ "$CURRENT_BRANCH" != "master" ]; then
    echo "❌ Error: Must be on master branch"
    exit 1
fi

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "❌ Error: Working directory not clean. Commit changes first."
    echo "Note: Untracked files are OK, but modified/staged files must be committed."
    exit 1
fi

# 2. Get current commit hash for reference
COMMIT_HASH=$(git rev-parse --short HEAD)
echo "📌 Deploying from commit: $COMMIT_HASH"

# 3. Check if data files exist
if [ ! -f "web/assets/data/wordcloud_cs_cv.json" ] || [ ! -f "web/assets/data/wordcloud_cs_ro.json" ]; then
    echo "❌ Error: Data files not found. Run pipeline first:"
    echo "   uv run scripts/run_pipeline.py --step preprocess"
    echo "   uv run scripts/run_pipeline.py --step analyze"
    echo "   uv run scripts/run_pipeline.py --step visualize"
    exit 1
fi

# 4. Create/switch to gh-pages branch
if git show-ref --verify --quiet refs/heads/gh-pages; then
    echo "📦 Switching to existing gh-pages branch..."
    git checkout gh-pages
else
    echo "📦 Creating new gh-pages branch..."
    git checkout --orphan gh-pages
    git rm -rf .
fi

# 5. Copy web files to root
echo "📂 Copying web files..."
git checkout master -- web
mv web/* .
rm -rf web

# 6. Set up gh-pages .gitignore
echo "📝 Setting up gh-pages .gitignore..."
if [ -f ".github/.gitignore-ghpages" ]; then
    git checkout master -- .github/.gitignore-ghpages
    cp .github/.gitignore-ghpages .gitignore
    rm -rf .github
else
    # Minimal gitignore if file doesn't exist
    cat > .gitignore << 'EOF'
.DS_Store
Thumbs.db
*.swp
*.swo
EOF
fi

# 7. Ensure data files are included
git add -f assets/data/wordcloud_cs_cv.json
git add -f assets/data/wordcloud_cs_ro.json

# 8. Add all web files
git add index.html
git add assets/
git add .gitignore

# 9. Commit and push
echo "💾 Committing deployment..."
git commit -m "Deploy from master@$COMMIT_HASH

Generated: $(date -Iseconds)
Source: https://github.com/Owen-Liuyuxuan/arxiv_word_cloud/commit/$COMMIT_HASH
"

echo "⬆️  Pushing to gh-pages..."
git push origin gh-pages --force

# 10. Return to master
git checkout master

echo "✅ Deployment complete!"
echo "🌐 Site will be live at: https://owen-liuyuxuan.github.io/arxiv_word_cloud/"
echo "⏱️  GitHub Pages typically deploys in 2-3 minutes"
