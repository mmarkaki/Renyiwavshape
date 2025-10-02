#!/bin/bash

# Simple script to update GitHub repository
# Usage: ./update_github.sh "Your commit message"

echo "🔄 Checking for changes..."

# Check if there are any changes
if [ -z "$(git status --porcelain)" ]; then
    echo "✅ No changes to commit"
    exit 0
fi

# Show what files have changed
echo "📝 Files changed:"
git status --short

# Add all changes
echo "➕ Adding changes..."
git add .

# Commit with message (use provided message or default)
COMMIT_MSG=${1:-"Update code"}
echo "💾 Committing with message: '$COMMIT_MSG'"
git commit -m "$COMMIT_MSG"

# Push to GitHub
echo "🚀 Pushing to GitHub..."
git push

echo "✅ Successfully updated GitHub repository!"
