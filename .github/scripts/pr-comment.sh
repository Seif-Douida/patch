#!/usr/bin/env bash
# Posts a file as a pull request comment, or edits the one already posted under the same heading,
# so each check keeps one comment of its own.
#
# Usage: pr-comment.sh PR HEADING FILE   (GH_TOKEN and GITHUB_REPOSITORY from the workflow)
set -euo pipefail

pr=$1
heading=$2
file=$3

comments=$(gh api --paginate "repos/$GITHUB_REPOSITORY/issues/$pr/comments" --jq \
  ".[] | select(.user.login == \"github-actions[bot]\" and (.body | startswith(\"$heading\"))) | .id")
id=$(tail -n 1 <<< "$comments")
if [ -n "$id" ]; then
  gh api --method PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$id" -F "body=@$file" --silent
else
  gh pr comment "$pr" --repo "$GITHUB_REPOSITORY" --body-file "$file"
fi
