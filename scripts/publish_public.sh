#!/bin/bash
# Build the curated public tree of a commit and publish it to the public repository.
#
#   scripts/publish_public.sh export DIR [COMMIT]   write the curated tree to DIR (a new directory)
#   scripts/publish_public.sh commit [COMMIT]       create the public commit on top of public/main
#                                                   and print its id (nothing is pushed)
#
# The public tree is: src, scripts, tests, docs, theory, .github, the top-level files, and the
# artifact files listed in .public-artifacts, all taken from COMMIT (default HEAD). Every file
# is checked against a local deny list of private strings (one per line, outside the
# repository: ~/.config/crystalatlas/public-deny.txt); the script refuses if any matches, or
# if the list is missing. The remote "public" must point at the public repository.
set -euo pipefail
mode=${1:?usage: publish_public.sh export DIR [COMMIT] | commit [COMMIT]}
shift
if [ "$mode" = export ]; then
  out=${1:?export needs a directory}; shift
  [ -e "$out" ] && { echo "$out exists" >&2; exit 1; }
fi
commit=$(git rev-parse --verify "${1:-HEAD}^{commit}")
deny="$HOME/.config/crystalatlas/public-deny.txt"
[ -s "$deny" ] || { echo "missing deny list $deny" >&2; exit 1; }
root=$(git rev-parse --show-toplevel)
cd "$root"

files=$(mktemp)
trap 'rm -f "$files" "${index:-}"' EXIT
{
  git ls-tree -r --name-only "$commit" | grep -E '^(src|scripts|tests|docs|theory|\.github)/|^[^/]+$' || true
  git show "$commit:.public-artifacts" | grep -v '^#' | grep -v '^$' || true
} | sort -u > "$files"
missing=0
while read -r path; do
  git cat-file -e "$commit:$path" 2>/dev/null || { echo "not in $commit: $path" >&2; missing=1; }
done < "$files"
[ "$missing" -eq 0 ] || exit 1

index=$(mktemp)
rm -f "$index"
export GIT_INDEX_FILE=$index
git read-tree --empty
# One update-index call with every blob of the selected paths, modes kept.
git ls-tree -r "$commit" | awk -F'\t' 'NR==FNR {keep[$0]=1; next} ($2 in keep)' "$files" - \
  | git update-index --index-info
tree=$(git write-tree)
count=$(git ls-tree -r --name-only "$tree" | wc -l | tr -d ' ')
[ "$count" -eq "$(wc -l < "$files" | tr -d ' ')" ] || { echo "tree has $count files" >&2; exit 1; }

hits=$(git grep -I -l -F -f "$deny" "$tree" -- . 2>/dev/null || true)
if [ -n "$hits" ]; then
  echo "refusing: private strings in" >&2
  echo "$hits" | sed "s/^$tree://" >&2
  exit 1
fi

case "$mode" in
  export)
    # Not git archive: its export-ignore attributes would drop files the manifest keeps.
    mkdir -p "$out"
    git checkout-index -a --prefix="$(cd "$out" && pwd)/"
    echo "exported $count files of $(git rev-parse --short "$commit") to $out"
    ;;
  commit)
    git fetch -q public main
    parent=$(git rev-parse public/main)
    if [ "$(git rev-parse "$parent^{tree}")" = "$tree" ]; then
      echo "public/main already has this tree" >&2; exit 0
    fi
    message="$(git log -1 --format=%s "$commit")

Curated public tree of $(git rev-parse --short=12 "$commit") ($count files)."
    public_commit=$(git commit-tree "$tree" -p "$parent" -m "$message")
    echo "$public_commit"
    ;;
  *) echo "unknown mode $mode" >&2; exit 1 ;;
esac
