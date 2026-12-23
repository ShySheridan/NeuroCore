#!/bin/sh
set -eu

case $1 in
    /*) download=$1 ;;
    *) download=$PWD/$1 ;;
esac
work=$(mktemp -d "${TMPDIR:-/tmp}/neurocore-download.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM

mkdir "$work/data" "$work/bin"
cat > "$work/bin/curl" <<'CURL'
#!/bin/sh
set -eu
[ "$3" = --output ]
printf 'download\n' >> "$LOG"
case "$MODE" in
    interrupted) printf 'partial' > "$4"; exit 18 ;;
    race) printf 'other writer' > train-images-idx3-ubyte ;;
    offline) exit 22 ;;
esac
printf 'remote' | gzip -c > "$4"
CURL
chmod +x "$work/bin/curl"
export PATH="$work/bin:$PATH" LOG="$work/requests"
target=$work/data/train-images-idx3-ubyte
printf 'local' | gzip -c > "$target.gz"
cp "$target.gz" "$work/original.gz"
printf 'existing' > "$work/data/train-labels-idx1-ubyte"
MODE=online sh "$download" "$work/data"
cmp "$work/original.gz" "$target.gz"
[ "$(cat "$target")" = local ]
[ "$(cat "$work/data/train-labels-idx1-ubyte")" = existing ]
[ "$(cat "$work/data/t10k-images-idx3-ubyte")" = remote ]
[ "$(wc -l < "$LOG")" -eq 2 ]
MODE=offline sh "$download" "$work/data"
[ "$(wc -l < "$LOG")" -eq 2 ]

for mode in interrupted race corrupt
do
    parent=$work/$mode
    mkdir "$parent"
    file=$parent/train-images-idx3-ubyte
    if [ "$mode" = corrupt ]; then
        printf 'invalid gzip' > "$file.gz"
    fi
    if MODE=$mode sh "$download" "$parent"; then
        exit 1
    fi
    if [ "$mode" = race ]; then
        [ "$(cat "$file")" = 'other writer' ]
    else
        [ ! -e "$file" ]
    fi
    [ -z "$(find "$parent" -name '.mnist.*' -print)" ]
done
[ "$(cat "$work/corrupt/train-images-idx3-ubyte.gz")" = 'invalid gzip' ]

mkdir -p "$work/other/data"
(cd "$work" && CDPATH="$work/other" MODE=offline sh "$download" data)
[ -z "$(ls -A "$work/other/data")" ]
