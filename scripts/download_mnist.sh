#!/bin/sh
set -eu

unset CDPATH
destination=${1:-data/mnist}
case "$destination" in
    -*) destination=./$destination ;;
esac
mkdir -p "$destination"
cd "$destination"
work=$(mktemp -d ./.mnist.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM

base_url=https://storage.googleapis.com/cvdf-datasets/mnist
for file in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte
do
    if [ -f "$file" ]; then
        continue
    fi
    if [ -e "$file" ] || [ -L "$file" ]; then
        echo "Не удалось создать файл $file. Путь занят." >&2
        exit 1
    fi
    archive=$file.gz
    if [ ! -f "$archive" ]; then
        archive=$work/$file.gz
        curl --fail --location --output "$archive" "$base_url/$file.gz"
    fi
    gzip -dc < "$archive" > "$work/$file"
    # Публикуем только полностью распакованный файл. ln не заменяет чужой IDX.
    ln "$work/$file" .
done
