#!/bin/sh
set -eu

work=$(mktemp -d "${TMPDIR:-/tmp}/neurocore-streams.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
"$1" "$work/data" --fixture >/dev/null

# Дублируем дескриптор, открытый только для чтения, в проверяемый поток.
exec 3</dev/null
expect_failure() {
    stream=$1
    shift
    status=0
    if [ "$stream" = stdout ]; then
        "$@" >&3 || status=$?
    else
        "$@" 2>&3 || status=$?
    fi
    if [ "$status" -ne 1 ]; then
        echo "Ошибка записи в $stream программы $1, ожидался код 1, получен $status" >&2
        exit 1
    fi
}

expect_failure stdout "$2" "$work/data" 1
expect_failure stderr "$2" "$work/data" 1
expect_failure stdout "$3"
if [ "$5" = ON ]; then
    expect_failure stderr "$3"
fi
expect_failure stdout "$4"
