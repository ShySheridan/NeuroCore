CMAKE ?= cmake

.PHONY: all
all:
	"$(CMAKE)" -S . -B build-release -DCMAKE_BUILD_TYPE=Release
	"$(CMAKE)" --build build-release --config Release
