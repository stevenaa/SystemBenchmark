.PHONY: all build debug test clean

NPROC := $(shell nproc 2>/dev/null || echo 1)
RELEASE_DIR := build/obj/release
DEBUG_DIR := build/obj/debug

all: build

build:
	@mkdir -p $(RELEASE_DIR) build/bin build/lib
	cmake -S . -B $(RELEASE_DIR) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(RELEASE_DIR) -j$(NPROC)

debug:
	@mkdir -p $(DEBUG_DIR) build/bin build/lib
	cmake -S . -B $(DEBUG_DIR) -DCMAKE_BUILD_TYPE=Debug
	cmake --build $(DEBUG_DIR) -j$(NPROC)

test:
	@mkdir -p build/bin
	@tests="$$(find tests -maxdepth 1 -name 'test_*.cpp' 2>/dev/null)"; \
	if [ -z "$$tests" ]; then \
		echo "No tests found in tests/"; \
	else \
		for t in $$tests; do \
			name="$$(basename "$$t" .cpp)"; \
			echo "Building & running $$name..."; \
			g++ -std=c++20 -O2 -Wall -Wextra -Iinclude "$$t" -o "build/bin/$$name" && "./build/bin/$$name" || exit 1; \
		done; \
	fi

clean:
	rm -rf build/
