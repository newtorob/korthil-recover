UNAME_S  := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
CXX      ?= clang++
SIZE_OPT := -Oz
else
CXX      ?= g++
SIZE_OPT := -Os
endif
CXXFLAGS := -std=c++20 -ffp-contract=off
BIN      := bin

.PHONY: all clean test verify-deps

all: $(BIN)/korthil-recover verify-deps

$(BIN):
	mkdir -p $(BIN)

$(BIN)/korthil-recover: src/korthil_recover.cpp src/korthil_decode.h src/owned_io.h | $(BIN)
	$(CXX) $(CXXFLAGS) $(SIZE_OPT) src/korthil_recover.cpp -o $@
	strip $@

$(BIN)/korthil-recover-sanitize: src/korthil_recover.cpp src/korthil_decode.h src/owned_io.h | $(BIN)
	$(CXX) $(CXXFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer src/korthil_recover.cpp -o $@

verify-deps: $(BIN)/korthil-recover
	@echo "--- Binary footprint ---"
	@ls -lh $(BIN)/korthil-recover
ifeq ($(UNAME_S),Darwin)
	@echo "--- OS-only linkage check (macOS) ---"
	@otool -L $(BIN)/korthil-recover
else
	@echo "--- OS-only linkage check (Linux) ---"
	@ldd $(BIN)/korthil-recover
endif

test: $(BIN)/korthil-recover $(BIN)/korthil-recover-sanitize verify-deps
	@rm -f /tmp/korthil_test_standalone.safetensors /tmp/korthil_test_lineage.safetensors /tmp/korthil_test_ulp_v3.safetensors
	@PATH="" ./$(BIN)/korthil-recover-sanitize recover test_vectors/standalone.korthil /tmp/korthil_test_standalone.safetensors
	@PATH="" ./$(BIN)/korthil-recover-sanitize recover --base test_vectors/base.safetensors test_vectors/lineage.korthil /tmp/korthil_test_lineage.safetensors
	@PATH="" ./$(BIN)/korthil-recover-sanitize recover --base test_vectors/base.safetensors test_vectors/lineage_ulp_v3.korthil /tmp/korthil_test_ulp_v3.safetensors
	@python3 -c 'import hashlib, pathlib; \
	  s1 = hashlib.sha256(pathlib.Path("/tmp/korthil_test_standalone.safetensors").read_bytes()).hexdigest(); \
	  e1 = pathlib.Path("test_vectors/standalone.sha256").read_text().strip(); \
	  assert s1 == e1, f"standalone mismatch: {s1} != {e1}"; \
	  s2 = hashlib.sha256(pathlib.Path("/tmp/korthil_test_lineage.safetensors").read_bytes()).hexdigest(); \
	  e2 = pathlib.Path("test_vectors/lineage.sha256").read_text().strip(); \
	  assert s2 == e2, f"lineage mismatch: {s2} != {e2}"; \
	  s3 = hashlib.sha256(pathlib.Path("/tmp/korthil_test_ulp_v3.safetensors").read_bytes()).hexdigest(); \
	  assert s3 == e2, f"ulp_v3 mismatch: {s3} != {e2}"; \
	  print("PASS: standalone SP-WIN3 v2, --base lineage FRC v2, and --base lineage ULP v3 SHA-256 recovery exact under ASan+UBSan and PATH=\"\"")'
	@rm -f /tmp/korthil_test_standalone.safetensors /tmp/korthil_test_lineage.safetensors /tmp/korthil_test_ulp_v3.safetensors

clean:
	rm -rf $(BIN)
