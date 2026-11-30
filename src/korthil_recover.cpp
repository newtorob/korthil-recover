#pragma STDC FP_CONTRACT OFF
// Korthil Open-Source Recovery Binary (korthil-recover, MIT Licensed).
// Restores standalone and fine-tune lineage .korthil archives to exact SHA-256 .safetensors.
#include "korthil_decode.h"

static void write_err(const char* msg) {
    if (write(STDERR_FILENO, msg, std::strlen(msg)) < 0) {}
    if (write(STDERR_FILENO, "\n", 1) < 0) {}
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            write_err("Usage: korthil-recover recover [--base <base.safetensors>] <model.korthil> <out.safetensors>");
            return 1;
        }
        if (std::strcmp(argv[1], "recover") == 0) {
            if (argc == 4) {
                korthil::recover_korthil_file(argv[2], argv[3], nullptr);
                return 0;
            }
            if (argc == 6 && std::strcmp(argv[2], "--base") == 0) {
                korthil::recover_korthil_file(argv[4], argv[5], argv[3]);
                return 0;
            }
            require(false, "Usage: korthil-recover recover [--base <base.safetensors>] <model.korthil> <out.safetensors>");
        }
        write_err("Unknown command. Expected: recover");
        return 1;
    } catch (const std::exception& e) {
        write_err(e.what());
        return 2;
    }
}
