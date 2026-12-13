# Build llama.cpp at a pinned release with CUDA for the T4 (compute capability 7.5). Takes about 10-15 minutes.
build_started = time.monotonic()
source = BUILD / "llama.cpp"
if not (source / "build" / "bin" / "llama-server").exists():
    subprocess.run(["git", "clone", "--depth", "1", "--branch", LLAMA_CPP_TAG,
                    "https://github.com/ggml-org/llama.cpp", str(source)], check=True)
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != LLAMA_CPP_COMMIT:
        raise RuntimeError(f"tag {LLAMA_CPP_TAG} now points at {head}, expected {LLAMA_CPP_COMMIT}")
    subprocess.run(["cmake", "-S", str(source), "-B", str(source / "build"), "-DGGML_CUDA=ON",
                    "-DCMAKE_CUDA_ARCHITECTURES=75", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                    "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(source / "build"), "--target", "llama-server", "-j", str(os.cpu_count())],
                   check=True)
SERVER_BIN = source / "build" / "bin" / "llama-server"
run_info["llama_cpp_build_seconds"] = round(time.monotonic() - build_started, 1)
print("built", SERVER_BIN, "in", run_info["llama_cpp_build_seconds"], "s")
