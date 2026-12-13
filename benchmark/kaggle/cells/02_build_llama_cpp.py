# Build llama.cpp at a pinned release with CUDA for the T4 (compute capability 7.5). Takes about 10-15 minutes.
# Runs first so a build problem shows within minutes, before the model download and the embeddings.
import shutil

build_started = time.monotonic()
source = BUILD / "llama.cpp"
build_dir = source / "build"


def cuda_driver_library() -> str | None:
    """CMake's FindCUDAToolkit looks for an unversioned libcuda.so; Kaggle's image has none on its search path."""
    patterns = ["/usr/local/cuda*/lib64/stubs/libcuda.so", "/usr/local/cuda*/targets/*/lib/stubs/libcuda.so",
                "/usr/local/cuda*/**/stubs/libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so*",
                "/usr/lib64-nvidia/libcuda.so*", "/usr/local/nvidia/lib64/libcuda.so*", "/usr/lib64/libcuda.so*"]
    for pattern in patterns:
        found = sorted(glob.glob(pattern, recursive=True))
        if found:
            return found[0]
    listed = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout
    match = _re.search(r"libcuda\.so(?:\.1)? .*=> (\S+)", listed)
    return match[1] if match else None


def configure(extra: list[str]) -> bool:
    shutil.rmtree(build_dir, ignore_errors=True)
    command = ["cmake", "-S", str(source), "-B", str(build_dir), "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
               "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DCMAKE_BUILD_TYPE=Release", *extra]
    result = subprocess.run(command, capture_output=True, text=True)
    (WORK / "cmake_configure.log").write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        print(result.stderr[-2000:])
    return result.returncode == 0


if not (build_dir / "bin" / "llama-server").exists():
    if not source.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", LLAMA_CPP_TAG,
                        "https://github.com/ggml-org/llama.cpp", str(source)], check=True)
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != LLAMA_CPP_COMMIT:
        raise RuntimeError(f"tag {LLAMA_CPP_TAG} now points at {head}, expected {LLAMA_CPP_COMMIT}")
    driver = cuda_driver_library()
    print("CUDA driver library for linking:", driver)
    attempts = ([("driver library given", [f"-DCUDA_cuda_driver_LIBRARY={driver}"])] if driver else [])
    attempts.append(("no direct driver link (GGML_CUDA_NO_VMM)", ["-DGGML_CUDA_NO_VMM=ON"]))
    for name, extra in attempts:
        if configure(extra):
            run_info["llama_cpp_cmake"] = {"mode": name, "args": extra}
            print("configured with", name)
            break
        print("configure failed with", name)
    else:
        raise RuntimeError("llama.cpp would not configure; cmake_configure.log in the Output tab has the details")
    subprocess.run(["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", str(os.cpu_count())],
                   check=True)
SERVER_BIN = build_dir / "bin" / "llama-server"
version = subprocess.run([str(SERVER_BIN), "--version"], capture_output=True, text=True)
print((version.stdout + version.stderr).strip()[-400:])
run_info["llama_cpp_build_seconds"] = round(time.monotonic() - build_started, 1)
print("built", SERVER_BIN, "in", run_info["llama_cpp_build_seconds"], "s")
