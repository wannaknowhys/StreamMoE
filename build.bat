@echo off
setlocal enabledelayedexpansion
set VSCMD_SKIP_SENDTELEMETRY=1
set "STREAMMOE_SCRIPT_CL=!CL! /DSTREAMMOE_BUILD_VIA_SCRIPT=1"
set "CL=!STREAMMOE_SCRIPT_CL!"
rem =====================================================================
rem  StreamMoE Build Utility (thin dispatcher)
rem  Build rules live in CMakeLists.txt; this file only forwards to
rem  cmake + ninja (Windows). On POSIX use `make` (Makefile dispatches the
rem  same cmake rules).
rem  Usage: build.bat [build|llamalibs|test|convert|clean] [tag]
rem    tag   = build flavor sub-path under build\, default = main
rem  Artifacts per tag: bin\ (exe + libomp.dll), llama-build\ (vendored libllama),
rem                      cmake\ (cmake cache / intermediates).
rem =====================================================================

rem cmake/ninja/clang paths use FORWARD slashes - backslash \D etc. is an
rem invalid escape in CMake string parsing (vendored llamalibs already did this).
if "%CMAKE%"=="" if exist "F:/Dev/cmake/bin/cmake.exe" set CMAKE=F:/Dev/cmake/bin/cmake.exe
if "%CMAKE%"=="" for /f "delims=" %%I in ('where cmake.exe 2^>nul') do if "%CMAKE%"=="" set "CMAKE=%%~fI"
if not "%CMAKE%"=="" set "CMAKE=!CMAKE:\=/!"
if "%NINJA%"=="" if exist "F:/Dev/cmake/bin/ninja.exe" set NINJA=F:/Dev/cmake/bin/ninja.exe
if "%NINJA%"=="" for /f "delims=" %%I in ('where ninja.exe 2^>nul') do if "%NINJA%"=="" set "NINJA=%%~fI"
if not "%NINJA%"=="" set "NINJA=!NINJA:\=/!"
if "%CLANG%"=="" if exist "F:/Dev/LLVM/bin/clang-cl.exe" set CLANG=F:/Dev/LLVM/bin/clang-cl.exe
if "%CLANG%"=="" if exist "C:/Program Files/LLVM/bin/clang-cl.exe" set CLANG=C:/Program Files/LLVM/bin/clang-cl.exe
if "%CLANG%"=="" for /f "delims=" %%I in ('where clang-cl.exe 2^>nul') do if "%CLANG%"=="" set "CLANG=%%~fI"
if not "%CLANG%"=="" set "CLANG=!CLANG:\=/!"
if "%CLANGXX%"=="" set "CLANGXX=!CLANG!"
if "%RC%"=="" if exist "F:/Dev/LLVM/bin/llvm-rc.exe" set RC=F:/Dev/LLVM/bin/llvm-rc.exe
if "%RC%"=="" if exist "C:/Program Files/LLVM/bin/llvm-rc.exe" set RC=C:/Program Files/LLVM/bin/llvm-rc.exe
if "%RC%"=="" for /f "delims=" %%I in ('where llvm-rc.exe 2^>nul') do if "%RC%"=="" set "RC=%%~fI"
if not "%RC%"=="" set "RC=!RC:\=/!"
if "%LIBOMP%"=="" if exist "F:/Dev/LLVM/lib/libomp.lib" set LIBOMP=F:/Dev/LLVM/lib/libomp.lib
if "%LIBOMP%"=="" if exist "C:/Program Files/LLVM/lib/libomp.lib" set LIBOMP=C:/Program Files/LLVM/lib/libomp.lib
if "%LIBOMP_DLL%"=="" if exist "F:\Dev\LLVM\bin\libomp.dll" set LIBOMP_DLL=F:\Dev\LLVM\bin\libomp.dll
if "%LIBOMP_DLL%"=="" if exist "C:\Program Files\LLVM\bin\libomp.dll" set LIBOMP_DLL=C:\Program Files\LLVM\bin\libomp.dll

set CMD=%1
if "%CMD%"=="" set CMD=build
set TAG=%2
if "%TAG%"=="" set TAG=main
if "%TAG%"=="main" set TAG=StreamMoE
set NAME=%3
set OUT=build\%TAG%
set LLAMA_BUILD=%OUT%\llama-build

if "%CMD%"=="llamalibs" goto llamalibs
if "%CMD%"=="build" goto build
if "%CMD%"=="test" goto test
if "%CMD%"=="sim" goto sim
if "%CMD%"=="clean" goto clean
if "%CMD%"=="convert" goto convert
if "%CMD%"=="harness" goto harness
if "%CMD%"=="history" goto history
if "%CMD%"=="history-clean" goto history_clean
if "%CMD%"=="asan" goto asan
echo Unknown command: %CMD%
goto help

:llamalibs
if "%TAG%"=="dual" goto llamalibs_dual
if "%TAG%"=="both" goto llamalibs_dual
echo [StreamMoE] Building vendored libllama static libs into %LLAMA_BUILD% ...
if not exist "%LLAMA_BUILD%" mkdir "%LLAMA_BUILD%"
rem Device-backend switches are forwarded from the environment (empty = OFF).
rem Set them to ON to enable: GGML_CUDA GGML_HIP GGML_METAL GGML_SYCL GGML_VULKAN
rem (multiple can be ON at once - llama.cpp schedules layers across registered
rem backends via --split-mode/--tensor-split). LLAMA_BUILD_TOOLS controls the
rem upstream llama-cli/llama-server build (default ON).
if "%LLAMA_BUILD_TOOLS%"=="" set LLAMA_BUILD_TOOLS=ON
rem STREAM_MOE features by tag (build.bat llamalibs <tag>). Feature macros are
rem defined by the vendored root CMakeLists from -DSTREAM_MOE_FEATURES (whole
rem build), not passed via CMAKE_CXX_FLAGS.
rem   main                  -> alias for StreamMoE (below)
rem   StreamMoE             -> route_b + vulkan + cuda dynamic backend DLLs
rem                            (GGML_BACKEND_DL=ON, GGML_CPU_ALL_VARIANTS=ON,
rem                            NO prefill export - flagship dialogue / serving)
rem   upstream_dump         -> prefill_export   (prefill export, no vulkan baseline)
rem   upstream_vulkan_dump  -> prefill_export   (prefill export + vulkan, for Vulkan0 comparison)
rem   StreamMoE_dump        -> route_b,prefill_export + vulkan + cuda dynamic
rem                            backend DLLs (full StreamMoE export; vs upstream_dump)
rem   StreamMoE_cuda        -> route_b + vulkan + cuda (dual-backend tag: the
rem                            CUDA0 device-pool path via async DMA; the P100
rem                            runs CUDA because TCC hides it from Vulkan)
rem   StreamMoE_latest      -> StreamMoE_dump + STREAM_MOE_LATEST (in-progress
rem                            features default ON, NO diagnostics). The build to
rem                            run when reproducing a feature bug.
rem   StreamMoE_dump_dbg    -> StreamMoE_latest + STREAM_MOE_TEMP (diagnostic
rem                            dumps/prints compiled in). Same as latest, only the
rem                            dbg dump/print differ.
set STREAM_MOE_FEATURES=
if "%TAG%"=="main"                 set STREAM_MOE_FEATURES=route_b
if "%TAG%"=="StreamMoE"            set STREAM_MOE_FEATURES=route_b
if "%TAG%"=="upstream_dump"        set STREAM_MOE_FEATURES=prefill_export
if "%TAG%"=="upstream_vulkan_dump" set STREAM_MOE_FEATURES=prefill_export
if "%TAG%"=="StreamMoE_dump"       set STREAM_MOE_FEATURES=route_b,prefill_export
if "%TAG%"=="StreamMoE_latest"     set STREAM_MOE_FEATURES=route_b,prefill_export
if "%TAG%"=="StreamMoE_dump_dbg"   set STREAM_MOE_FEATURES=route_b,prefill_export
if "%TAG%"=="StreamMoE_cuda"       set STREAM_MOE_FEATURES=route_b
rem ---- in-progress compile-time feature switches --------------------------
rem   STREAM_MOE_LATEST = the "latest features" macro: in-progress features (e.g.
rem   compact interval packing) default ON. Set by the StreamMoE_latest and
rem   StreamMoE_dump_dbg tags. Per AGENTS.md 15 a landed feature is never rolled
rem   back to green; a failing regression means "the feature is broken", not
rem   "gate it off". Production StreamMoE_dump stays stable (feature off).
rem   STREAM_MOE_TEMP = temporary diagnostic code (dumps/prints; see
rem   PROJECT_STRUCTURE.md §10). All diagnostics are #ifdef STREAM_MOE_TEMP and
rem   must stay gated; only StreamMoE_dump_dbg compiles them in.
set STREAM_MOE_LATEST_FLAG=
if "%TAG%"=="StreamMoE_latest"     set STREAM_MOE_LATEST_FLAG=-DSTREAM_MOE_LATEST
if "%TAG%"=="StreamMoE_dump_dbg"   set STREAM_MOE_LATEST_FLAG=-DSTREAM_MOE_LATEST
set STREAM_MOE_TEMP_FLAG=
if "%TAG%"=="StreamMoE_dump_dbg"   set STREAM_MOE_TEMP_FLAG=-DSTREAM_MOE_TEMP
rem ---- build type by tag ----
rem   StreamMoE_latest / StreamMoE_dump_dbg use RelWithDebInfo (clang-cl: /O2 /Ob1
rem   /Zi + /debug link) = production optimization + MSVC-compatible PDB.
rem   Timing/numerics stay ~Release (reproducible async/scheduler hangs), and the
rem   PDB allows a debugger (lldb / VS) to attach and symbolicate. Deliberately NOT
rem   Debug: /Od would shift async/DIO timing and CMake try_compile would add /RTC1
rem   (the clang-cl ASan conflict of the `asan` branch); RelWithDebInfo keeps both
rem   concerns off.
set STREAM_MOE_BUILD_TYPE=Release
if "%TAG%"=="StreamMoE_latest"     set STREAM_MOE_BUILD_TYPE=RelWithDebInfo
if "%TAG%"=="StreamMoE_dump_dbg"   set STREAM_MOE_BUILD_TYPE=RelWithDebInfo
rem ---- CPU arch + backend by tag ----
rem   main -> StreamMoE: dynamic multi-DLL build (BUILD_SHARED_LIBS=ON,
rem         GGML_BACKEND_DL=ON, GGML_NATIVE=OFF, GGML_CPU_ALL_VARIANTS=ON):
rem         official runtime-dispatched ggml-cpu-*.dll + ggml-vulkan.dll + ggml-cuda.dll.
rem   upstream_dump: static prefill export, no vulkan (clean upstream baseline).
rem   upstream_vulkan_dump: static vulkan backend for Vulkan0 comparison.
rem   StreamMoE_dump: dynamic multi-DLL export build (route_b,prefill_export +
rem         ggml-cpu-*.dll + ggml-vulkan.dll + ggml-cuda.dll); runs default to CPU
rem         unless --dense-placement / --moe-expert-pools / -ngl is given.
rem   StreamMoE_dump_dbg: dynamic multi-DLL diagnostic build (RelWithDebInfo +
rem         STREAM_MOE_LATEST + STREAM_MOE_TEMP + ggml-cpu-*.dll + ggml-vulkan.dll + ggml-cuda.dll).
rem   StreamMoE_latest / StreamMoE_cuda: static builds (-march=znver3).
set STREAM_MOE_DL=OFF
if "%TAG%"=="StreamMoE"          set STREAM_MOE_DL=ON
if "%TAG%"=="StreamMoE_dump"     set STREAM_MOE_DL=ON
if "%TAG%"=="StreamMoE_dump_dbg" set STREAM_MOE_DL=ON
set STREAM_MOE_SHARED=OFF
set STREAM_MOE_BACKEND_DL=OFF
set STREAM_MOE_NATIVE=ON
set STREAM_MOE_CPU_VARIANTS=OFF
set STREAM_MOE_CPU_FLAGS=-march=znver3
set STREAM_MOE_MSVC_RT=MultiThreaded
if "%STREAM_MOE_DL%"=="ON" set STREAM_MOE_SHARED=ON
if "%STREAM_MOE_DL%"=="ON" set STREAM_MOE_BACKEND_DL=ON
if "%STREAM_MOE_DL%"=="ON" set STREAM_MOE_NATIVE=OFF
if "%STREAM_MOE_DL%"=="ON" set STREAM_MOE_CPU_VARIANTS=ON
if not "%GGML_CPU_ALL_VARIANTS%"=="" set STREAM_MOE_CPU_VARIANTS=%GGML_CPU_ALL_VARIANTS%
if "%STREAM_MOE_DL%"=="ON" set STREAM_MOE_CPU_FLAGS=
if "%STREAM_MOE_DL%"=="ON" set STREAM_MOE_MSVC_RT=MultiThreadedDLL
set GGML_VULKAN_DEFAULT=OFF
if "%STREAM_MOE_DL%"=="ON"          set GGML_VULKAN_DEFAULT=ON
if "%TAG%"=="upstream_vulkan_dump" set GGML_VULKAN_DEFAULT=ON
if "%TAG%"=="StreamMoE_latest"     set GGML_VULKAN_DEFAULT=ON
if "%TAG%"=="StreamMoE_dump_dbg"   set GGML_VULKAN_DEFAULT=ON
if "%TAG%"=="StreamMoE_cuda"       set GGML_VULKAN_DEFAULT=ON
rem env GGML_VULKAN=OFF still overrides (e.g. to rebuild a CPU-only StreamMoE_dump
rem for an IDENTICAL baseline regression - see baseline_regression/README.md).
if "%GGML_VULKAN%"=="" set GGML_VULKAN=%GGML_VULKAN_DEFAULT%
set GGML_CUDA_DEFAULT=OFF
if "%STREAM_MOE_DL%"=="ON"    set GGML_CUDA_DEFAULT=ON
if "%TAG%"=="StreamMoE_cuda"  set GGML_CUDA_DEFAULT=ON
if "%GGML_CUDA%"==""  set GGML_CUDA=%GGML_CUDA_DEFAULT%
if "%GGML_HIP%"==""   set GGML_HIP=OFF
if "%GGML_METAL%"=="" set GGML_METAL=OFF
if "%GGML_SYCL%"==""  set GGML_SYCL=OFF
rem vulkan-shaders-gen sub-cmake runs its own configure and inherits the
rem environment: make our ninja + clang visible via PATH. (The toolchain-file
rem hook is cross-compile-only, and the raw VULKAN_SHADER_GEN_CMAKE_ARGS -D is
rem cleared by ggml-vulkan's `set(VULKAN_SHADER_GEN_CMAKE_ARGS "")`.)
if "%GGML_VULKAN%"=="ON" (
    rem split dir-extraction from the PATH assignment: expanding %PATH% inside
    rem `for ... in (...)` breaks when PATH contains "(x86)" (cmd treats the `)`
    rem of (x86) as the end of the for list -> "此时不应有 \VMware\VMware").
    for %%I in ("%NINJA%") do set NINJA_DIR=%%~dpI
    for %%I in ("%CLANG%") do set CLANG_DIR=%%~dpI
    set PATH=!NINJA_DIR!;!CLANG_DIR!;!PATH!
    set VULKAN_TOOLCHAIN_ARGS=
) else set VULKAN_TOOLCHAIN_ARGS=
rem CUDA toolchain (Phase 2): nvcc's host compiler must be VS2019's cl (MSVC
rem 14.29) - nvcc 12.6 refuses VS 18's cl, and -allow-unsupported-compiler
rem makes cudafe++ crash (see F:/Dev/cuda-toolkit-install/NVCC_RECIPE.md).
rem Single-line ifs (no parenthesised block): the (x86) in the VS2019 path
rem would terminate a (...) block early, like the PATH comment above.
rem Use full paths: the MCP shell env does not see CUDA_PATH.
set CUDA_TOOLCHAIN_ARGS=
if "%GGML_CUDA%"=="ON" call :resolve_cuda_env
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
if "%GGML_CUDA%"=="ON" set CUDA_TOOLCHAIN_ARGS=-DCMAKE_CUDA_COMPILER="!CUDA_TOOLKIT_ROOT_FWD!/bin/nvcc.exe" -DCMAKE_CUDA_HOST_COMPILER="!CUDA_HOST_COMPILER_FWD!" -DCMAKE_CUDA_ARCHITECTURES=!CUDA_ARCHS! -DCUDAToolkit_ROOT="!CUDA_TOOLKIT_ROOT_FWD!"
if exist "%LLAMA_BUILD%\CMakeCache.txt" (
    findstr /C:"BUILD_SHARED_LIBS:BOOL=!STREAM_MOE_SHARED!" "%LLAMA_BUILD%\CMakeCache.txt" >nul
    if errorlevel 1 (
        echo [StreamMoE] BUILD_SHARED_LIBS flipped to !STREAM_MOE_SHARED! - wiping %LLAMA_BUILD% and %OUT%\cmake ...
        if exist "%LLAMA_BUILD%" rmdir /s /q "%LLAMA_BUILD%"
        if exist "%OUT%\cmake" rmdir /s /q "%OUT%\cmake"
        mkdir "%LLAMA_BUILD%"
    )
)
"%CMAKE%" -S third_party/llama.cpp -B "%LLAMA_BUILD%" -G Ninja ^
    -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
    -DCMAKE_C_COMPILER="%CLANG%" ^
    -DCMAKE_CXX_COMPILER="%CLANGXX%" ^
    -DCMAKE_RC_COMPILER="%RC%" ^
    -DCMAKE_BUILD_TYPE=%STREAM_MOE_BUILD_TYPE% -DBUILD_SHARED_LIBS=%STREAM_MOE_SHARED% -DGGML_BACKEND_DL=%STREAM_MOE_BACKEND_DL% ^
    -DCMAKE_MSVC_RUNTIME_LIBRARY=%STREAM_MOE_MSVC_RT% ^
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=%LLAMA_BUILD_TOOLS% ^
    -DLLAMA_ALL_WARNINGS=OFF ^
    -DLLAMA_CURL=OFF -DGGML_CCACHE=OFF -DGGML_OPENMP=ON -DGGML_NATIVE=%STREAM_MOE_NATIVE% -DGGML_CPU_ALL_VARIANTS=%STREAM_MOE_CPU_VARIANTS% ^
    -DGGML_VULKAN=%GGML_VULKAN% -DGGML_CUDA=%GGML_CUDA% -DGGML_HIP=%GGML_HIP% ^
    -DGGML_METAL=%GGML_METAL% -DGGML_SYCL=%GGML_SYCL% ^
    -DCMAKE_C_FLAGS="-Wno-cast-qual %STREAM_MOE_CPU_FLAGS%" -DCMAKE_CXX_FLAGS="-Wno-cast-qual /EHsc %STREAM_MOE_CPU_FLAGS% %STREAM_MOE_LATEST_FLAG% %STREAM_MOE_TEMP_FLAG%" ^
    -DSTREAM_MOE_FEATURES="%STREAM_MOE_FEATURES%" ^
    -DOpenMP_C_FLAGS=-Xclang;-fopenmp -DOpenMP_CXX_FLAGS=-Xclang;-fopenmp ^
    -DOpenMP_C_LIB_NAMES=libomp -DOpenMP_CXX_LIB_NAMES=libomp ^
    -DOpenMP_libomp_LIBRARY="%LIBOMP%" %VULKAN_TOOLCHAIN_ARGS% %CUDA_TOOLCHAIN_ARGS%
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
if /i "%LLAMA_BUILD_TOOLS%"=="OFF" (
    "%NINJA%" -C "%LLAMA_BUILD%" llama ggml-cpu
) else (
    "%NINJA%" -C "%LLAMA_BUILD%" llama llama-cli llama-server
)
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
rem OpenMP runtime DLL lives in the LLVM bin dir (lib/libomp.dll does not exist) -
rem copy it next to the binaries or llama-server dies with STATUS_DLL_NOT_FOUND.
copy /Y "%LIBOMP_DLL%" "%LLAMA_BUILD%\bin\libomp.dll" >nul
if %ERRORLEVEL% NEQ 0 (
    echo [-] failed to copy libomp.dll from "%LIBOMP_DLL%"
    exit /b %ERRORLEVEL%
)
echo [+] llamalibs done for tag %TAG% (libllama + llama-cli + llama-server)
exit /b 0

:llamalibs_dual
rem The regression suite (baseline_regression/run_baseline.bat, verify_places.js,
rem smoke_cli.js) consumes three tags: the release dialogue build (StreamMoE),
rem the dump/export build (StreamMoE_dump) and the clean upstream reference
rem (upstream_dump). Rebuild all three atomically so no stale binary can be
rem verified against a newer source tree.
echo [StreamMoE] Building DUAL tags: StreamMoE (release) + StreamMoE_dump (test/dump) + upstream_dump (reference) ...
call "%~f0" llamalibs StreamMoE
if errorlevel 1 ( echo [-] StreamMoE build failed & exit /b 1 )
call "%~f0" llamalibs StreamMoE_dump
if errorlevel 1 ( echo [-] StreamMoE_dump build failed & exit /b 1 )
call "%~f0" llamalibs upstream_dump
if errorlevel 1 ( echo [-] upstream_dump build failed & exit /b 1 )
echo [+] Triple build completed successfully (StreamMoE + StreamMoE_dump + upstream_dump).
exit /b 0

:test
rem  iron-rule guard (docs/GRAPH_PARTITION.md): no raw tensor-data memcpy
node scripts\check_tensor_data.js
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
if not exist "%LLAMA_BUILD%\src\llama.lib" (
    echo [-] libllama libs missing for tag %TAG%. Run first: build.bat llamalibs %TAG%
    exit /b 1
)
echo [StreamMoE] Configuring + building tests (tag %TAG%) ...
set TEST_MSVC_RT=MultiThreaded
if exist "%LLAMA_BUILD%\bin\llama.dll" set TEST_MSVC_RT=MultiThreadedDLL
set TEST_NEED_CUDA=OFF
if exist "%LLAMA_BUILD%\bin\ggml-cuda.dll" set TEST_NEED_CUDA=ON
if "%TAG%"=="StreamMoE_cuda" set TEST_NEED_CUDA=ON
if "%GGML_CUDA%"=="ON" set TEST_NEED_CUDA=ON
set TEST_CUDA_ARGS=
if "%TEST_NEED_CUDA%"=="ON" call :resolve_cuda_env
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
if "%TEST_NEED_CUDA%"=="ON" set TEST_CUDA_ARGS=-DCUDAToolkit_ROOT="!CUDA_TOOLKIT_ROOT_FWD!"
if "%TEST_NEED_CUDA%"=="ON" set "PATH=!CUDA_TOOLKIT_ROOT!\bin;!PATH!"
"%CMAKE%" -S . -B "%OUT%\cmake" -G Ninja ^
    -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
    -DCMAKE_C_COMPILER="%CLANG%" ^
    -DCMAKE_CXX_COMPILER="%CLANGXX%" ^
    -DCMAKE_RC_COMPILER="%RC%" ^
    -DCMAKE_MSVC_RUNTIME_LIBRARY=%TEST_MSVC_RT% ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DLLAMA_BUILD_DIR="%CD%\%LLAMA_BUILD%" ^
    -DSTREAMMOE_LIBOMP="%LIBOMP%" %TEST_CUDA_ARGS%
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo [StreamMoE] Building unit-test executables ...
rem test_async_dio is DISABLED (SoA refactor - see CMakeLists.txt) - keep the
rem list in sync with the enabled test targets there.
"%NINJA%" -C "%OUT%\cmake" test_async_dio_engine test_moe_loader test_profiler test_scheduler test_slot test_mix_plan test_scatter_plan test_device_cuda
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
copy /Y "%LIBOMP_DLL%" "%OUT%\bin\libomp.dll" >nul
if exist "%LLAMA_BUILD%\bin\*.dll" copy /Y "%LLAMA_BUILD%\bin\*.dll" "%OUT%\bin\" >nul
echo [StreamMoE] Running ctest ...
"%NINJA%" -C "%OUT%\cmake" test
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo [+] All unit tests passed for tag %TAG%!
exit /b 0

:sim
"%CMAKE%" -S . -B "%OUT%\cmake" -G Ninja -DCMAKE_MAKE_PROGRAM="%NINJA%" -DCMAKE_C_COMPILER="%CLANG%" -DCMAKE_CXX_COMPILER="%CLANGXX%" -DCMAKE_RC_COMPILER="%RC%" -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_DIR="%CD%\%LLAMA_BUILD%" -DSTREAMMOE_LIBOMP="%LIBOMP%"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
"%NINJA%" -C "%OUT%\cmake" sim_scheduler
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
copy /Y "%LIBOMP_DLL%" "%OUT%\bin\libomp.dll" >nul
"%OUT%\bin\sim_scheduler.exe" %3
exit /b %ERRORLEVEL%

:asan
rem ASan (AddressSanitizer) llama-server with route-B, using MSVC cl.exe - see
rem docs/ASAN_BUILD.md. clang-cl ASan conflicts with CMake TryCompile /RTC1, so
rem this deliberately does NOT reuse the clang-cl toolchain above.
echo [StreamMoE] Building ASan llama-server (MSVC cl + /fsanitize=address) -> build\asan\llama-build ...
set "VSVARS=%VS_PATH%"
if "%VSVARS%"=="" set "VSVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VSVARS%" (
    echo [-] vcvars64 not found: %VSVARS% ^(set VS_PATH to the vcvars64.bat location^)
    exit /b 1
)
call "%VSVARS%" >nul
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
set "CL=!STREAMMOE_SCRIPT_CL!"
if not exist build\asan\llama-build mkdir build\asan\llama-build
"%CMAKE%" -S third_party/llama.cpp -B build/asan/llama-build -G Ninja ^
    -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
    -DCMAKE_C_COMPILER=cl.exe -DCMAKE_CXX_COMPILER=cl.exe ^
    -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_TRY_COMPILE_CONFIGURATION=Release ^
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF ^
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_ALL_WARNINGS=OFF -DLLAMA_CURL=OFF ^
    -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF ^
    -DCMAKE_C_FLAGS="/W0 /fsanitize=address /Zi /O2" ^
    -DCMAKE_CXX_FLAGS="/W0 /EHsc /fsanitize=address /Zi /O2" ^
    -DSTREAM_MOE_FEATURES="route_b"
if errorlevel 1 exit /b 1
"%NINJA%" -C build/asan/llama-build llama-server
if errorlevel 1 exit /b 1
rem ASan runtime dll must match the MSVC version that just configured (vswhere /
rem VCINSTALLDIR is set by vcvars64); copy it next to the exe.
for /d %%m in ("%VCINSTALLDIR%\Tools\MSVC\*") do set MSVC_VER_DIR=%%m
copy /Y "%MSVC_VER_DIR%\bin\Hostx64\x64\clang_rt.asan_dynamic-x86_64.dll" build\asan\llama-build\bin\ >nul
if errorlevel 1 (
    echo [-] failed to copy clang_rt.asan_dynamic-x86_64.dll from "%MSVC_VER_DIR%"
    exit /b 1
)
echo [+] ASan llama-server built: build\asan\llama-build\bin\llama-server.exe
exit /b 0

:convert
echo [StreamMoE] Building C++ converter (tag %TAG%) into %OUT%\bin\stream_moe_convert.exe ...
if not exist "%LLAMA_BUILD%\src\llama.lib" (
    echo [-] libllama libs missing for tag %TAG%. Run first: build.bat llamalibs %TAG%
    exit /b 1
)
set CONV_MSVC_RT=MultiThreaded
if exist "%LLAMA_BUILD%\bin\llama.dll" set CONV_MSVC_RT=MultiThreadedDLL
"%CMAKE%" -S . -B "%OUT%\cmake" -G Ninja ^
    -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
    -DCMAKE_C_COMPILER="%CLANG%" ^
    -DCMAKE_CXX_COMPILER="%CLANGXX%" ^
    -DCMAKE_RC_COMPILER="%RC%" ^
    -DCMAKE_MSVC_RUNTIME_LIBRARY=%CONV_MSVC_RT% ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DLLAMA_BUILD_DIR="%CD%\%LLAMA_BUILD%" ^
    -DSTREAMMOE_LIBOMP="%LIBOMP%"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
"%NINJA%" -C "%OUT%\cmake" stream_moe_convert
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
copy /Y "%LIBOMP_DLL%" "%OUT%\bin\libomp.dll" >nul
if exist "%LLAMA_BUILD%\bin\*.dll" copy /Y "%LLAMA_BUILD%\bin\*.dll" "%OUT%\bin\" >nul
echo [+] converter built: %OUT%\bin\stream_moe_convert.exe
exit /b 0

:harness
echo [StreamMoE] Building diagnostics harness "%NAME%" (tag %TAG%) into %OUT%\bin\%NAME%.exe ...
if not "%NAME%"=="" goto harness_have_name
echo [-] usage: build.bat harness TAG NAME  (source: diagnostics/NAME.cpp)
exit /b 1
:harness_have_name
if exist "diagnostics\%NAME%.cpp" goto harness_have_src
echo [-] missing diagnostics\%NAME%.cpp
exit /b 1
:harness_have_src
if exist "%LLAMA_BUILD%\src\llama.lib" goto harness_have_libs
echo [-] libllama libs missing for tag %TAG%. Run first: build.bat llamalibs %TAG%
exit /b 1
:harness_have_libs
if exist "%OUT%\bin" goto harness_have_outdir
mkdir "%OUT%\bin"
:harness_have_outdir
if "%VULKAN_SDK%"=="" set VULKAN_SDK=C:\VulkanSDK\1.4.357.0
"%CLANGXX%" /std:c++17 /O2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I third_party/llama.cpp/ggml/include /I third_party/llama.cpp/include "diagnostics\%NAME%.cpp" "%LLAMA_BUILD%\ggml\src\ggml-base.lib" "%LLAMA_BUILD%\ggml\src\ggml-cpu.lib" "%LLAMA_BUILD%\ggml\src\ggml-vulkan\ggml-vulkan.lib" "%LLAMA_BUILD%\ggml\src\ggml.lib" "%LIBOMP%" "%VULKAN_SDK%\Lib\vulkan-1.lib" advapi32.lib /link /OUT:"%OUT%\bin\%NAME%.exe"
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
copy /Y "%LIBOMP_DLL%" "%OUT%\bin\libomp.dll" >nul
echo [+] harness built: %OUT%\bin\%NAME%.exe
exit /b 0

:history
rem History binaries (orchestrated by tools/build_history.js - thin forwarder
rem only, no build logic here): check out <commit> in temp/wt_<short>/, apply
rem that commit's own vendored patch stack, build historical
rem `llamalibs <tag>` with that commit's own recipe (old recipes only know
rem plain tags), then move only bin/ to build\<tag>_<short>/ and drop the
rem worktree. Failure keeps the worktree as the scene; success removes it.
rem %2 = commit, %3.. = tags and/or --force/--allow-unknown.
node tools\build_history.js %*
exit /b %ERRORLEVEL%

:history_clean
rem Remove a leftover history worktree: build.bat history-clean <commit>
node tools\build_history.js --clean %2
exit /b %ERRORLEVEL%

:resolve_cuda_env
if "%CUDA_TOOLKIT_ROOT%"=="" if not "%CUDA_PATH%"=="" set "CUDA_TOOLKIT_ROOT=%CUDA_PATH%"
if "%CUDA_TOOLKIT_ROOT%"=="" for /f "delims=" %%D in ('dir /b /ad /on "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*" 2^>nul') do set "CUDA_TOOLKIT_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%D"
if "%CUDA_TOOLKIT_ROOT%"=="" (
    echo [-] CUDA Toolkit not found. Set CUDA_TOOLKIT_ROOT or CUDA_PATH.
    exit /b 1
)
if "!CUDA_TOOLKIT_ROOT:~-1!"=="\" set "CUDA_TOOLKIT_ROOT=!CUDA_TOOLKIT_ROOT:~0,-1!"
if "!CUDA_TOOLKIT_ROOT:~-1!"=="/" set "CUDA_TOOLKIT_ROOT=!CUDA_TOOLKIT_ROOT:~0,-1!"
set "CUDA_TOOLKIT_ROOT_FWD=!CUDA_TOOLKIT_ROOT:\=/!"
if not exist "!CUDA_TOOLKIT_ROOT!\bin\nvcc.exe" (
    echo [-] nvcc.exe not found under "!CUDA_TOOLKIT_ROOT!\bin".
    exit /b 1
)
set "VS2019_MSVC_ROOT=%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC"
if "%CUDA_HOST_COMPILER%"=="" for /f "delims=" %%D in ('dir /b /ad /on "!VS2019_MSVC_ROOT!" 2^>nul') do if exist "!VS2019_MSVC_ROOT!\%%D\bin\Hostx64\x64\cl.exe" set "CUDA_HOST_COMPILER=!VS2019_MSVC_ROOT!\%%D\bin\Hostx64\x64\cl.exe"
if "%CUDA_HOST_COMPILER%"=="" (
    echo [-] VS2019 cl.exe not found. Set CUDA_HOST_COMPILER to MSVC 14.29 host cl.exe.
    exit /b 1
)
set "CUDA_HOST_COMPILER_FWD=!CUDA_HOST_COMPILER:\=/!"
if not exist "!CUDA_HOST_COMPILER!" (
    echo [-] CUDA_HOST_COMPILER not found: "!CUDA_HOST_COMPILER!"
    exit /b 1
)
if "%CUDA_ARCHS%"=="" (
    set "STREAM_MOE_PORTABLE_CUDA=OFF"
    if /i "%STREAM_MOE_DL%"=="ON" if /i not "%TAG%"=="StreamMoE_dump_dbg" set "STREAM_MOE_PORTABLE_CUDA=ON"
    if /i "!STREAM_MOE_PORTABLE_CUDA!"=="ON" (
        set "CUDA_ARCHS=50-virtual;60-real;61-virtual;70-virtual;75-virtual;80-virtual;86-real;89-real;90-virtual"
        echo !CUDA_TOOLKIT_ROOT! | findstr /R /C:"v12\.8" /C:"v12\.9" >nul && set "CUDA_ARCHS=!CUDA_ARCHS!;120a-real"
        echo !CUDA_TOOLKIT_ROOT! | findstr /R /C:"v12\.9" >nul && set "CUDA_ARCHS=!CUDA_ARCHS!;121a-real"
    ) else (
        set "CUDA_ARCHS=60"
    )
)
exit /b 0

:clean
echo [StreamMoE] Removing build\ (all tags)...
if exist build rmdir /s /q build
echo [+] Clean complete.
exit /b 0

:help
echo StreamMoE Build Utility (thin dispatcher over cmake+ninja; rules in CMakeLists.txt)
echo Usage:
echo   build.bat llamalibs  - Configure and build vendored libllama static libs only
echo   build.bat test       - Build and run all unit tests
echo   build.bat clean      - Remove build\ (all tags)
echo Optional [tag] sub-path for llamalibs/build (default: main).
echo   llamalibs main           - route-B llama-server (build\main)
echo   llamalibs dual           - build all three regression tags: StreamMoE (release),
echo   llamalibs StreamMoE      - flagship: route-B + vulkan, NO prefill export
echo                             (build\StreamMoE; llama-cli dialogue / serving)
echo   llamalibs upstream_dump  - prefill-only export (build\upstream_dump)
echo   llamalibs StreamMoE_dump - route-B + prefill export (build\StreamMoE_dump)
echo   llamalibs StreamMoE_latest - latest features ON, no diagnostics
echo                                (build\StreamMoE_latest)
echo   llamalibs StreamMoE_dump_dbg - latest features + STREAM_MOE_TEMP diagnostic
echo                                code (build\StreamMoE_dump_dbg; debug only)
echo   llamalibs StreamMoE_cuda     - route-B + vulkan + cuda dual-backend tag
echo                                (build\StreamMoE_cuda; CUDA0 device pool via async DMA)
echo   build.bat convert        - build C++ converter (build^<tag^>\bin\stream_moe_convert.exe)
echo   build.bat harness ^<tag^> ^<name^> - build diagnostics\^<name^>.cpp harness (build^<tag^>\bin\^<name^>.exe)
echo   build.bat history ^<commit^> ^<tag...^> - history binary: worktree checkout + historical
echo                                llamalibs + move bin/ to build^^<tag^^>_^^<short^^> (tools/build_history.js)
echo   build.bat history-clean ^<commit^> - drop a leftover history worktree
echo   build.bat asan          - ASan llama-server w/ route-B via MSVC cl (build\asan)
echo See docs/PROJECT_STRUCTURE.md for the build layout pattern.
exit /b 0
