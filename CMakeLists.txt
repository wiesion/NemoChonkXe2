cmake_minimum_required(VERSION 3.24)
project(NemoChonkXe2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# AOT targets: ship native Xe2 ISA for both Battlemage dies (no JIT at startup).
set(NEMO_AOT_DEVICES "bmg-g21,bmg-g31" CACHE STRING "ocloc -device list for AOT")
option(NEMO_AOT "Compile SYCL kernels ahead of time" ON)

set(NEMO_SYCL_FLAGS -fsycl)
set(NEMO_SYCL_LINK_FLAGS -fsycl)
if(NEMO_AOT)
  list(APPEND NEMO_SYCL_FLAGS -fsycl-targets=spir64_gen)
  list(APPEND NEMO_SYCL_LINK_FLAGS -fsycl-targets=spir64_gen "SHELL:-Xs \"-device ${NEMO_AOT_DEVICES}\"")
endif()

add_compile_options(-Wall -Wextra -Wno-unused-parameter)

# Host-only core (no SYCL): config, checkpoint headers, catalog, planner.
add_library(nemo_core STATIC
  src/util/json.cpp
  src/model/config.cpp
  src/model/safetensors.cpp
  src/model/catalog.cpp
  src/plan/planner.cpp
  src/tokenizer/tekken.cpp
  src/cpu/cpu_moe.cpp
  src/vision/image.cpp
  src/serve/chat.cpp)
set_source_files_properties(src/vision/image.cpp PROPERTIES COMPILE_OPTIONS "-Wno-sign-compare;-Wno-unused-function;-Wno-missing-field-initializers")
target_include_directories(nemo_core PUBLIC src)
find_package(Threads REQUIRED)
target_link_libraries(nemo_core PUBLIC Threads::Threads)

# SYCL device layer.
add_library(nemo_device STATIC src/device/devices.cpp src/runtime/expert_store.cpp src/runtime/ssd_tier.cpp)
target_include_directories(nemo_device PUBLIC src)
target_link_libraries(nemo_device PUBLIC nemo_core)
target_compile_options(nemo_device PRIVATE ${NEMO_SYCL_FLAGS})
target_link_options(nemo_device INTERFACE ${NEMO_SYCL_LINK_FLAGS})

function(nemo_sycl_exe name)
  add_executable(${name} ${ARGN})
  target_compile_options(${name} PRIVATE ${NEMO_SYCL_FLAGS})
  target_link_options(${name} PRIVATE ${NEMO_SYCL_LINK_FLAGS})
  target_link_libraries(${name} PRIVATE nemo_core nemo_device)
  target_compile_definitions(${name} PRIVATE NEMO_WITH_SYCL=1)
endfunction()

nemo_sycl_exe(nemo_probe tools/nemo_probe.cpp)
nemo_sycl_exe(nemo_plan tools/nemo_plan.cpp)
nemo_sycl_exe(nemo_load_bench tools/nemo_load_bench.cpp)
nemo_sycl_exe(nemo_kbench tools/nemo_kbench.cpp)
nemo_sycl_exe(nemo_launchbench tools/nemo_launchbench.cpp)
nemo_sycl_exe(nemo_hostsync tools/nemo_hostsync.cpp)
nemo_sycl_exe(nemo_tpsync tools/nemo_tpsync.cpp)
# Engine + scheduler (SYCL), shared by nemo_run, nemo_loadtest and nemo_serve.
add_library(nemo_engine STATIC src/engine/engine.cpp src/engine/tp_engine.cpp src/serve/scheduler.cpp src/serve/prefix_cache.cpp)
target_include_directories(nemo_engine PUBLIC src)
target_link_libraries(nemo_engine PUBLIC nemo_device)
target_compile_options(nemo_engine PRIVATE ${NEMO_SYCL_FLAGS})
target_compile_definitions(nemo_engine PRIVATE NEMO_WITH_SYCL=1)

nemo_sycl_exe(nemo_run tools/nemo_run.cpp)
target_link_libraries(nemo_run PRIVATE nemo_engine)
nemo_sycl_exe(nemo_loadtest tools/nemo_loadtest.cpp)
target_link_libraries(nemo_loadtest PRIVATE nemo_engine)
nemo_sycl_exe(nemo_serve tools/nemo_serve.cpp)
target_link_libraries(nemo_serve PRIVATE nemo_engine)

add_executable(nemo_cpubench tools/nemo_cpubench.cpp)
target_link_libraries(nemo_cpubench PRIVATE nemo_core)
add_executable(nemo_ssdbench tools/nemo_ssdbench.cpp)
target_link_libraries(nemo_ssdbench PRIVATE nemo_core)

add_executable(nemo_chatrender tools/nemo_chatrender.cpp)
target_link_libraries(nemo_chatrender PRIVATE nemo_core)

add_executable(nemo_tokenize tools/nemo_tokenize.cpp)
target_link_libraries(nemo_tokenize PRIVATE nemo_core)

enable_testing()
add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE nemo_core)
add_test(NAME core COMMAND test_core)
add_executable(test_layout tests/test_layout.cpp)
target_include_directories(test_layout PRIVATE src)
add_test(NAME layout COMMAND test_layout)
