# CMake generated Testfile for 
# Source directory: /workspace
# Build directory: /workspace/build_cmake
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(ops "/workspace/build_cmake/test_ops" "/workspace/tests/fixtures/ops")
set_tests_properties(ops PROPERTIES  _BACKTRACE_TRIPLES "/workspace/CMakeLists.txt;110;add_test;/workspace/CMakeLists.txt;0;")
add_test(cache "/workspace/build_cmake/test_cache" "/workspace/tests/fixtures/cache")
set_tests_properties(cache PROPERTIES  _BACKTRACE_TRIPLES "/workspace/CMakeLists.txt;111;add_test;/workspace/CMakeLists.txt;0;")
add_test(config "/workspace/build_cmake/test_cfg" "fixture" "/workspace/tests/fixtures/ref_k3.json")
set_tests_properties(config PROPERTIES  _BACKTRACE_TRIPLES "/workspace/CMakeLists.txt;112;add_test;/workspace/CMakeLists.txt;0;")
add_test(scale "/workspace/build_cmake/scale_test")
set_tests_properties(scale PROPERTIES  _BACKTRACE_TRIPLES "/workspace/CMakeLists.txt;113;add_test;/workspace/CMakeLists.txt;0;")
add_test(oracle "/workspace/build_cmake/k3_model" "/workspace/tests/fixtures")
set_tests_properties(oracle PROPERTIES  _BACKTRACE_TRIPLES "/workspace/CMakeLists.txt;114;add_test;/workspace/CMakeLists.txt;0;")
add_test(ghost "/workspace/build_cmake/test_ghost")
set_tests_properties(ghost PROPERTIES  _BACKTRACE_TRIPLES "/workspace/CMakeLists.txt;115;add_test;/workspace/CMakeLists.txt;0;")
add_test(safetensors "/workspace/build_cmake/test_st" "/workspace/tests/fixtures/st" "/workspace/build_cmake/idx.json" "plain.f32.2d" "plain.bf16.1d" "tricky.f16.1d" "packed.u8.2d" "scalar.f32" "second.shard.f32")
set_tests_properties(safetensors PROPERTIES  _BACKTRACE_TRIPLES "/workspace/CMakeLists.txt;116;add_test;/workspace/CMakeLists.txt;0;")
