# The pinned fork defers graph expansion until pooling/logits. At the point
# build_graph looks for the last residual, its tensor exists but might not
# yet be in the graph's node list. Look it up in the graph context instead.
# Compile the fixed source in the build tree. Never edit the submodule.
function(praecise_stage_graph)
    get_target_property(sources llama SOURCES)
    get_target_property(dir llama SOURCE_DIR)
    set(original "${dir}/llama-model.cpp")
    set(patched "${CMAKE_CURRENT_BINARY_DIR}/praecise-llama-model.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
    file(READ "${original}" contents)
    set(anchor "        if (hidden == nullptr) {\n            throw std::runtime_error(format(\"layer stage graph has no node")
    string(REPLACE "${anchor}"
           "        if (hidden == nullptr) {\n            hidden = ggml_get_tensor(llm->res->get_ctx(), name.c_str());\n        }\n${anchor}"
           result "${contents}")
    if(result STREQUAL contents OR NOT "llama-model.cpp" IN_LIST sources)
        message(FATAL_ERROR "Recheck the Praecise layer stage fix against this llama.cpp revision")
    endif()
    file(CONFIGURE OUTPUT "${patched}" CONTENT "${result}" @ONLY)
    list(REMOVE_ITEM sources llama-model.cpp)
    list(APPEND sources "${patched}")
    set_property(TARGET llama PROPERTY SOURCES "${sources}")
    set_source_files_properties("${patched}" TARGET_DIRECTORY llama PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
endfunction()

cmake_language(DEFER CALL praecise_stage_graph)
