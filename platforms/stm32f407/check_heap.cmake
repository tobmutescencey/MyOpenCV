# Inspect only symbols retained after --gc-sections.
execute_process(COMMAND "${NM}" --defined-only probe.elf OUTPUT_VARIABLE symbols
                RESULT_VARIABLE result)
if(NOT result EQUAL 0 OR NOT symbols MATCHES " _heap_end\n")
    message(FATAL_ERROR "Cannot inspect probe.elf")
endif()
foreach(name malloc calloc realloc aligned_alloc memalign _malloc_r _calloc_r _realloc_r
             _memalign_r _sbrk _sbrk_r __cxa_allocate_exception)
    if(symbols MATCHES " ${name}\n")
        message(FATAL_ERROR "Strict firmware contains ${name}")
    endif()
endforeach()
