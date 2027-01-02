ENTRY(Reset_Handler)
MEMORY {
    FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 1024K
    RAM (rw) : ORIGIN = 0x20000000, LENGTH = 96K
    STACK (rw) : ORIGIN = 0x20018000, LENGTH = 32K
}
_stack_top = ORIGIN(STACK) + LENGTH(STACK);
_stack_bottom = ORIGIN(STACK);
SECTIONS {
    .vectors : { KEEP(*(.vectors)) } > FLASH
    .text : { *(.text*) *(.rodata*) *(.gcc_except_table*) *(.eh_frame*) } > FLASH
    .ARM.extab : { *(.ARM.extab*) } > FLASH
    .ARM.exidx : {
        __exidx_start = .;
        *(.ARM.exidx*)
        __exidx_end = .;
    } > FLASH
    .init_array : {
        . = ALIGN(4);
        __preinit_array_start = .;
        KEEP(*(.preinit_array*))
        __preinit_array_end = .;
        __init_array_start = .;
        KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array))
        __init_array_end = .;
    } > FLASH
    .report (NOLOAD) : { KEEP(*(.report)) } > RAM
    .audit (NOLOAD) : { KEEP(*(.audit)) } > RAM
    ASSERT(ADDR(.audit) == ADDR(.report) + SIZEOF(.report), "audit offset")
    .dma_report (NOLOAD) : { KEEP(*(.dma_report)) } > RAM
    ASSERT(ADDR(.dma_report) == ADDR(.audit) + SIZEOF(.audit), "DMA report offset")
    .paced (NOLOAD) : { KEEP(*(.paced)) } > RAM
    ASSERT(ADDR(.paced) == ADDR(.dma_report) + SIZEOF(.dma_report), "paced offset")
    .data : {
        _data = .;
        *(.data*)
        . = ALIGN(4);
        _edata = .;
    } > RAM AT> FLASH
    _load = LOADADDR(.data);
    .bss (NOLOAD) : {
        _bss = .;
        *(.bss*) *(COMMON)
        . = ALIGN(8);
        _ebss = .;
    } > RAM
    .heap (NOLOAD) : {
        _heap = .;
        . += DEFINED(no_heap) ? 0 : 16K;
        _heap_end = .;
    } > RAM
    ASSERT(!DEFINED(no_heap) || _heap == _heap_end, "nonempty heap")
    ASSERT(_heap_end <= _stack_bottom, "SRAM overflow")
    ASSERT(ADDR(.report) == ORIGIN(RAM) && (SIZEOF(.report) == 64 || SIZEOF(.report) == 92), "report layout")
    .stack (NOLOAD) : { . += LENGTH(STACK); } > STACK
}
