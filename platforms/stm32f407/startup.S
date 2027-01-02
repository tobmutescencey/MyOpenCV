.syntax unified
.cpu cortex-m4
.thumb
.section .vectors,"a",%progbits
.word _stack_top, Reset_Handler
#ifdef PROBE_PACED
.rept 42
.word Fault_Handler
.endr
.word TIM2_IRQHandler
.rept 53
#else
.rept 96
#endif
.word Fault_Handler
.endr

.section .text.Reset_Handler,"ax",%progbits
.global Reset_Handler
.thumb_func
Reset_Handler:
    ldr r0, =0xe000ed88
    ldr r1, =0x00f00000
    str r1, [r0]
    dsb
    isb
    ldr r0, =_stack_bottom
    ldr r1, =_stack_top
    ldr r2, =0xa5a5a5a5
1:  str r2, [r0], #4
    cmp r0, r1
    blo 1b
    ldr r0, =_load
    ldr r1, =_data
    ldr r2, =_edata
2:  cmp r1, r2
    bhs 3f
    ldr r3, [r0], #4
    str r3, [r1], #4
    b 2b
3:  ldr r0, =0x20000000
    ldr r1, =_ebss
    movs r2, #0
    ldr r3, =_data
4:  str r2, [r0], #4
    cmp r0, r3
    blo 4b
    ldr r0, =_bss
5:  cmp r0, r1
    bhs 6f
    str r2, [r0], #4
    b 5b
6:  bl __libc_init_array
    bl main
7:  wfi
    b 7b

.global Fault_Handler
.thumb_func
Fault_Handler:
    ldr r0, =report
    mrs r1, ipsr
    orr r1, r1, #0xf0000000
    str r1, [r0]
    b 7b
