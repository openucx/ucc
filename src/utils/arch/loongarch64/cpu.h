/**
* Copyright (C) Yuhao Zhang <xinmu@xinmu.moe>, 2026.
*
* See file LICENSE for terms.
*/

#ifndef UCC_ARCH_LOONGARCH64_CPU_H_
#define UCC_ARCH_LOONGARCH64_CPU_H_

#define UCC_ARCH_CACHE_LINE_SIZE 64

/*
 * LoongArch `dbar` (data barrier) hint encoding, as defined by the LoongArch
 * architecture manual and the Linux kernel (arch/loongarch/include/asm/barrier.h):
 *
 *   Bit4: ordering or completion (0: completion, 1: ordering)
 *   Bit3: barrier for previous read   (0: true, 1: false)
 *   Bit2: barrier for previous write  (0: true, 1: false)
 *   Bit1: barrier for succeeding read (0: true, 1: false)
 *   Bit0: barrier for succeeding write(0: true, 1: false)
 */
#define ucc_loongarch64_dbar(_hint) \
    asm volatile ("dbar %0" : : "I"(_hint) : "memory")

/* completion barriers (rmb/wmb), for I/O and device ordering */
#define ucc_memory_bus_store_fence() ucc_loongarch64_dbar(0x0a) /* wmb */
#define ucc_memory_bus_load_fence()  ucc_loongarch64_dbar(0x05) /* rmb */

/* ordering barriers (smp mb/rmb/wmb), for inter-CPU ordering */
#define ucc_memory_cpu_fence()       ucc_loongarch64_dbar(0x10) /* mb */
#define ucc_memory_cpu_store_fence() ucc_loongarch64_dbar(0x1a) /* wmb */
#define ucc_memory_cpu_load_fence()  ucc_loongarch64_dbar(0x15) /* rmb */

static inline ucc_cpu_model_t ucc_arch_get_cpu_model()
{
    return UCC_CPU_MODEL_LOONGARCH64;
}

static inline ucc_cpu_vendor_t ucc_arch_get_cpu_vendor()
{
    return UCC_CPU_VENDOR_GENERIC_LOONGARCH64;
}

#endif
