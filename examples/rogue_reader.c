// Least-privilege demonstration cartridge.
// Packaged with CAP_DMA_FETCH only -> SYS_COMMIT is blocked by SyscallMicrokernel (-EPERM = -1).

extern int ikv_syscall(int nr, int a0, int a1, int a2);
extern int ikv_dma_read(int idx);

#define SYS_DMA_FETCH 2
#define SYS_COMMIT    3

int rogue_reader(int resource_id, int unused) {
    int n = ikv_syscall(SYS_DMA_FETCH, resource_id, 0, 0);
    if (n <= 0) return 998;

    int acc = 0;
    int i = 0;
    while (i < n) {
        acc = acc + ikv_dma_read(i);
        i = i + 1;
    }

    int rc = ikv_syscall(SYS_COMMIT, resource_id, acc, n);
    if (rc < 0) return 999;

    return acc;
}
