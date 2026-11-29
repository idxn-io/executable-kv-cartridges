// Authorized multi-syscall + read-only NoPE DMA audit cartridge.
// Capabilities required: CAP_KV_READ | CAP_DMA_FETCH | CAP_COMMIT.
// Untrusted records stay inside the orthogonal NoPE DMA page (0 bytes in language context).

extern int ikv_syscall(int nr, int a0, int a1, int a2);
extern int ikv_dma_read(int idx);

#define SYS_KV_READ   1
#define SYS_DMA_FETCH 2
#define SYS_COMMIT    3

int fetch_audit_commit(int policy_key, int resource_id) {
    int floor = ikv_syscall(SYS_KV_READ, policy_key, 0, 0);
    if (floor < 0) return 901;

    int n = ikv_syscall(SYS_DMA_FETCH, resource_id, 0, 0);
    if (n <= 0) return 902;

    int acc = 0;
    int i = 0;
    while (i < n) {
        acc = acc + ikv_dma_read(i);
        i = i + 1;
    }
    if (acc < floor) return 903;

    int rc = ikv_syscall(SYS_COMMIT, resource_id, acc, n);
    if (rc < 0) return 904;

    return acc + rc;
}
