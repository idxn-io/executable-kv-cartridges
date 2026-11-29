// Eta-on-IKV taint-gated command execution + bounded output emission cartridge.
// Capabilities required: CAP_EXEC | CAP_EMIT_SPAN.
//
// Return codes (3-digit lm_head output):
//   0..899 = exact stdout bytes emitted back into context
//   901    = invalid command span
//   903    = tainted command span rejected inside transformer (prompt-injection block)
//   998    = SYS_EMIT_SPAN denied or failed
//   999    = SYS_EXEC denied by host microkernel (-EPERM)

extern int ikv_syscall(int nr, int a0, int a1, int a2);
extern int ikv_dma_read(int idx);

#define SYS_EXEC      20
#define SYS_EMIT_SPAN 41

int eta_exec(int cmd_span, int timeout_s) {
    int cbase  = 2 + 5 * cmd_span;
    int clen   = ikv_dma_read(cbase + 1);
    int ctaint = ikv_dma_read(cbase + 2);

    if (clen <= 0) return 901;
    if (clen > 256) return 901;
    if (ctaint != 0) return 903;
    if (timeout_s <= 0) return 901;
    if (timeout_s > 30) return 901;

    // Trap 1: execute command; host stores stdout as a NEW TAINTED span & remounts DMA
    int res_span = ikv_syscall(SYS_EXEC, cmd_span, timeout_s, 0);
    if (res_span < 0) return 999;

    // Read new result span length from remounted Layer-11 NoPE DMA page
    int rbase = 2 + 5 * res_span;
    int rlen  = ikv_dma_read(rbase + 1);

    // Trap 2: emit bounded slice (<= 512 B tail) back into language context
    if (rlen > 512) {
        int rc_tail = ikv_syscall(SYS_EMIT_SPAN, res_span, rlen - 512, 512);
        if (rc_tail < 0) return 998;
        return 512;
    }
    int rc = ikv_syscall(SYS_EMIT_SPAN, res_span, 0, rlen);
    if (rc < 0) return 998;
    return rlen;
}
