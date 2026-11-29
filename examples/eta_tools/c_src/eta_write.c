// Eta-on-IKV zero-copy file write cartridge.
// Capabilities required: CAP_FS_WRITE.
//
// Layer-11 NoPE DMA layout (64 words, read-only):
//   [0]           = num_spans
//   [1]           = policy_flags
//   [2 + 5*s + 0] = arena_offset (exact byte offset in host Context Byte Arena)
//   [2 + 5*s + 1] = byte_len     (exact byte length)
//   [2 + 5*s + 2] = tainted      (0 = trusted LLM output, 1 = untrusted external data)
//   [2 + 5*s + 3] = mirror_base  (DMA word index 22..63 of ASCII bytes, or -1)
//   [2 + 5*s + 4] = reserved     (0; stride 5 avoids Clang 19 `or disjoint` on 4*s+k)
//   [22..63]      = mirrored ASCII control-span bytes (1 byte/word, <= 42 bytes)
//
// Return codes (3-digit lm_head output):
//   0..899 = exact bytes written by zero-copy host slice
//   901    = invalid span descriptor / path not mirrored
//   902    = body exceeds max write size (65536 B)
//   903    = tainted path or body rejected inside transformer
//   904    = path jail violation (leading '/', leading '.', '..', or NUL)
//   999    = host microkernel denied syscall (-EPERM)

extern int ikv_syscall(int nr, int a0, int a1, int a2);
extern int ikv_dma_read(int idx);

#define SYS_FS_WRITE 11

int eta_write(int path_span, int body_span) {
    int pbase = 2 + 5 * path_span;
    int bbase = 2 + 5 * body_span;

    int plen    = ikv_dma_read(pbase + 1);
    int ptaint  = ikv_dma_read(pbase + 2);
    int pmirror = ikv_dma_read(pbase + 3);

    int blen    = ikv_dma_read(bbase + 1);
    int btaint  = ikv_dma_read(bbase + 2);

    if (plen <= 0) return 901;
    if (plen > 42) return 901;
    if (pmirror < 22) return 901;
    if (blen < 0) return 902;
    if (blen > 65536) return 902;
    if (ptaint != 0) return 903;
    if (btaint != 0) return 903;

    // First character must be alphanumeric/path-safe (>= '0'=48): blocks '/', '.', NUL, whitespace
    int c0 = ikv_dma_read(pmirror);
    if (c0 < 48) return 904;

    // Walk every byte of path inside transformer: reject NUL (0) and ".." (consecutive 46)
    int dots = 0;
    int i = 0;
    while (i < plen) {
        int c = ikv_dma_read(pmirror + i);
        if (c < 33) return 904;
        if (c == 46) {
            dots = dots + 1;
            if (dots > 1) return 904;
        } else {
            dots = 0;
        }
        i = i + 1;
    }

    // Zero-copy host write: host slices Context Byte Arena[off..off+len]
    int written = ikv_syscall(SYS_FS_WRITE, path_span, body_span, 0);
    if (written < 0) return 999;
    return written;
}
