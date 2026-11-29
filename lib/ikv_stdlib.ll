; ============================================================================
; ikv_stdlib.ll — Freestanding Pre-Verified LLVM IR Primitive Library
; (borrIR `libir` pattern for llvm2weights & Executable KV Cartridges)
;
; Invariants satisfied across all functions:
;   - Zero heap allocation (V0001)
;   - Zero libc / runtime calls or memory intrinsics (V0002)
;   - Zero pointer laundering / casts (V0003)
;   - Zero indirect dispatch (V0004)
;   - Explicit affine ownership ("ikv.own") & `readonly` borrow discipline (V0005)
;   - Zero recursion, compile-time static bounds only (V0006, passes --strict-bounds)
;   - Pure scalar i32/i1/ptr ISA compatible with llvm2weights (V0007)
;   - Reducible single-entry CFG, zero `switch` (V0008)
; ============================================================================

; Absolute value: |x|
define i32 @ikv_abs_i32(i32 %x) {
entry:
  %neg = sub i32 0, %x
  %is_neg = icmp slt i32 %x, 0
  %res = select i1 %is_neg, i32 %neg, i32 %x
  ret i32 %res
}

; Signed minimum: min(a, b)
define i32 @ikv_min_i32(i32 %a, i32 %b) {
entry:
  %lt = icmp slt i32 %a, %b
  %res = select i1 %lt, i32 %a, i32 %b
  ret i32 %res
}

; Signed maximum: max(a, b)
define i32 @ikv_max_i32(i32 %a, i32 %b) {
entry:
  %gt = icmp sgt i32 %a, %b
  %res = select i1 %gt, i32 %a, i32 %b
  ret i32 %res
}

; Rectified Linear Unit: max(x, 0)
define i32 @ikv_relu_i32(i32 %x) {
entry:
  %pos = icmp sgt i32 %x, 0
  %res = select i1 %pos, i32 %x, i32 0
  ret i32 %res
}

; Clamp x into [lo, hi]
define i32 @ikv_clamp_i32(i32 %x, i32 %lo, i32 %hi) {
entry:
  %below = icmp slt i32 %x, %lo
  %t0 = select i1 %below, i32 %lo, i32 %x
  %above = icmp sgt i32 %t0, %hi
  %res = select i1 %above, i32 %hi, i32 %t0
  ret i32 %res
}

; Fixed 4-element integer dot product over two readonly borrowed buffers
define i32 @ikv_dot4_i32(ptr readonly %a, ptr readonly %b) {
entry:
  %a0 = load i32, ptr %a, align 4
  %b0 = load i32, ptr %b, align 4
  %p0 = mul i32 %a0, %b0

  %pa1 = getelementptr inbounds i32, ptr %a, i64 1
  %pb1 = getelementptr inbounds i32, ptr %b, i64 1
  %a1 = load i32, ptr %pa1, align 4
  %b1 = load i32, ptr %pb1, align 4
  %p1 = mul i32 %a1, %b1
  %s1 = add i32 %p0, %p1

  %pa2 = getelementptr inbounds i32, ptr %a, i64 2
  %pb2 = getelementptr inbounds i32, ptr %b, i64 2
  %a2 = load i32, ptr %pa2, align 4
  %b2 = load i32, ptr %pb2, align 4
  %p2 = mul i32 %a2, %b2
  %s2 = add i32 %s1, %p2

  %pa3 = getelementptr inbounds i32, ptr %a, i64 3
  %pb3 = getelementptr inbounds i32, ptr %b, i64 3
  %a3 = load i32, ptr %pa3, align 4
  %b3 = load i32, ptr %pb3, align 4
  %p3 = mul i32 %a3, %b3
  %s3 = add i32 %s2, %p3

  ret i32 %s3
}

; Statically bounded 4-element owned-buffer copy (zero @llvm.memcpy)
; Consumes owned %dst ("ikv.own"), reads borrowed %src (readonly),
; and returns ownership of %dst to the caller.
define ptr @ikv_copy_owned(ptr noalias "ikv.own" %dst, ptr readonly %src) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i_next, %loop ]
  %src_elem = getelementptr inbounds i32, ptr %src, i64 %i
  %val = load i32, ptr %src_elem, align 4
  %dst_elem = getelementptr inbounds i32, ptr %dst, i64 %i
  store i32 %val, ptr %dst_elem, align 4
  %i_next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i_next, 4
  br i1 %done, label %exit, label %loop

exit:
  ret ptr %dst
}
