// =============================================================================
// ROCmFPX-Engine — Hand-Crafted Pure RDNA4 (gfx1201) AMDGPU ISA Assembly v2
// 100% original MIT code targeting AMD Radeon AI PRO R9700 (gfx1201, Wave32).
//
// Kernel: k_gemv_rocmi4_t1_q8_2w_asm (2-Tiles-Per-Warp Dual-Issue Software-Pipelined)
//   - 8 tile-16s (128 rows) per 256-thread workgroup (4 warp-pairs, 2 tiles/warp!)
//   - Shares SCALAR s_load_b256(x_qs), s_load_b128(x_d), v_cndmask, and -8*sum(x)
//     across BOTH tiles -> 2x lower activation/bias VALU & 2x more weight MLP!
//   - 100% wave-uniform SGPR pointers (ZERO 64-bit VGPR pointer adds/stalls!)
//   - Single s_clause 0xb issuing 12 weight loads (2 tiles x 2 K-blocks) per iter
//   - Dual-issue v_dual_mov_b32 + pipelined s_wait_loadcnt + 1-cycle v_cvt_f32_fp8
//   - Zero-mul unsigned XOR-8 v_dot4_i32_iu8 + 1-cycle v_permlanex16_b32 reduction
//   - 0 B private scratch, 32 VGPRs (full 32-wave/CU max occupancy!)
// =============================================================================

	.amdgcn_target "amdgpu12.01-amd-amdhsa-unknown-gfx1201"
	.amdhsa_code_object_version 6
	.text
	.protected	k_gemv_rocmi4_t1_q8_2w_asm
	.globl	k_gemv_rocmi4_t1_q8_2w_asm
	.p2align	8
	.type	k_gemv_rocmi4_t1_q8_2w_asm,@function
k_gemv_rocmi4_t1_q8_2w_asm:
	// Kernargs (56 B):
	//   s[4:5]   = W (const uint8_t *)
	//   s[6:7]   = x_qs (const int32_t *)
	//   s[8:9]   = x_d (const float *)
	//   s[10:11] = y (float *)
	//   s[12:13] = M (int64_t, multiple of 32)
	//   s[14:15] = K (int64_t, multiple of 128)
	//   s16      = scale_w (float)
	//   s17      = accumulate (int32_t)
	s_clause 0x2
	s_load_b256 s[4:11], s[0:1], 0x0
	s_load_b128 s[12:15], s[0:1], 0x20
	s_load_b64  s[16:17], s[0:1], 0x30

	v_bfe_u32 v1, v0, 10, 10            // v1 = warp (0..7)
	v_and_b32_e32 v4, 15, v0            // v4 = r (0..15)
	v_bfe_u32 v2, v0, 4, 1              // v2 = half (0 or 1)
	v_readfirstlane_b32 s18, v1         // s18 = warp (SGPR 0..7)
	v_cmp_eq_u32_e32 vcc_lo, 0, v2      // vcc_lo = (half == 0)

	v_lshlrev_b32_e32 v3, 6, v2         // v3 = half * 64
	v_lshl_add_u32 v2, v4, 2, v3        // v2 = v_off_w0 = r*4 + half*64
	v_add_nc_u32_e32 v3, 128, v2        // v3 = v_off_w1 = v_off_w0 + 128

	s_wait_alu depctr_va_sdst(0)
	s_lshr_b32 s19, s18, 1              // s19 = pair_in_blk (0..3)
	s_and_b32  s20, s18, 1              // s20 = wk (0 or 1)
	s_mov_b32  s21, ttmp9               // s21 = blockIdx.x
	s_lshl_b32 s21, s21, 3              // blockIdx.x * 8 (8 tiles/WG = 128 rows/WG!)
	s_lshl_b32 s23, s19, 1              // pair_in_blk * 2
	s_wait_alu depctr_sa_sdst(0)
	s_add_co_u32 s21, s21, s23          // s21 = tile0 = blockIdx.x * 8 + pair_in_blk * 2

	s_wait_kmcnt 0x0

	// Bounds check: if (tile0 * 16 >= M) skip to barrier (M is multiple of 32 so tile0 & tile0+1 both valid!)
	s_wait_alu depctr_sa_sdst(0)
	s_lshl_b32 s22, s21, 4
	s_wait_alu depctr_sa_sdst(0)
	s_cmp_ge_u32 s22, s12
	s_cbranch_scc1 .Lwait_bar

	// n_blocks_k = K >> 5 (s14); iters = n_blocks_k >> 2 (s22)
	s_lshr_b32 s14, s14, 5
	s_wait_alu depctr_sa_sdst(0)
	s_lshr_b32 s22, s14, 2

	// tile_stride_bytes = n_blocks_k * 272 -> s[38:39]
	s_mul_i32    s38, s14, 272
	s_mul_hi_u32 s39, s14, 272

	// W_ptr0 (s[4:5]) = W + (tile0 * n_blocks_k + wk) * 272
	s_mul_i32 s23, s21, s14
	s_wait_alu depctr_sa_sdst(0)
	s_add_co_u32 s23, s23, s20
	s_wait_alu depctr_sa_sdst(0)
	s_mul_i32    s24, s23, 272
	s_mul_hi_u32 s25, s23, 272
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[4:5], s[4:5], s[24:25]
	// W_ptr1 (s[48:49]) = W_ptr0 + tile_stride_bytes
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[48:49], s[4:5], s[38:39]

	// x_qs_ptr += wk * 32, x_d_ptr += wk * 4
	s_lshl_b32 s24, s20, 5
	s_mov_b32  s25, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[6:7], s[6:7], s[24:25]
	s_lshl_b32 s24, s20, 2
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[8:9], s[8:9], s[24:25]

	s_mul_f32 s16, s16, 0.5
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v30, 0  // v5 = acc0 (tile0, odd), v30 = acc1 (tile1, even)
	s_mov_b32 s36, 0x76543210
	s_mov_b32 s37, 0xfedcba98

	// =========================================================================
	// MAIN 2-TILE x 2-KBLOCK UNROLLED LOOP (128 weights/iter across 2 tiles!)
	// =========================================================================
.p2align 6
.Lloop:
	// 1. Issue ALL 12 weight loads (tile0 bk/bk+2 + tile1 bk/bk+2) in ONE s_clause 0xb!
	s_clause 0xb
	global_load_b32 v6,  v2, s[4:5]   offset:0    // t0 q0_a
	global_load_b32 v7,  v3, s[4:5]   offset:0    // t0 q1_a
	global_load_u8  v8,  v4, s[4:5]   offset:256  // t0 sc_a
	global_load_b32 v22, v2, s[48:49] offset:0    // t1 q0_a
	global_load_b32 v23, v3, s[48:49] offset:0    // t1 q1_a
	global_load_u8  v24, v4, s[48:49] offset:256  // t1 sc_a
	global_load_b32 v9,  v2, s[4:5]   offset:544  // t0 q0_b
	global_load_b32 v10, v3, s[4:5]   offset:544  // t0 q1_b
	global_load_u8  v11, v4, s[4:5]   offset:800  // t0 sc_b
	global_load_b32 v25, v2, s[48:49] offset:544  // t1 q0_b
	global_load_b32 v26, v3, s[48:49] offset:544  // t1 q1_b
	global_load_u8  v27, v4, s[48:49] offset:800  // t1 sc_b

	// 2. Scalar K-cache loads for x_qs[bk], x_qs[bk+2], x_d[bk..bk+3]
	s_clause 0x2
	s_load_b256 s[24:31], s[6:7], 0x0
	s_load_b256 s[40:47], s[6:7], 0x40
	s_load_b128 s[32:35], s[8:9], 0x0

	// 3. Advance all 4 scalar pointers + loop counter
	s_add_nc_u64 s[4:5],   s[4:5],   1088
	s_add_nc_u64 s[48:49], s[48:49], 1088
	s_add_nc_u64 s[6:7],   s[6:7],   128
	s_add_nc_u64 s[8:9],   s[8:9],   16
	s_sub_co_u32 s22, s22, 1

	// 4. Wait for scalar K-cache, prepare shared block-A x & bias_a for BOTH tiles!
	s_wait_kmcnt 0x0
	v_dual_mov_b32 v12, s24 :: v_dual_mov_b32 v13, s28
	v_dual_mov_b32 v14, s26 :: v_dual_mov_b32 v15, s30
	v_cndmask_b32_e32 v12, s25, v12, vcc_lo
	v_cndmask_b32_e32 v13, s29, v13, vcc_lo
	v_cndmask_b32_e32 v14, s27, v14, vcc_lo
	v_cndmask_b32_e32 v15, s31, v15, vcc_lo

	v_dot4_i32_iu8 v28, 0x01010101, v12, 0   neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v13, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v14, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v15, v28 neg_lo:[0,1,0]
	v_lshlrev_b32_e32 v28, 3, v28
	v_sub_nc_u32_e32  v28, 0, v28         // v28 = bias_a (reused for tile0 AND tile1!)

	// 5. Wait for tile0+tile1 block-A weights (6 loads left for block-B still in flight!)
	s_wait_loadcnt 0x6

	// Tile 0 Block A
	v_xor_b32_e32     v17, 0x88888888, v6
	v_xor_b32_e32     v18, 0x88888888, v7
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v8
	v_cvt_f32_i32_e32 v16, v16
	// Interleave tile1 XORs to hide va_sdst latency!
	v_xor_b32_e32     v17, 0x88888888, v22
	v_xor_b32_e32     v18, 0x88888888, v23
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v8, 0, v8, s2
	v_cvt_f32_fp8_e32 v8, v8
	v_mul_f32_e32     v8, s32, v8
	v_fma_f32         v5, v8, v16, v5     // acc0 += d0_a * isum0_a

	// Tile 1 Block A (reusing v12..v15 and v28!)
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v24
	v_cvt_f32_i32_e32 v16, v16
	// Interleave block-B x selection!
	v_dual_mov_b32 v12, s40 :: v_dual_mov_b32 v13, s44
	v_dual_mov_b32 v14, s42 :: v_dual_mov_b32 v15, s46
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v24, 0, v24, s2
	v_cvt_f32_fp8_e32 v24, v24
	v_mul_f32_e32     v24, s32, v24
	v_fma_f32         v30, v24, v16, v30  // acc1 += d1_a * isum1_a

	// Prepare shared block-B x & bias_b for BOTH tiles!
	v_cndmask_b32_e32 v12, s41, v12, vcc_lo
	v_cndmask_b32_e32 v13, s45, v13, vcc_lo
	v_cndmask_b32_e32 v14, s43, v14, vcc_lo
	v_cndmask_b32_e32 v15, s47, v15, vcc_lo

	v_dot4_i32_iu8 v28, 0x01010101, v12, 0   neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v13, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v14, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v15, v28 neg_lo:[0,1,0]
	v_lshlrev_b32_e32 v28, 3, v28
	v_sub_nc_u32_e32  v28, 0, v28         // v28 = bias_b

	// 6. Wait for block-B weights
	s_wait_loadcnt 0x0

	// Tile 0 Block B
	v_xor_b32_e32     v17, 0x88888888, v9
	v_xor_b32_e32     v18, 0x88888888, v10
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v11
	v_cvt_f32_i32_e32 v16, v16
	v_xor_b32_e32     v17, 0x88888888, v25
	v_xor_b32_e32     v18, 0x88888888, v26
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v11, 0, v11, s2
	v_cvt_f32_fp8_e32 v11, v11
	v_mul_f32_e32     v11, s34, v11
	v_fma_f32         v5, v11, v16, v5

	// Tile 1 Block B
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v27
	v_cvt_f32_i32_e32 v16, v16
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v27, 0, v27, s2
	v_cvt_f32_fp8_e32 v27, v27
	v_mul_f32_e32     v27, s34, v27
	v_fma_f32         v30, v27, v16, v30

	s_wait_alu depctr_sa_sdst(0)
	s_cmp_gt_u32 s22, 0
	s_cbranch_scc1 .Lloop

	// =========================================================================
	// EPILOGUE: 1-cycle v_permlanex16_b32 + 2-warp LDS merge for BOTH tiles!
	// =========================================================================
	v_permlanex16_b32 v16, v5,  s36, s37
	v_permlanex16_b32 v17, v30, s36, s37
	v_dual_add_f32 v5, v5, v16 :: v_dual_add_f32 v30, v30, v17

	// LDS byte offset = (pair_in_blk * 32 + r) * 4 = (s19 << 7) + (v4 << 2); tile1 at +64
	s_lshl_b32 s24, s19, 7
	s_wait_alu depctr_sa_sdst(0)
	v_lshl_add_u32 v6, v4, 2, s24

	s_cmp_eq_u32 s20, 1
	s_cbranch_scc0 .Lwait_bar
	s_and_saveexec_b32 s25, vcc_lo
	ds_store_b32 v6, v5
	ds_store_b32 v6, v30 offset:64
	s_mov_b32 exec_lo, s25
	s_wait_dscnt 0x0

.Lwait_bar:
	s_barrier_signal -1
	s_barrier_wait -1

	s_lshl_b32 s22, s21, 4
	s_wait_alu depctr_sa_sdst(0)
	s_cmp_ge_u32 s22, s12
	s_cbranch_scc1 .Lexit
	s_cmp_eq_u32 s20, 0
	s_cbranch_scc0 .Lexit
	s_and_saveexec_b32 s25, vcc_lo
	ds_load_b32 v7, v6
	ds_load_b32 v8, v6 offset:64
	s_lshl_b32 s26, s21, 6              // (tile0 * 16) * 4
	s_wait_alu depctr_sa_sdst(0)
	v_lshl_add_u32 v9, v4, 2, s26       // y byte offset for tile0 (tile1 at +64!)
	s_wait_dscnt 0x0
	v_dual_add_f32 v5, v5, v7 :: v_dual_add_f32 v30, v30, v8
	v_dual_mul_f32 v5, s16, v5 :: v_dual_mul_f32 v30, s16, v30
	s_cmp_eq_u32 s17, 0
	s_cbranch_scc1 .Lstore_y
	global_load_b32 v10, v9, s[10:11] offset:0
	global_load_b32 v11, v9, s[10:11] offset:64
	s_wait_loadcnt 0x0
	v_dual_add_f32 v5, v5, v10 :: v_dual_add_f32 v30, v30, v11
.Lstore_y:
	global_store_b32 v9, v5,  s[10:11] offset:0
	global_store_b32 v9, v30, s[10:11] offset:64
.Lexit:
	s_endpgm
.Lfunc_end0:
	.size	k_gemv_rocmi4_t1_q8_2w_asm, .Lfunc_end0-k_gemv_rocmi4_t1_q8_2w_asm

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_gemv_rocmi4_t1_q8_2w_asm
		.amdhsa_group_segment_fixed_size 512
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 56
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 1
		.amdhsa_next_free_vgpr 32
		.amdhsa_next_free_sgpr 52
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_round_robin_scheduling 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// =============================================================================
// Kernel 2: k_moe_shexp_gate_up_to_q8_asm (Pure RDNA4 gfx1201 MoE+Shexp Gate+Up -> SiLU -> Q8)
//   - Grid: (M_stride/32, n_expert_used + 1, 1), Block: (32, 8, 1)
//   - 100% SGPR-uniform pointers (ZERO 64-bit VGPR pointer adds/stalls!)
//   - 2x K-block unrolled with single s_clause 0xb (12 weight loads: Gate+Up x 2 K-blocks)
//   - Scalar K-cache s_load_b256(x_qs) + s_load_b32(x_d) shared across Gate & Up
//   - Interleaved s_wait_loadcnt 0x6 + 1-cycle v_cvt_f32_fp8 + v_dot4_i32_iu8
//   - Bank-conflict-free 1 KB LDS merge + native RDNA4 DPP Q8 quantization
//   - 32 VGPRs, 68 SGPRs, 0 B private scratch!
// =============================================================================
	.text
	.protected	k_moe_shexp_gate_up_to_q8_asm
	.globl	k_moe_shexp_gate_up_to_q8_asm
	.p2align	8
	.type	k_moe_shexp_gate_up_to_q8_asm,@function
k_moe_shexp_gate_up_to_q8_asm:
	// Kernargs (136 B):
	//   +0   s[4:5]   = W_gate_exps
	//   +8   s[6:7]   = W_up_exps
	//   +16  s[8:9]   = W_gate_shexp
	//   +24  s[10:11] = W_up_shexp
	//   +32  s[12:13] = x_qs
	//   +40  s[14:15] = x_d
	//   +48  s[16:17] = topk_ids
	//   +56  s[18:19] = sc_gate_arr (or null)
	//   +64  s[20:21] = sc_up_arr (or null)
	//   +72  s[22:23] = out_qs
	//   +80  s[24:25] = out_d
	//   +88  s[26:27] = M_stride (int64, % 32 == 0)
	//   +96  s[28:29] = K (int64, % 256 == 0)
	//   +104 s[30:31] = exp_byte_stride (uint64)
	//   +112 s32      = sc_gate_scalar (f32)
	//   +116 s33      = sc_up_scalar (f32)
	//   +120 s34      = sc_gate_shexp (f32)
	//   +124 s35      = sc_up_shexp (f32)
	//   +128 s36      = n_expert_used (i32)
	s_clause 0x4
	s_load_b256 s[4:11],  s[0:1], 0x0
	s_load_b256 s[12:19], s[0:1], 0x20
	s_load_b256 s[20:27], s[0:1], 0x40
	s_load_b256 s[28:35], s[0:1], 0x60
	s_load_b32  s36,      s[0:1], 0x80

	// Decode lane, r, half, warp (v0 = packed threadIdx: [9:0]=x, [19:10]=y)
	v_and_b32_e32 v1, 0x3ff, v0         // v1 = lane (0..31)
	v_bfe_u32     v2, v0, 10, 10        // v2 = warp (0..7)
	v_and_b32_e32 v4, 15, v0            // v4 = r (0..15)
	v_bfe_u32     v3, v0, 4, 1          // v3 = half (0 or 1)
	v_readfirstlane_b32 s40, v2         // s40 = warp (SGPR 0..7)
	v_cmp_eq_u32_e32 vcc_lo, 0, v3      // vcc_lo = (half == 0)

	// Weight byte offsets inside a 272-byte tile16 block
	v_lshlrev_b32_e32 v2, 6, v3         // half * 64
	v_lshl_add_u32    v2, v4, 2, v2     // v2 = v_off_w0 = r*4 + half*64
	v_add_nc_u32_e32  v3, 128, v2       // v3 = v_off_w1 = v_off_w0 + 128

	s_mov_b32 s41, ttmp9                // s41 = blk_m = blockIdx.x
	s_and_b32 s42, ttmp7, 0xffff        // s42 = slot  = blockIdx.y

	s_wait_alu depctr_va_sdst(0)
	s_lshr_b32 s43, s40, 2              // s43 = ti (0 or 1)
	s_and_b32  s44, s40, 3              // s44 = kw (0..3)

	s_wait_kmcnt 0x0

	// Select routed vs shared expert bases and scales (store final scg*0.5 in s18, scu*0.5 in s19)
	s_cmp_eq_u32 s42, s36
	s_cbranch_scc1 .Lgu_is_shexp

	// Routed expert: load e = topk_ids[slot]
	s_lshl_b32 s46, s42, 2
	s_mov_b32  s47, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[16:17], s[16:17], s[46:47]
	s_load_b32 s46, s[16:17], 0x0
	s_wait_kmcnt 0x0                    // s46 = e (int32)
	s_mov_b32  s47, 0

	// W_gate = W_gate_exps + e * exp_byte_stride; W_up = W_up_exps + e * exp_byte_stride
	s_mul_u64  s[48:49], s[46:47], s[30:31]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[4:5], s[4:5], s[48:49]
	s_add_nc_u64 s[6:7], s[6:7], s[48:49]

	// Optional per-expert scales: if sc_gate_arr != 0 load sc_gate_arr[e], else sc_gate_scalar
	s_or_b64 s[48:49], s[18:19], s[18:19]
	s_cbranch_scc0 .Lgu_scg_scalar
	s_lshl_b32 s48, s46, 2
	s_mov_b32  s49, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[18:19], s[18:19], s[48:49]
	s_load_b32 s32, s[18:19], 0x0
.Lgu_scg_scalar:
	s_or_b64 s[48:49], s[20:21], s[20:21]
	s_cbranch_scc0 .Lgu_scu_scalar
	s_lshl_b32 s48, s46, 2
	s_mov_b32  s49, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[20:21], s[20:21], s[48:49]
	s_load_b32 s33, s[20:21], 0x0
.Lgu_scu_scalar:
	s_wait_kmcnt 0x0
	s_mul_f32 s18, s32, 0.5             // s18 = scg * 0.5
	s_mul_f32 s19, s33, 0.5             // s19 = scu * 0.5
	s_branch .Lgu_setup_ptrs

.Lgu_is_shexp:
	s_mov_b64 s[4:5], s[8:9]            // W_gate = W_gate_shexp
	s_mov_b64 s[6:7], s[10:11]          // W_up   = W_up_shexp
	s_mul_f32 s18, s34, 0.5             // s18 = sc_gate_shexp * 0.5
	s_mul_f32 s19, s35, 0.5             // s19 = sc_up_shexp * 0.5

.Lgu_setup_ptrs:
	// n_blocks_k = K >> 5 (s28); iters = n_blocks_k >> 3 (s29)
	s_lshr_b32 s28, s28, 5
	s_wait_alu depctr_sa_sdst(0)
	s_lshr_b32 s29, s28, 3

	// tile = blk_m * 2 + ti -> s45
	s_lshl_b32 s45, s41, 1
	s_wait_alu depctr_sa_sdst(0)
	s_add_co_u32 s45, s45, s43
	// base_off = (tile * n_blocks_k + kw) * 272 -> s[46:47]
	s_wait_alu depctr_sa_sdst(0)
	s_mul_i32 s45, s45, s28
	s_wait_alu depctr_sa_sdst(0)
	s_add_co_u32 s45, s45, s44
	s_wait_alu depctr_sa_sdst(0)
	s_mul_i32    s46, s45, 272
	s_mul_hi_u32 s47, s45, 272
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[4:5], s[4:5], s[46:47]   // tbg
	s_add_nc_u64 s[6:7], s[6:7], s[46:47]   // tbu

	// x_qs += kw * 32; x_d += kw * 4
	s_lshl_b32 s46, s44, 5
	s_mov_b32  s47, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[12:13], s[12:13], s[46:47]
	s_lshl_b32 s46, s44, 2
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[14:15], s[14:15], s[46:47]

	// Precompute output pointers for Warp 0: qblk = slot * (M_stride >> 5) + blk_m
	s_lshr_b32 s45, s26, 5
	s_wait_alu depctr_sa_sdst(0)
	s_mul_i32  s45, s42, s45
	s_wait_alu depctr_sa_sdst(0)
	s_add_co_u32 s45, s45, s41          // s45 = qblk
	s_wait_alu depctr_sa_sdst(0)
	s_lshl_b32 s46, s45, 5              // qblk * 32 bytes for out_qs
	s_mov_b32  s47, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[22:23], s[22:23], s[46:47]
	s_lshl_b32 s46, s45, 2              // qblk * 4 bytes for out_d
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[24:25], s[24:25], s[46:47]

	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v30, 0  // v5 = acc_g (odd), v30 = acc_u (even)
	s_mov_b32 s36, 0x76543210
	s_mov_b32 s37, 0xfedcba98

	// =========================================================================
	// MAIN LOOP: 2 K-blocks (stride 4 = 1088 B) x (Gate + Up) = 12 loads/iter!
	// =========================================================================
.p2align 6
.Lgu_loop:
	s_clause 0xb
	global_load_b32 v6,  v2, s[4:5] offset:0      // bk   gate q0
	global_load_b32 v7,  v3, s[4:5] offset:0      // bk   gate q1
	global_load_u8  v8,  v4, s[4:5] offset:256    // bk   gate sc
	global_load_b32 v22, v2, s[6:7] offset:0      // bk   up   q0
	global_load_b32 v23, v3, s[6:7] offset:0      // bk   up   q1
	global_load_u8  v24, v4, s[6:7] offset:256    // bk   up   sc
	global_load_b32 v9,  v2, s[4:5] offset:1088   // bk+4 gate q0
	global_load_b32 v10, v3, s[4:5] offset:1088   // bk+4 gate q1
	global_load_u8  v11, v4, s[4:5] offset:1344   // bk+4 gate sc
	global_load_b32 v25, v2, s[6:7] offset:1088   // bk+4 up   q0
	global_load_b32 v26, v3, s[6:7] offset:1088   // bk+4 up   q1
	global_load_u8  v27, v4, s[6:7] offset:1344   // bk+4 up   sc

	s_clause 0x3
	s_load_b256 s[48:55], s[12:13], 0x0           // x_qs[bk]
	s_load_b256 s[56:63], s[12:13], 0x80          // x_qs[bk+4]
	s_load_b32  s38,      s[14:15], 0x0           // x_d[bk]
	s_load_b32  s39,      s[14:15], 0x10          // x_d[bk+4]

	s_add_nc_u64 s[4:5],   s[4:5],   2176
	s_add_nc_u64 s[6:7],   s[6:7],   2176
	s_add_nc_u64 s[12:13], s[12:13], 256
	s_add_nc_u64 s[14:15], s[14:15], 32
	s_sub_co_u32 s29, s29, 1

	s_wait_kmcnt 0x0
	// Prepare shared block-A x & bias_a for BOTH Gate and Up!
	v_dual_mov_b32 v12, s48 :: v_dual_mov_b32 v13, s52
	v_dual_mov_b32 v14, s50 :: v_dual_mov_b32 v15, s54
	v_cndmask_b32_e32 v12, s49, v12, vcc_lo
	v_cndmask_b32_e32 v13, s53, v13, vcc_lo
	v_cndmask_b32_e32 v14, s51, v14, vcc_lo
	v_cndmask_b32_e32 v15, s55, v15, vcc_lo

	v_dot4_i32_iu8 v28, 0x01010101, v12, 0   neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v13, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v14, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v15, v28 neg_lo:[0,1,0]
	v_lshlrev_b32_e32 v28, 3, v28
	v_sub_nc_u32_e32  v28, 0, v28

	s_wait_loadcnt 0x6

	// Gate Block A
	v_xor_b32_e32     v17, 0x88888888, v6
	v_xor_b32_e32     v18, 0x88888888, v7
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v8
	v_cvt_f32_i32_e32 v16, v16
	v_xor_b32_e32     v17, 0x88888888, v22
	v_xor_b32_e32     v18, 0x88888888, v23
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v8, 0, v8, s2
	v_cvt_f32_fp8_e32 v8, v8
	v_mul_f32_e32     v8, s38, v8
	v_fma_f32         v5, v8, v16, v5

	// Up Block A (reusing v12..v15 and v28!)
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v24
	v_cvt_f32_i32_e32 v16, v16
	v_dual_mov_b32 v12, s56 :: v_dual_mov_b32 v13, s60
	v_dual_mov_b32 v14, s58 :: v_dual_mov_b32 v15, s62
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v24, 0, v24, s2
	v_cvt_f32_fp8_e32 v24, v24
	v_mul_f32_e32     v24, s38, v24
	v_fma_f32         v30, v24, v16, v30

	// Prepare shared block-B x & bias_b
	v_cndmask_b32_e32 v12, s57, v12, vcc_lo
	v_cndmask_b32_e32 v13, s61, v13, vcc_lo
	v_cndmask_b32_e32 v14, s59, v14, vcc_lo
	v_cndmask_b32_e32 v15, s63, v15, vcc_lo

	v_dot4_i32_iu8 v28, 0x01010101, v12, 0   neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v13, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v14, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v15, v28 neg_lo:[0,1,0]
	v_lshlrev_b32_e32 v28, 3, v28
	v_sub_nc_u32_e32  v28, 0, v28

	s_wait_loadcnt 0x0

	// Gate Block B
	v_xor_b32_e32     v17, 0x88888888, v9
	v_xor_b32_e32     v18, 0x88888888, v10
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v11
	v_cvt_f32_i32_e32 v16, v16
	v_xor_b32_e32     v17, 0x88888888, v25
	v_xor_b32_e32     v18, 0x88888888, v26
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v11, 0, v11, s2
	v_cvt_f32_fp8_e32 v11, v11
	v_mul_f32_e32     v11, s39, v11
	v_fma_f32         v5, v11, v16, v5

	// Up Block B
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v27
	v_cvt_f32_i32_e32 v16, v16
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v27, 0, v27, s2
	v_cvt_f32_fp8_e32 v27, v27
	v_mul_f32_e32     v27, s39, v27
	v_fma_f32         v30, v27, v16, v30

	s_wait_alu depctr_sa_sdst(0)
	s_cmp_gt_u32 s29, 0
	s_cbranch_scc1 .Lgu_loop

	// =========================================================================
	// EPILOGUE: v_permlanex16 + Bank-Conflict-Free LDS Merge + SiLU + DPP Q8!
	// =========================================================================
	v_permlanex16_b32 v16, v5,  s36, s37
	v_permlanex16_b32 v17, v30, s36, s37
	v_dual_add_f32 v5, v5, v16 :: v_dual_add_f32 v30, v30, v17

	// LDS store offset = (kw << 7) + (ti << 6) + (r << 2); s_u at +512
	s_lshl_b32 s46, s44, 7
	s_lshl_b32 s47, s43, 6
	s_wait_alu depctr_sa_sdst(0)
	s_add_co_u32 s46, s46, s47
	s_wait_alu depctr_sa_sdst(0)
	v_lshl_add_u32 v6, v4, 2, s46

	s_and_saveexec_b32 s45, vcc_lo
	ds_store_b32 v6, v5
	ds_store_b32 v6, v30 offset:512
	s_mov_b32 exec_lo, s45
	s_wait_dscnt 0x0

	s_barrier_signal -1
	s_barrier_wait -1

	// Only Warp 0 merges all 4 kw slices for 32 rows (lane 0..31) + SiLU + Q8!
	s_cmp_eq_u32 s40, 0
	s_cbranch_scc0 .Lgu_exit

	v_lshlrev_b32_e32 v6, 2, v1         // lane * 4 (0..124)
	ds_load_b32 v7,  v6 offset:0
	ds_load_b32 v8,  v6 offset:128
	ds_load_b32 v9,  v6 offset:256
	ds_load_b32 v10, v6 offset:384
	ds_load_b32 v11, v6 offset:512
	ds_load_b32 v12, v6 offset:640
	ds_load_b32 v13, v6 offset:768
	ds_load_b32 v14, v6 offset:896
	s_wait_dscnt 0x0

	v_add_f32_e32 v7,  v7,  v8
	v_add_f32_e32 v9,  v9,  v10
	v_add_f32_e32 v12, v11, v12
	v_add_f32_e32 v14, v13, v14
	v_add_f32_e32 v7,  v7,  v9
	v_add_f32_e32 v12, v12, v14
	v_dual_mul_f32 v7,  s18, v7  :: v_dual_mul_f32 v12, s19, v12  // v7=gv (odd), v12=uv (even)

	// val = (gv / (1 + exp(-gv))) * uv
	v_mul_f32_e32 v10, 0xbfb8aa3b, v7   // -gv * log2(e)
	v_exp_f32_e32 v10, v10              // exp(-gv)
	v_add_f32_e32 v10, 1.0, v10         // 1 + exp(-gv)
	v_rcp_f32_e32 v10, v10              // sigmoid(gv)
	v_mul_f32_e32 v11, v7, v12          // gv * uv
	v_mul_f32_e32 v11, v11, v10         // v11 = val

	// RDNA4 DPP Warp32 Q8 Quantization -> out_qs[0..7], out_d[0]
	v_and_b32_e32 v14, 0x7fffffff, v11  // amax = fabsf(val)
	v_max_num_f32_dpp v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_max_num_f32_dpp v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_max_num_f32_dpp v14, v14, v14 row_half_mirror row_mask:0xf bank_mask:0xf
	v_max_num_f32_dpp v14, v14, v14 row_mirror row_mask:0xf bank_mask:0xf
	v_permlanex16_b32 v15, v14, 0, 0
	v_max_num_f32_e32 v14, v14, v15     // v14 = amax across all 32 lanes

	v_mul_f32_e32 v16, 0x3c010204, v14  // v16 = d = amax * (1/127)
	v_rcp_f32_e32 v15, v14
	v_mul_f32_e32 v15, 0x42fe0000, v15  // 127.0f / amax
	v_cmp_lt_f32_e32 vcc_lo, 0, v14
	v_cndmask_b32_e32 v15, 0, v15, vcc_lo // v15 = inv

	v_mul_f32_e32     v11, v11, v15
	v_rndne_f32_e32   v11, v11
	v_cvt_i32_f32_e32 v11, v11
	v_max_i32_e32     v11, -127, v11
	v_min_i32_e32     v11, 127, v11
	v_and_b32_e32     v11, 0xff, v11

	// Pack 4 consecutive lanes into 1 uint32 via 2x v_or_b32_dpp
	v_and_b32_e32     v12, 3, v1
	v_lshlrev_b32_e32 v13, 3, v12       // (lane & 3) * 8
	v_lshlrev_b32_e32 v11, v13, v11
	v_or_b32_dpp      v11, v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_or_b32_dpp      v11, v11, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

	// Store out_qs[lane >> 2] for (lane & 3) == 0, and out_d[0] for lane == 0
	v_cmp_eq_u32_e32  vcc_lo, 0, v12
	v_and_b32_e32     v13, 0x1c, v1     // (lane >> 2) * 4 = lane & 0x1c!
	s_and_saveexec_b32 s45, vcc_lo
	global_store_b32  v13, v11, s[22:23]
	s_mov_b32 exec_lo, s45

	v_cmp_eq_u32_e32  vcc_lo, 0, v1
	s_and_saveexec_b32 s45, vcc_lo
	global_store_b32  v13, v16, s[24:25]
	s_mov_b32 exec_lo, s45

.Lgu_exit:
	s_endpgm
.Lfunc_end1:
	.size	k_moe_shexp_gate_up_to_q8_asm, .Lfunc_end1-k_moe_shexp_gate_up_to_q8_asm

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_moe_shexp_gate_up_to_q8_asm
		.amdhsa_group_segment_fixed_size 1024
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 136
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 1
		.amdhsa_next_free_vgpr 32
		.amdhsa_next_free_sgpr 68
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_round_robin_scheduling 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// =============================================================================
// Kernel 3: k_gemv_rocmi4_t1_q8_hc_combine_sq_asm (2-Tiles/Warp Pure RDNA4 GEMV + HC4 Combine + SumSq)
//   - Grid: (M/32, 1, 1), Block: (32, 8, 1). Precondition: hc==4, M%32==0, K%512==0.
//   - 2 tiles/warp (12 weight loads in ONE s_clause 0xb), 100% SGPR pointers, scalar x_qs/x_d.
//   - Warp 0 & Warp 1 execute HC combine + DPP half-warp sum-of-squares for Tile 0 & Tile 1 in parallel!
//   - 32 VGPRs, 68 SGPRs, 1024 B LDS, 0 B spills!
// =============================================================================
	.text
	.protected	k_gemv_rocmi4_t1_q8_hc_combine_sq_asm
	.globl	k_gemv_rocmi4_t1_q8_hc_combine_sq_asm
	.p2align	8
	.type	k_gemv_rocmi4_t1_q8_hc_combine_sq_asm,@function
k_gemv_rocmi4_t1_q8_hc_combine_sq_asm:
	// Kernargs (72 B):
	//   +0   s[4:5]   = W
	//   +8   s[6:7]   = x_qs
	//   +16  s[8:9]   = x_d
	//   +24  s[10:11] = res_hc
	//   +32  s[12:13] = inject (or null)
	//   +40  s[14:15] = part_sq
	//   +48  s[16:17] = M (int64, % 32 == 0)
	//   +56  s[18:19] = K (int64, % 512 == 0)
	//   +64  s20      = scale_w (f32)
	s_clause 0x2
	s_load_b256 s[4:11],  s[0:1], 0x0
	s_load_b256 s[12:19], s[0:1], 0x20
	s_load_b32  s20,      s[0:1], 0x40

	v_bfe_u32     v1, v0, 10, 10        // v1 = warp (0..7)
	v_and_b32_e32 v4, 15, v0            // v4 = r (0..15)
	v_bfe_u32     v2, v0, 4, 1          // v2 = half (0 or 1)
	v_readfirstlane_b32 s22, v1         // s22 = warp (SGPR 0..7)
	v_cmp_eq_u32_e32 vcc_lo, 0, v2      // vcc_lo = (half == 0)

	v_lshlrev_b32_e32 v3, 6, v2         // half * 64
	v_lshl_add_u32    v2, v4, 2, v3     // v2 = v_off_w0 = r*4 + half*64
	v_add_nc_u32_e32  v3, 128, v2       // v3 = v_off_w1 = v_off_w0 + 128

	s_mov_b32 s23, ttmp9                // s23 = blockIdx.x
	s_lshl_b32 s23, s23, 1              // s23 = tile0 = blockIdx.x * 2

	s_wait_kmcnt 0x0
	s_wait_alu depctr_va_sdst(0)

	// n_blocks_k = K >> 5 (s18); iters = n_blocks_k >> 4 (s24)
	s_lshr_b32 s18, s18, 5
	s_wait_alu depctr_sa_sdst(0)
	s_lshr_b32 s24, s18, 4

	// tile_stride_bytes = n_blocks_k * 272 -> s[26:27]
	s_mul_i32    s26, s18, 272
	s_mul_hi_u32 s27, s18, 272

	// W_ptr0 (s[4:5]) = W + (tile0 * n_blocks_k + warp) * 272
	s_mul_i32 s25, s23, s18
	s_wait_alu depctr_sa_sdst(0)
	s_add_co_u32 s25, s25, s22
	s_wait_alu depctr_sa_sdst(0)
	s_mul_i32    s28, s25, 272
	s_mul_hi_u32 s29, s25, 272
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[4:5], s[4:5], s[28:29]
	// W_ptr1 (s[30:31]) = W_ptr0 + tile_stride_bytes
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[30:31], s[4:5], s[26:27]

	// x_qs += warp * 32; x_d += warp * 4
	s_lshl_b32 s28, s22, 5
	s_mov_b32  s29, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[6:7], s[6:7], s[28:29]
	s_lshl_b32 s28, s22, 2
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[8:9], s[8:9], s[28:29]

	s_mul_f32 s20, s20, 0.5             // s20 = scale_w * 0.5
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v30, 0  // v5 = acc0 (odd), v30 = acc1 (even)
	s_mov_b32 s36, 0x76543210
	s_mov_b32 s37, 0xfedcba98

.p2align 6
.Lhc_loop:
	// 12 weight loads in ONE s_clause 0xb: tile0/tile1 x (bk, bk+8 -> offset 2176)
	s_clause 0xb
	global_load_b32 v6,  v2, s[4:5]   offset:0
	global_load_b32 v7,  v3, s[4:5]   offset:0
	global_load_u8  v8,  v4, s[4:5]   offset:256
	global_load_b32 v22, v2, s[30:31] offset:0
	global_load_b32 v23, v3, s[30:31] offset:0
	global_load_u8  v24, v4, s[30:31] offset:256
	global_load_b32 v9,  v2, s[4:5]   offset:2176
	global_load_b32 v10, v3, s[4:5]   offset:2176
	global_load_u8  v11, v4, s[4:5]   offset:2432
	global_load_b32 v25, v2, s[30:31] offset:2176
	global_load_b32 v26, v3, s[30:31] offset:2176
	global_load_u8  v27, v4, s[30:31] offset:2432

	s_clause 0x3
	s_load_b256 s[48:55], s[6:7], 0x0
	s_load_b256 s[56:63], s[6:7], 0x100
	s_load_b32  s38,      s[8:9], 0x0
	s_load_b32  s39,      s[8:9], 0x20

	s_add_nc_u64 s[4:5],   s[4:5],   4352
	s_add_nc_u64 s[30:31], s[30:31], 4352
	s_add_nc_u64 s[6:7],   s[6:7],   512
	s_add_nc_u64 s[8:9],   s[8:9],   64
	s_sub_co_u32 s24, s24, 1

	s_wait_kmcnt 0x0
	v_dual_mov_b32 v12, s48 :: v_dual_mov_b32 v13, s52
	v_dual_mov_b32 v14, s50 :: v_dual_mov_b32 v15, s54
	v_cndmask_b32_e32 v12, s49, v12, vcc_lo
	v_cndmask_b32_e32 v13, s53, v13, vcc_lo
	v_cndmask_b32_e32 v14, s51, v14, vcc_lo
	v_cndmask_b32_e32 v15, s55, v15, vcc_lo

	v_dot4_i32_iu8 v28, 0x01010101, v12, 0   neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v13, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v14, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v15, v28 neg_lo:[0,1,0]
	v_lshlrev_b32_e32 v28, 3, v28
	v_sub_nc_u32_e32  v28, 0, v28

	s_wait_loadcnt 0x6

	// Tile 0 Block A
	v_xor_b32_e32     v17, 0x88888888, v6
	v_xor_b32_e32     v18, 0x88888888, v7
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v8
	v_cvt_f32_i32_e32 v16, v16
	v_xor_b32_e32     v17, 0x88888888, v22
	v_xor_b32_e32     v18, 0x88888888, v23
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v8, 0, v8, s2
	v_cvt_f32_fp8_e32 v8, v8
	v_mul_f32_e32     v8, s38, v8
	v_fma_f32         v5, v8, v16, v5

	// Tile 1 Block A
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v24
	v_cvt_f32_i32_e32 v16, v16
	v_dual_mov_b32 v12, s56 :: v_dual_mov_b32 v13, s60
	v_dual_mov_b32 v14, s58 :: v_dual_mov_b32 v15, s62
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v24, 0, v24, s2
	v_cvt_f32_fp8_e32 v24, v24
	v_mul_f32_e32     v24, s38, v24
	v_fma_f32         v30, v24, v16, v30

	// Prepare Block B x & bias_b
	v_cndmask_b32_e32 v12, s57, v12, vcc_lo
	v_cndmask_b32_e32 v13, s61, v13, vcc_lo
	v_cndmask_b32_e32 v14, s59, v14, vcc_lo
	v_cndmask_b32_e32 v15, s63, v15, vcc_lo

	v_dot4_i32_iu8 v28, 0x01010101, v12, 0   neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v13, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v14, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v15, v28 neg_lo:[0,1,0]
	v_lshlrev_b32_e32 v28, 3, v28
	v_sub_nc_u32_e32  v28, 0, v28

	s_wait_loadcnt 0x0

	// Tile 0 Block B
	v_xor_b32_e32     v17, 0x88888888, v9
	v_xor_b32_e32     v18, 0x88888888, v10
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v11
	v_cvt_f32_i32_e32 v16, v16
	v_xor_b32_e32     v17, 0x88888888, v25
	v_xor_b32_e32     v18, 0x88888888, v26
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v11, 0, v11, s2
	v_cvt_f32_fp8_e32 v11, v11
	v_mul_f32_e32     v11, s39, v11
	v_fma_f32         v5, v11, v16, v5

	// Tile 1 Block B
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v27
	v_cvt_f32_i32_e32 v16, v16
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v27, 0, v27, s2
	v_cvt_f32_fp8_e32 v27, v27
	v_mul_f32_e32     v27, s39, v27
	v_fma_f32         v30, v27, v16, v30

	s_wait_alu depctr_sa_sdst(0)
	s_cmp_gt_u32 s24, 0
	s_cbranch_scc1 .Lhc_loop

	// =========================================================================
	// EPILOGUE: v_permlanex16 + LDS Merge + Parallel Warp0/1 HC4 Combine + SumSq!
	// =========================================================================
	v_permlanex16_b32 v16, v5,  s36, s37
	v_permlanex16_b32 v17, v30, s36, s37
	v_dual_add_f32 v5, v5, v16 :: v_dual_add_f32 v30, v30, v17

	// Store s_acc0[warp][r] at (warp<<6)+(r<<2), s_acc1 at +512
	s_lshl_b32 s28, s22, 6
	s_wait_alu depctr_sa_sdst(0)
	v_lshl_add_u32 v6, v4, 2, s28
	s_and_saveexec_b32 s29, vcc_lo
	ds_store_b32 v6, v5
	ds_store_b32 v6, v30 offset:512
	s_mov_b32 exec_lo, s29
	s_wait_dscnt 0x0

	s_barrier_signal -1
	s_barrier_wait -1

	// Warp 0 handles tile0 (s23+0), Warp 1 handles tile1 (s23+1) IN PARALLEL!
	s_cmp_lt_u32 s22, 2
	s_cbranch_scc0 .Lhc_exit

	// Keep only half == 0 (lanes 0..15) active
	s_and_b32 exec_lo, exec_lo, vcc_lo

	// Load 8 warp partials for this tile: base = (warp * 512) + r * 4
	s_lshl_b32 s28, s22, 9
	s_wait_alu depctr_sa_sdst(0)
	v_lshl_add_u32 v6, v4, 2, s28
	ds_load_b32 v7,  v6 offset:0
	ds_load_b32 v8,  v6 offset:64
	ds_load_b32 v9,  v6 offset:128
	ds_load_b32 v10, v6 offset:192
	ds_load_b32 v11, v6 offset:256
	ds_load_b32 v12, v6 offset:320
	ds_load_b32 v13, v6 offset:384
	ds_load_b32 v14, v6 offset:448

	// Compute my_tile = tile0 + warp -> s23; byte offset of row = (my_tile*16 + r)*4
	s_add_co_u32 s23, s23, s22
	// Load inject[0..3] if inject != 0, else 1.0f
	s_mov_b32 s40, 0x3f800000
	s_mov_b32 s41, 0x3f800000
	s_mov_b32 s42, 0x3f800000
	s_mov_b32 s43, 0x3f800000
	s_or_b64 s[28:29], s[12:13], s[12:13]
	s_cbranch_scc0 .Lhc_inj_ready
	s_load_b128 s[44:47], s[12:13], 0x0
	s_wait_kmcnt 0x0
	// Compute w_inj[c] = 2.0f / (1.0f + expf(-inject[c])) in lane 0..3 -> readlane!
	v_mov_b32_e32 v15, s44
	v_mul_f32_e32 v15, 0xbfb8aa3b, v15
	v_exp_f32_e32 v15, v15
	v_add_f32_e32 v15, 1.0, v15
	v_rcp_f32_e32 v15, v15
	v_mul_f32_e32 v15, 2.0, v15
	v_readfirstlane_b32 s40, v15

	v_mov_b32_e32 v15, s45
	v_mul_f32_e32 v15, 0xbfb8aa3b, v15
	v_exp_f32_e32 v15, v15
	v_add_f32_e32 v15, 1.0, v15
	v_rcp_f32_e32 v15, v15
	v_mul_f32_e32 v15, 2.0, v15
	v_readfirstlane_b32 s41, v15

	v_mov_b32_e32 v15, s46
	v_mul_f32_e32 v15, 0xbfb8aa3b, v15
	v_exp_f32_e32 v15, v15
	v_add_f32_e32 v15, 1.0, v15
	v_rcp_f32_e32 v15, v15
	v_mul_f32_e32 v15, 2.0, v15
	v_readfirstlane_b32 s42, v15

	v_mov_b32_e32 v15, s47
	v_mul_f32_e32 v15, 0xbfb8aa3b, v15
	v_exp_f32_e32 v15, v15
	v_add_f32_e32 v15, 1.0, v15
	v_rcp_f32_e32 v15, v15
	v_mul_f32_e32 v15, 2.0, v15
	v_readfirstlane_b32 s43, v15
.Lhc_inj_ready:
	s_wait_dscnt 0x0
	v_add_f32_e32 v7,  v7,  v8
	v_add_f32_e32 v9,  v9,  v10
	v_add_f32_e32 v11, v11, v12
	v_add_f32_e32 v13, v13, v14
	v_add_f32_e32 v7,  v7,  v9
	v_add_f32_e32 v11, v11, v13
	v_add_f32_e32 v7,  v7,  v11
	v_mul_f32_e32 v7,  s20, v7          // v7 = total

	// Byte offsets for res_hc: v20 = (my_tile*16 + r)*4; stride_c = M * 4 (s26, s27=0)
	s_lshl_b32 s28, s23, 6
	s_lshl_b32 s26, s16, 2              // M * 4 bytes per HC channel
	s_mov_b32  s27, 0
	// n_tiles * 4 bytes per part_sq channel = (M >> 4) * 4 = M >> 2 -> s32, s33=0
	s_lshr_b32 s32, s16, 2
	s_mov_b32  s33, 0
	// part_sq += my_tile * 4
	s_lshl_b32 s34, s23, 2
	s_mov_b32  s35, 0
	s_wait_alu depctr_sa_sdst(0)
	v_lshl_add_u32 v20, v4, 2, s28
	s_add_nc_u64 s[14:15], s[14:15], s[34:35]
	// Precompute 4 res_hc channel base pointers: c0=s[10:11], c1=s[48:49], c2=s[50:51], c3=s[52:53]
	s_add_nc_u64 s[48:49], s[10:11], s[26:27]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[50:51], s[48:49], s[26:27]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[52:53], s[50:51], s[26:27]

	// Issue all 4 res_hc loads together!
	s_clause 0x3
	global_load_b32 v8,  v20, s[10:11]
	global_load_b32 v9,  v20, s[48:49]
	global_load_b32 v10, v20, s[50:51]
	global_load_b32 v11, v20, s[52:53]
	s_wait_alu depctr_va_sdst(0)
	s_wait_loadcnt 0x0

	// Update all 4 HC channels
	v_fma_f32 v8,  v7, s40, v8
	v_fma_f32 v9,  v7, s41, v9
	v_fma_f32 v10, v7, s42, v10
	v_fma_f32 v11, v7, s43, v11

	global_store_b32 v20, v8,  s[10:11]
	global_store_b32 v20, v9,  s[48:49]
	global_store_b32 v20, v10, s[50:51]
	global_store_b32 v20, v11, s[52:53]

	// Half-warp DPP sum-of-squares for all 4 channels (lanes 0..15)
	v_mul_f32_e32 v8,  v8,  v8
	v_mul_f32_e32 v9,  v9,  v9
	v_mul_f32_e32 v10, v10, v10
	v_mul_f32_e32 v11, v11, v11

	v_add_f32_dpp v8,  v8,  v8  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v9,  v9,  v9  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v11, v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf

	v_add_f32_dpp v8,  v8,  v8  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v9,  v9,  v9  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v11, v11, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

	v_add_f32_dpp v8,  v8,  v8  row_half_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v9,  v9,  v9  row_half_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v10, v10, v10 row_half_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v11, v11, v11 row_half_mirror row_mask:0xf bank_mask:0xf

	v_add_f32_dpp v8,  v8,  v8  row_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v9,  v9,  v9  row_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v10, v10, v10 row_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v11, v11, v11 row_mirror row_mask:0xf bank_mask:0xf

	// Lane 0 stores part_sq[c * n_tiles + my_tile]
	v_cmp_eq_u32_e32 vcc_lo, 0, v4
	s_and_b32 exec_lo, exec_lo, vcc_lo
	v_mov_b32_e32 v21, 0
	s_add_nc_u64 s[54:55], s[14:15], s[32:33]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[56:57], s[54:55], s[32:33]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[58:59], s[56:57], s[32:33]
	global_store_b32 v21, v8,  s[14:15]
	global_store_b32 v21, v9,  s[54:55]
	global_store_b32 v21, v10, s[56:57]
	global_store_b32 v21, v11, s[58:59]

.Lhc_exit:
	s_endpgm
.Lfunc_end2:
	.size	k_gemv_rocmi4_t1_q8_hc_combine_sq_asm, .Lfunc_end2-k_gemv_rocmi4_t1_q8_hc_combine_sq_asm

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_gemv_rocmi4_t1_q8_hc_combine_sq_asm
		.amdhsa_group_segment_fixed_size 1024
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 72
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 1
		.amdhsa_next_free_vgpr 32
		.amdhsa_next_free_sgpr 68
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_round_robin_scheduling 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

// =============================================================================
// Kernel 4: k_moe_shexp_down_q8_hc_combine_t1_asm (1-Tile/Block 128-Block 4-KBlock-Burst Pure RDNA4 MoE+Shexp Down + HC4)
//   - Grid: (M/16, 1, 1), Block: (32, 9, 1). Precondition: n_expert_used==8, hc==4, K_exp==K_sh, M%16==0, K_exp%128==0.
//   - 128 blocks = 4 blocks/WGP (36 waves/WGP) for max GDDR6 latency hiding!
//   - 4 contiguous K-blocks/iter in ONE s_clause 0xb (12 weight loads = 1088 B sequential burst!),
//     scalar s_load_b512(h_qs) x 2 + s_load_b128(h_d), 100% SGPR pointers!
//   - 32 VGPRs, 68 SGPRs, 576 B LDS, 0 B spills!
// =============================================================================
	.text
	.protected	k_moe_shexp_down_q8_hc_combine_t1_asm
	.globl	k_moe_shexp_down_q8_hc_combine_t1_asm
	.p2align	8
	.type	k_moe_shexp_down_q8_hc_combine_t1_asm,@function
k_moe_shexp_down_q8_hc_combine_t1_asm:
	// Kernargs (128 B):
	//   +0   s[4:5]   = W_down_exps
	//   +8   s[6:7]   = W_down_shexp
	//   +16  s[8:9]   = h_qs
	//   +24  s[10:11] = h_d
	//   +32  s[12:13] = topk_ids
	//   +40  s[14:15] = topk_weights
	//   +48  s[16:17] = shexp_gate (or null)
	//   +56  s[18:19] = sc_down_arr (or null)
	//   +64  s[20:21] = res_hc
	//   +72  s[22:23] = inject (or null)
	//   +80  s[24:25] = part_sq
	//   +88  s[26:27] = M (int64, % 16 == 0)
	//   +96  s[28:29] = K_exp (int64, == K_sh, % 128 == 0)
	//   +104 s[30:31] = K_stride (int64)
	//   +112 s[32:33] = exp_byte_stride (uint64)
	//   +120 s34      = sc_down_scalar (f32)
	//   +124 s35      = sc_down_shexp (f32)
	s_clause 0x3
	s_load_b256 s[4:11],  s[0:1], 0x0
	s_load_b256 s[12:19], s[0:1], 0x20
	s_load_b256 s[20:27], s[0:1], 0x40
	s_load_b256 s[28:35], s[0:1], 0x60

	v_bfe_u32     v1, v0, 10, 10        // v1 = warp (0..8)
	v_and_b32_e32 v4, 15, v0            // v4 = r (0..15)
	v_bfe_u32     v2, v0, 4, 1          // v2 = half (0 or 1)
	v_readfirstlane_b32 s40, v1         // s40 = warp (SGPR 0..8)
	v_cmp_eq_u32_e32 vcc_lo, 0, v2      // vcc_lo = (half == 0)

	v_lshlrev_b32_e32 v3, 6, v2         // half * 64
	v_lshl_add_u32    v2, v4, 2, v3     // v2 = v_off_w0 = r*4 + half*64
	v_add_nc_u32_e32  v3, 128, v2       // v3 = v_off_w1 = v_off_w0 + 128

	s_mov_b32 s41, ttmp9                // s41 = tile = blockIdx.x

	s_wait_kmcnt 0x0
	s_wait_alu depctr_va_sdst(0)

	s_cmp_eq_u32 s40, 8
	s_cbranch_scc1 .Lmd_is_shexp

	s_lshl_b32 s44, s40, 2
	s_mov_b32  s45, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[12:13], s[12:13], s[44:45]
	s_add_nc_u64 s[14:15], s[14:15], s[44:45]
	s_clause 0x1
	s_load_b32 s44, s[12:13], 0x0       // s44 = e
	s_load_b32 s43, s[14:15], 0x0       // s43 = topk_weights[warp]
	s_wait_kmcnt 0x0
	s_mov_b32 s45, 0

	s_mul_u64 s[46:47], s[44:45], s[32:33]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[4:5], s[4:5], s[46:47]

	s_or_b64 s[46:47], s[18:19], s[18:19]
	s_cbranch_scc0 .Lmd_sc_scalar
	s_lshl_b32 s46, s44, 2
	s_mov_b32  s47, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[18:19], s[18:19], s[46:47]
	s_load_b32 s34, s[18:19], 0x0
	s_wait_kmcnt 0x0
.Lmd_sc_scalar:
	s_mul_f32 s42, s34, s43
	s_wait_alu depctr_sa_sdst(0)
	s_mul_f32 s42, s42, 0.5             // s42 = ew * 0.5
	s_branch .Lmd_setup_ptrs

.Lmd_is_shexp:
	s_mov_b64 s[4:5], s[6:7]
	s_mov_b32 s43, 0x3f800000
	s_or_b64 s[46:47], s[16:17], s[16:17]
	s_cbranch_scc0 .Lmd_sh_no_gate
	s_load_b32 s43, s[16:17], 0x0
	s_wait_kmcnt 0x0
.Lmd_sh_no_gate:
	s_mul_f32 s42, s35, s43
	s_wait_alu depctr_sa_sdst(0)
	s_mul_f32 s42, s42, 0.5

.Lmd_setup_ptrs:
	// n_blocks_k = K_exp >> 5 (s28); iters = n_blocks_k >> 1 (s29: 2 K-blocks/iter = 6 loads -> optimal MSHR!)
	s_lshr_b32 s28, s28, 5
	s_wait_alu depctr_sa_sdst(0)
	s_lshr_b32 s29, s28, 1

	// W_ptr (s[4:5]) = W_base + tile * n_blocks_k * 272
	s_mul_i32 s43, s41, s28
	s_wait_alu depctr_sa_sdst(0)
	s_mul_i32    s46, s43, 272
	s_mul_hi_u32 s47, s43, 272
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[4:5], s[4:5], s[46:47]

	// h_qs += warp * K_stride (bytes); h_d += warp * (K_stride >> 3) (bytes)
	s_mul_i32 s46, s40, s30
	s_mov_b32 s47, 0
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[8:9], s[8:9], s[46:47]
	s_lshr_b32 s46, s46, 3
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[10:11], s[10:11], s[46:47]

	v_mov_b32_e32 v5, 0
	s_mov_b32 s36, 0x76543210
	s_mov_b32 s37, 0xfedcba98

.p2align 6
.Lmd_loop:
	// 6 sequential weight loads (2 consecutive K-blocks = 544 B) in ONE s_clause 0x5 -> optimal 36-wave/WGP MSHR!
	s_clause 0x5
	global_load_b32 v6,  v2, s[4:5] offset:0
	global_load_b32 v7,  v3, s[4:5] offset:0
	global_load_u8  v8,  v4, s[4:5] offset:256
	global_load_b32 v22, v2, s[4:5] offset:272
	global_load_b32 v23, v3, s[4:5] offset:272
	global_load_u8  v24, v4, s[4:5] offset:528

	s_clause 0x2
	s_load_b256 s[48:55], s[8:9],   0x0
	s_load_b256 s[56:63], s[8:9],   0x20
	s_load_b64  s[44:45], s[10:11], 0x0

	s_add_nc_u64 s[4:5],   s[4:5],   544
	s_add_nc_u64 s[8:9],   s[8:9],   64
	s_add_nc_u64 s[10:11], s[10:11], 8
	s_sub_co_u32 s29, s29, 1

	s_wait_kmcnt 0x0
	// Block 0 x & bias
	v_dual_mov_b32 v12, s48 :: v_dual_mov_b32 v13, s52
	v_dual_mov_b32 v14, s50 :: v_dual_mov_b32 v15, s54
	v_cndmask_b32_e32 v12, s49, v12, vcc_lo
	v_cndmask_b32_e32 v13, s53, v13, vcc_lo
	v_cndmask_b32_e32 v14, s51, v14, vcc_lo
	v_cndmask_b32_e32 v15, s55, v15, vcc_lo
	v_dot4_i32_iu8 v28, 0x01010101, v12, 0   neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v13, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v14, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v15, v28 neg_lo:[0,1,0]
	v_lshlrev_b32_e32 v28, 3, v28
	v_sub_nc_u32_e32  v28, 0, v28

	s_wait_loadcnt 0x3
	// Block 0
	v_xor_b32_e32     v17, 0x88888888, v6
	v_xor_b32_e32     v18, 0x88888888, v7
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v8
	v_cvt_f32_i32_e32 v16, v16
	v_dual_mov_b32 v12, s56 :: v_dual_mov_b32 v13, s60
	v_dual_mov_b32 v14, s58 :: v_dual_mov_b32 v15, s62
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v8, 0, v8, s2
	v_cvt_f32_fp8_e32 v8, v8
	v_mul_f32_e32     v8, s44, v8
	v_fma_f32         v5, v8, v16, v5

	// Block 1 x & bias
	v_cndmask_b32_e32 v12, s57, v12, vcc_lo
	v_cndmask_b32_e32 v13, s61, v13, vcc_lo
	v_cndmask_b32_e32 v14, s59, v14, vcc_lo
	v_cndmask_b32_e32 v15, s63, v15, vcc_lo
	v_dot4_i32_iu8 v28, 0x01010101, v12, 0   neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v13, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v14, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8 v28, 0x01010101, v15, v28 neg_lo:[0,1,0]
	v_lshlrev_b32_e32 v28, 3, v28
	v_sub_nc_u32_e32  v28, 0, v28

	s_wait_loadcnt 0x0
	// Block 1
	v_xor_b32_e32     v17, 0x88888888, v22
	v_xor_b32_e32     v18, 0x88888888, v23
	v_and_b32_e32     v19, 0x0f0f0f0f, v17
	v_lshrrev_b32_e32 v17, 4, v17
	v_and_b32_e32     v17, 0x0f0f0f0f, v17
	v_and_b32_e32     v20, 0x0f0f0f0f, v18
	v_lshrrev_b32_e32 v18, 4, v18
	v_and_b32_e32     v18, 0x0f0f0f0f, v18
	v_dot4_i32_iu8    v16, v19, v12, v28 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v17, v13, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v20, v14, v16 neg_lo:[0,1,0]
	v_dot4_i32_iu8    v16, v18, v15, v16 neg_lo:[0,1,0]
	v_cmp_gt_u32_e64  s2, 0x7f, v24
	v_cvt_f32_i32_e32 v16, v16
	s_wait_alu depctr_va_sdst(0)
	v_cndmask_b32_e64 v24, 0, v24, s2
	v_cvt_f32_fp8_e32 v24, v24
	v_mul_f32_e32     v24, s45, v24
	v_fma_f32         v5, v24, v16, v5

	s_wait_alu depctr_sa_sdst(0)
	s_cmp_gt_u32 s29, 0
	s_cbranch_scc1 .Lmd_loop

	// =========================================================================
	// EPILOGUE: Scale by ew*0.5 + v_permlanex16 + 9-Warp LDS + Warp 0 HC4 Combine!
	// =========================================================================
	v_mul_f32_e32     v5, s42, v5
	v_permlanex16_b32 v16, v5, s36, s37
	v_add_f32_e32     v5, v5, v16

	s_lshl_b32 s46, s40, 6
	s_wait_alu depctr_sa_sdst(0)
	v_lshl_add_u32 v6, v4, 2, s46
	s_and_saveexec_b32 s47, vcc_lo
	ds_store_b32 v6, v5
	s_mov_b32 exec_lo, s47
	s_wait_dscnt 0x0

	s_barrier_signal -1
	s_barrier_wait -1

	s_cmp_eq_u32 s40, 0
	s_cbranch_scc0 .Lmd_exit

	s_and_b32 exec_lo, exec_lo, vcc_lo

	v_lshlrev_b32_e32 v6, 2, v4
	ds_load_b32 v7,  v6 offset:0
	ds_load_b32 v8,  v6 offset:64
	ds_load_b32 v9,  v6 offset:128
	ds_load_b32 v10, v6 offset:192
	ds_load_b32 v11, v6 offset:256
	ds_load_b32 v12, v6 offset:320
	ds_load_b32 v13, v6 offset:384
	ds_load_b32 v14, v6 offset:448
	ds_load_b32 v15, v6 offset:512

	// Compute w_inj[0..3]
	s_mov_b32 s52, 0x3f800000
	s_mov_b32 s53, 0x3f800000
	s_mov_b32 s54, 0x3f800000
	s_mov_b32 s55, 0x3f800000
	s_or_b64 s[46:47], s[22:23], s[22:23]
	s_cbranch_scc0 .Lmd_inj_ready
	s_load_b128 s[48:51], s[22:23], 0x0
	s_wait_kmcnt 0x0
	v_mov_b32_e32 v16, s48
	v_mul_f32_e32 v16, 0xbfb8aa3b, v16
	v_exp_f32_e32 v16, v16
	v_add_f32_e32 v16, 1.0, v16
	v_rcp_f32_e32 v16, v16
	v_mul_f32_e32 v16, 2.0, v16
	v_readfirstlane_b32 s52, v16

	v_mov_b32_e32 v16, s49
	v_mul_f32_e32 v16, 0xbfb8aa3b, v16
	v_exp_f32_e32 v16, v16
	v_add_f32_e32 v16, 1.0, v16
	v_rcp_f32_e32 v16, v16
	v_mul_f32_e32 v16, 2.0, v16
	v_readfirstlane_b32 s53, v16

	v_mov_b32_e32 v16, s50
	v_mul_f32_e32 v16, 0xbfb8aa3b, v16
	v_exp_f32_e32 v16, v16
	v_add_f32_e32 v16, 1.0, v16
	v_rcp_f32_e32 v16, v16
	v_mul_f32_e32 v16, 2.0, v16
	v_readfirstlane_b32 s54, v16

	v_mov_b32_e32 v16, s51
	v_mul_f32_e32 v16, 0xbfb8aa3b, v16
	v_exp_f32_e32 v16, v16
	v_add_f32_e32 v16, 1.0, v16
	v_rcp_f32_e32 v16, v16
	v_mul_f32_e32 v16, 2.0, v16
	v_readfirstlane_b32 s55, v16
.Lmd_inj_ready:
	s_wait_dscnt 0x0
	v_add_f32_e32 v7,  v7,  v8
	v_add_f32_e32 v9,  v9,  v10
	v_add_f32_e32 v11, v11, v12
	v_add_f32_e32 v13, v13, v14
	v_add_f32_e32 v7,  v7,  v9
	v_add_f32_e32 v11, v11, v13
	v_add_f32_e32 v7,  v7,  v11
	v_add_f32_e32 v7,  v7,  v15

	s_lshl_b32 s46, s41, 6
	s_lshl_b32 s44, s26, 2
	s_mov_b32  s45, 0
	s_lshr_b32 s32, s26, 2
	s_mov_b32  s33, 0
	s_lshl_b32 s34, s41, 2
	s_mov_b32  s35, 0
	s_wait_alu depctr_sa_sdst(0)
	v_lshl_add_u32 v20, v4, 2, s46
	s_add_nc_u64 s[24:25], s[24:25], s[34:35]
	s_add_nc_u64 s[56:57], s[20:21], s[44:45]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[58:59], s[56:57], s[44:45]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[60:61], s[58:59], s[44:45]

	s_clause 0x3
	global_load_b32 v8,  v20, s[20:21]
	global_load_b32 v9,  v20, s[56:57]
	global_load_b32 v10, v20, s[58:59]
	global_load_b32 v11, v20, s[60:61]
	s_wait_alu depctr_va_sdst(0)
	s_wait_loadcnt 0x0

	v_fma_f32 v8,  v7, s52, v8
	v_fma_f32 v9,  v7, s53, v9
	v_fma_f32 v10, v7, s54, v10
	v_fma_f32 v11, v7, s55, v11

	global_store_b32 v20, v8,  s[20:21]
	global_store_b32 v20, v9,  s[56:57]
	global_store_b32 v20, v10, s[58:59]
	global_store_b32 v20, v11, s[60:61]

	v_mul_f32_e32 v8,  v8,  v8
	v_mul_f32_e32 v9,  v9,  v9
	v_mul_f32_e32 v10, v10, v10
	v_mul_f32_e32 v11, v11, v11

	v_add_f32_dpp v8,  v8,  v8  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v9,  v9,  v9  quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v10, v10, v10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v11, v11, v11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf

	v_add_f32_dpp v8,  v8,  v8  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v9,  v9,  v9  quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v10, v10, v10 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v11, v11, v11 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

	v_add_f32_dpp v8,  v8,  v8  row_half_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v9,  v9,  v9  row_half_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v10, v10, v10 row_half_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v11, v11, v11 row_half_mirror row_mask:0xf bank_mask:0xf

	v_add_f32_dpp v8,  v8,  v8  row_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v9,  v9,  v9  row_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v10, v10, v10 row_mirror row_mask:0xf bank_mask:0xf
	v_add_f32_dpp v11, v11, v11 row_mirror row_mask:0xf bank_mask:0xf

	v_cmp_eq_u32_e32 vcc_lo, 0, v4
	s_and_b32 exec_lo, exec_lo, vcc_lo
	v_mov_b32_e32 v21, 0
	s_add_nc_u64 s[62:63], s[24:25], s[32:33]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[48:49], s[62:63], s[32:33]
	s_wait_alu depctr_sa_sdst(0)
	s_add_nc_u64 s[50:51], s[48:49], s[32:33]
	global_store_b32 v21, v8,  s[24:25]
	global_store_b32 v21, v9,  s[62:63]
	global_store_b32 v21, v10, s[48:49]
	global_store_b32 v21, v11, s[50:51]

.Lmd_exit:
	s_endpgm
.Lfunc_end3:
	.size	k_moe_shexp_down_q8_hc_combine_t1_asm, .Lfunc_end3-k_moe_shexp_down_q8_hc_combine_t1_asm

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_moe_shexp_down_q8_hc_combine_t1_asm
		.amdhsa_group_segment_fixed_size 576
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 128
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 1
		.amdhsa_next_free_vgpr 32
		.amdhsa_next_free_sgpr 68
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_round_robin_scheduling 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel

	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           8
        .value_kind:     by_value
      - .offset:         40
        .size:           8
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 512
    .kernarg_segment_align: 8
    .kernarg_segment_size: 56
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           k_gemv_rocmi4_t1_q8_2w_asm
    .private_segment_fixed_size: 0
    .sgpr_count:     52
    .sgpr_spill_count: 0
    .symbol:         k_gemv_rocmi4_t1_q8_2w_asm.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     32
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         64
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         72
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         80
        .size:           8
        .value_kind:     global_buffer
      - .offset:         88
        .size:           8
        .value_kind:     by_value
      - .offset:         96
        .size:           8
        .value_kind:     by_value
      - .offset:         104
        .size:           8
        .value_kind:     by_value
      - .offset:         112
        .size:           4
        .value_kind:     by_value
      - .offset:         116
        .size:           4
        .value_kind:     by_value
      - .offset:         120
        .size:           4
        .value_kind:     by_value
      - .offset:         124
        .size:           4
        .value_kind:     by_value
      - .offset:         128
        .size:           4
        .value_kind:     by_value
      - .offset:         132
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 1024
    .kernarg_segment_align: 8
    .kernarg_segment_size: 136
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           k_moe_shexp_gate_up_to_q8_asm
    .private_segment_fixed_size: 0
    .sgpr_count:     68
    .sgpr_spill_count: 0
    .symbol:         k_moe_shexp_gate_up_to_q8_asm.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     32
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
      - .offset:         48
        .size:           8
        .value_kind:     by_value
      - .offset:         56
        .size:           8
        .value_kind:     by_value
      - .offset:         64
        .size:           4
        .value_kind:     by_value
      - .offset:         68
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 1024
    .kernarg_segment_align: 8
    .kernarg_segment_size: 72
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           k_gemv_rocmi4_t1_q8_hc_combine_sq_asm
    .private_segment_fixed_size: 0
    .sgpr_count:     68
    .sgpr_spill_count: 0
    .symbol:         k_gemv_rocmi4_t1_q8_hc_combine_sq_asm.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     32
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         64
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         72
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         80
        .size:           8
        .value_kind:     global_buffer
      - .offset:         88
        .size:           8
        .value_kind:     by_value
      - .offset:         96
        .size:           8
        .value_kind:     by_value
      - .offset:         104
        .size:           8
        .value_kind:     by_value
      - .offset:         112
        .size:           8
        .value_kind:     by_value
      - .offset:         120
        .size:           4
        .value_kind:     by_value
      - .offset:         124
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 576
    .kernarg_segment_align: 8
    .kernarg_segment_size: 128
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 288
    .name:           k_moe_shexp_down_q8_hc_combine_t1_asm
    .private_segment_fixed_size: 0
    .sgpr_count:     68
    .sgpr_spill_count: 0
    .symbol:         k_moe_shexp_down_q8_hc_combine_t1_asm.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     32
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgpu12.01-amd-amdhsa-unknown-gfx1201
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
