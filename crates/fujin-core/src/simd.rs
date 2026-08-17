use wide::f32x8;

const LANES: usize = 8;

/// Canonical chunked-8 accumulation order (PLAN_MATH §2.2).
///
/// For every output element the products `p_k` are summed in chunks of 8:
/// 8 lane-wise accumulators run over `p[8j..8j+8]` in order, the horizontal
/// reduce walks lanes 0..8 sequentially, and the scalar tail `p[8J..8J+R]`
/// is appended in order. This is THE canonical order: the scalar reference
/// kernels use this exact scheme, so scalar and SIMD paths are bit-identical
/// for every K (including K < 8 and K % 8 != 0). Never reassociate (no
/// pairwise reduce, no FMA) — fp32 addition is not associative.
pub fn sum_chunked8(p: &[f32]) -> f32 {
    let j = p.len() / LANES;
    let mut acc = f32x8::ZERO;
    for chunk in p[..j * LANES].chunks_exact(LANES) {
        let mut arr = [0f32; LANES];
        arr.copy_from_slice(chunk);
        acc += f32x8::from(arr);
    }
    let lanes = acc.to_array();
    let mut sum = lanes[0];
    for &v in &lanes[1..] {
        sum += v;
    }
    for &v in &p[j * LANES..] {
        sum += v;
    }
    sum
}

/// Dot product in the canonical chunked-8 order. Bit-identical to
/// `sum_chunked8` of the elementwise products, but computes products inside
/// the vector chunks (lane-wise mul has the same rounding as scalar mul).
pub fn dot_simd(lhs: &[f32], rhs: &[f32]) -> f32 {
    debug_assert_eq!(lhs.len(), rhs.len());
    let k = lhs.len();
    let j = k / LANES;
    let mut acc = f32x8::ZERO;
    for i in (0..j * LANES).step_by(LANES) {
        let mut la = [0f32; LANES];
        let mut ra = [0f32; LANES];
        la.copy_from_slice(&lhs[i..i + LANES]);
        ra.copy_from_slice(&rhs[i..i + LANES]);
        acc += f32x8::from(la) * f32x8::from(ra);
    }
    let lanes = acc.to_array();
    let mut sum = lanes[0];
    for &v in &lanes[1..] {
        sum += v;
    }
    for i in j * LANES..k {
        sum += lhs[i] * rhs[i];
    }
    sum
}

/// Elementwise ReLU in 8-wide chunks, scalar tail. `max(v, 0)` matches the
/// scalar `if v > 0.0 { v } else { 0.0 }` semantics bit-for-bit.
pub fn relu_simd(input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), output.len());
    let chunks = input.len() / LANES;
    let zero = f32x8::ZERO;
    for i in 0..chunks {
        let mut arr = [0f32; LANES];
        arr.copy_from_slice(&input[i * LANES..i * LANES + LANES]);
        output[i * LANES..i * LANES + LANES]
            .copy_from_slice((f32x8::from(arr).max(zero)).to_array().as_slice());
    }
    for i in chunks * LANES..input.len() {
        output[i] = if input[i] > 0.0 { input[i] } else { 0.0 };
    }
}

/// Elementwise addition in 8-wide chunks, scalar tail.
pub fn add_simd(lhs: &[f32], rhs: &[f32], output: &mut [f32]) {
    debug_assert_eq!(lhs.len(), rhs.len());
    debug_assert_eq!(lhs.len(), output.len());
    let chunks = lhs.len() / LANES;
    for i in 0..chunks {
        let mut la = [0f32; LANES];
        let mut ra = [0f32; LANES];
        la.copy_from_slice(&lhs[i * LANES..i * LANES + LANES]);
        ra.copy_from_slice(&rhs[i * LANES..i * LANES + LANES]);
        output[i * LANES..i * LANES + LANES]
            .copy_from_slice((f32x8::from(la) + f32x8::from(ra)).to_array().as_slice());
    }
    for i in chunks * LANES..lhs.len() {
        output[i] = lhs[i] + rhs[i];
    }
}

/// Elementwise multiplication in 8-wide chunks, scalar tail.
pub fn mul_simd(lhs: &[f32], rhs: &[f32], output: &mut [f32]) {
    debug_assert_eq!(lhs.len(), rhs.len());
    debug_assert_eq!(lhs.len(), output.len());
    let chunks = lhs.len() / LANES;
    for i in 0..chunks {
        let mut la = [0f32; LANES];
        let mut ra = [0f32; LANES];
        la.copy_from_slice(&lhs[i * LANES..i * LANES + LANES]);
        ra.copy_from_slice(&rhs[i * LANES..i * LANES + LANES]);
        output[i * LANES..i * LANES + LANES]
            .copy_from_slice((f32x8::from(la) * f32x8::from(ra)).to_array().as_slice());
    }
    for i in chunks * LANES..lhs.len() {
        output[i] = lhs[i] * rhs[i];
    }
}
