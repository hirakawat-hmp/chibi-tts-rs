// 識別器の畳み込み。3つの入口がこの定義を共有する: forward(順伝播)、seed(出力の層の勾配)、backward(入力側の勾配)。
// 要素1つにつき1回の呼び出しで、束の要素番号は id.y * row + id.x。

struct Params {
    n: u32, ci: u32, h: u32, w: u32,
    co: u32, oh: u32, ow: u32, kh: u32,
    kw: u32, sh: u32, sw: u32, ph: u32,
    pw: u32, flags: u32, row: u32, unused: u32,
    coef: f32, slope: f32, pad0: f32, pad1: f32,
}

const LEAKY: u32 = 1u;      // forward: 活性化を掛ける
const MATCH: u32 = 2u;      // backward: 特徴の一致の勾配を足し、活性化を通して戻す

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> extra: array<f32>;      // forward: bias、backward: 入力側の層の出力
@group(0) @binding(4) var<storage, read> real: array<f32>;       // backward: 本物の音声の側の特徴
@group(0) @binding(5) var<storage, read_write> target_values: array<f32>;

@compute @workgroup_size(64)
fn forward(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * p.row + id.x;
    let m = p.oh * p.ow;
    if (i >= p.n * p.co * m) { return; }
    let ox = i % p.ow;
    let oy = (i / p.ow) % p.oh;
    let co = (i / m) % p.co;
    let n = i / (m * p.co);
    var sum = extra[co];
    for (var ky = 0u; ky < p.kh; ky++) {
        let iy = i32(oy * p.sh + ky) - i32(p.ph);
        if (iy < 0 || iy >= i32(p.h)) { continue; }
        for (var kx = 0u; kx < p.kw; kx++) {
            let ix = i32(ox * p.sw + kx) - i32(p.pw);
            if (ix < 0 || ix >= i32(p.w)) { continue; }
            let at = (n * p.ci * p.h + u32(iy)) * p.w + u32(ix);
            let tap = ky * p.kw + kx;
            for (var ci = 0u; ci < p.ci; ci++) {
                sum += source[at + ci * p.h * p.w] * weights[(co * p.ci + ci) * p.kh * p.kw + tap];
            }
        }
    }
    if ((p.flags & LEAKY) != 0u && sum < 0.0) { sum *= p.slope; }
    target_values[i] = sum;
}

// 出力の層: mean((f - 1)^2) の勾配。coef に 2 / 要素数 / 識別器の数 を入れておく。
@compute @workgroup_size(64)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * p.row + id.x;
    if (i >= p.n * p.co * p.oh * p.ow) { return; }
    target_values[i] = p.coef * (source[i] - 1.0);
}

// source は出力側の勾配 [n, co, oh, ow]、target_values は入力側の勾配 [n, ci, h, w]。
@compute @workgroup_size(64)
fn backward(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * p.row + id.x;
    let plane = p.h * p.w;
    if (i >= p.n * p.ci * plane) { return; }
    let ix = i % p.w;
    let iy = (i / p.w) % p.h;
    let ci = (i / plane) % p.ci;
    let n = i / (plane * p.ci);
    let m = p.oh * p.ow;
    var sum = 0.0;
    for (var ky = 0u; ky < p.kh; ky++) {
        let ty = i32(iy + p.ph) - i32(ky);
        if (ty < 0 || ty % i32(p.sh) != 0) { continue; }
        let oy = u32(ty) / p.sh;
        if (oy >= p.oh) { continue; }
        for (var kx = 0u; kx < p.kw; kx++) {
            let tx = i32(ix + p.pw) - i32(kx);
            if (tx < 0 || tx % i32(p.sw) != 0) { continue; }
            let ox = u32(tx) / p.sw;
            if (ox >= p.ow) { continue; }
            let at = n * p.co * m + oy * p.ow + ox;
            let tap = (ci * p.kh + ky) * p.kw + kx;
            for (var co = 0u; co < p.co; co++) {
                sum += source[at + co * m] * weights[co * p.ci * p.kh * p.kw + tap];
            }
        }
    }
    if ((p.flags & MATCH) != 0u) {
        let a = extra[i];
        sum += p.coef * sign(a - real[i]);
        if (a <= 0.0) { sum *= p.slope; }
    }
    target_values[i] = sum;
}
