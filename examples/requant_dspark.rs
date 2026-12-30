//! Requantização paralela de drafts DSpark GGUF v3, de BF16/F16/F32 para Q4_0 ou Q8_0.
//! Uso: cargo run --release --example requant_dspark -- <src.gguf> <dst.gguf> [q4_0|q8_0]
use half::f16;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_BF16: u32 = 30;

fn type_size(ty: u32) -> (u64, u64) {
    match ty {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        _ => panic!("unsupported ggml type {ty}"),
    }
}

fn align_up(n: u64, align: u64) -> u64 {
    (n + align - 1) / align * align
}

fn read_u32(f: &mut File) -> u32 { let mut b = [0u8; 4]; f.read_exact(&mut b).unwrap(); u32::from_le_bytes(b) }
fn read_u64(f: &mut File) -> u64 { let mut b = [0u8; 8]; f.read_exact(&mut b).unwrap(); u64::from_le_bytes(b) }
fn read_str(f: &mut File) -> (Vec<u8>, String) {
    let n = read_u64(f) as usize;
    let mut b = vec![0u8; n];
    f.read_exact(&mut b).unwrap();
    let s = String::from_utf8_lossy(&b).into_owned();
    (b, s)
}

fn skip_kv_val(f: &mut File, vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => { let mut b = [0u8; 1]; f.read_exact(&mut b).unwrap(); None }
        2 | 3 => { let mut b = [0u8; 2]; f.read_exact(&mut b).unwrap(); None }
        4 => Some(read_u32(f) as u64),
        5 | 6 => { let _ = read_u32(f); None }
        10 => Some(read_u64(f)),
        11 | 12 => { let _ = read_u64(f); None }
        8 => { let _ = read_str(f); None }
        9 => {
            let et = read_u32(f);
            let ln = read_u64(f);
            for _ in 0..ln { skip_kv_val(f, et); }
            None
        }
        _ => panic!("unsupported kv type {vtype}"),
    }
}

fn to_f32(raw: &[u8], ty: u32) -> Vec<f32> {
    match ty {
        GGML_TYPE_BF16 => raw.par_chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        GGML_TYPE_F16 => raw.par_chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        GGML_TYPE_F32 => raw.par_chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => panic!("unexpected float type {ty}"),
    }
}

fn quant_q8_0(v: &[f32]) -> Vec<u8> {
    let nb = v.len() / 32;
    let mut out = vec![0u8; nb * 34];
    out.par_chunks_exact_mut(34).zip(v.par_chunks_exact(32)).for_each(|(dst, src)| {
        let amax = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = f16::from_f32(amax / 127.0);
        let df = d.to_f32();
        let inv = if df != 0.0 { 1.0 / df } else { 0.0 };
        dst[0..2].copy_from_slice(&d.to_le_bytes());
        for (j, &x) in src.iter().enumerate() {
            dst[2 + j] = (x * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    });
    out
}

fn quant_q4_0(v: &[f32]) -> Vec<u8> {
    let nb = v.len() / 32;
    let mut out = vec![0u8; nb * 18];
    out.par_chunks_exact_mut(18).zip(v.par_chunks_exact(32)).for_each(|(dst, src)| {
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        for &x in src {
            let ax = x.abs();
            if ax > max_abs { max_abs = ax; max_val = x; }
        }
        let d = f16::from_f32(max_val / -8.0);
        let df = d.to_f32();
        let inv = if df != 0.0 { 1.0 / df } else { 0.0 };
        dst[0..2].copy_from_slice(&d.to_le_bytes());
        for j in 0..16 {
            let q0 = ((src[j] * inv + 8.5).floor().clamp(0.0, 15.0)) as u8;
            let q1 = ((src[j + 16] * inv + 8.5).floor().clamp(0.0, 15.0)) as u8;
            dst[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    });
    out
}

struct PendingFile<'a>(&'a str);

impl Drop for PendingFile<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.len() >= 3, "usage: requant_dspark <src.gguf> <dst.gguf> [q4_0|q8_0]");
    let (src, dst) = (&args[1], &args[2]);
    assert!(!std::path::Path::new(dst).exists(), "o destino já existe: {dst}");
    let target = args.get(3).map(String::as_str).unwrap_or("q4_0");
    let layer_ty = match target {
        "q4_0" => GGML_TYPE_Q4_0,
        "q8_0" => GGML_TYPE_Q8_0,
        other => panic!("target must be q4_0 or q8_0, got {other}"),
    };

    let mut fin = File::open(src).expect("open src");
    let mut magic = [0u8; 4];
    fin.read_exact(&mut magic).unwrap();
    assert_eq!(&magic, b"GGUF");
    let ver = read_u32(&mut fin);
    assert_eq!(ver, 3);
    let n_tensors = read_u64(&mut fin);
    let n_kv = read_u64(&mut fin);
    let mut alignment = 32u64;

    let kv_start = fin.stream_position().unwrap();
    for _ in 0..n_kv {
        let (_, key) = read_str(&mut fin);
        let vtype = read_u32(&mut fin);
        let val = skip_kv_val(&mut fin, vtype);
        if key == "general.alignment" && let Some(v) = val && v > 0 { alignment = v; }
    }
    let kv_end = fin.stream_position().unwrap();

    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let (raw_name, name) = read_str(&mut fin);
        let ndim = read_u32(&mut fin) as usize;
        let dims: Vec<u64> = (0..ndim).map(|_| read_u64(&mut fin)).collect();
        let ty = read_u32(&mut fin);
        let off = read_u64(&mut fin);
        tensors.push((raw_name, name, dims, ty, off));
    }
    let old_data_start = align_up(fin.stream_position().unwrap(), alignment);
    fin.seek(SeekFrom::Start(kv_start)).unwrap();
    let mut kv_blob = vec![0u8; (kv_end - kv_start) as usize];
    fin.read_exact(&mut kv_blob).unwrap();

    let mut plan = Vec::with_capacity(tensors.len());
    let mut cur_off = 0u64;
    for (raw_name, name, dims, ty, old_off) in tensors {
        let (be, bb) = type_size(ty);
        let n_elems: u64 = dims.iter().product();
        let old_bytes = (n_elems / be) * bb;
        let is_float = matches!(ty, GGML_TYPE_BF16 | GGML_TYPE_F16 | GGML_TYPE_F32);
        let new_ty = if is_float && dims.len() >= 2 && dims[0] % 32 == 0 && name.starts_with("blk.") {
            layer_ty
        } else if is_float && dims.len() >= 2 && dims[0] % 32 == 0 && matches!(name.as_str(), "joint_proj.weight" | "dspark_hidden_out.weight") {
            GGML_TYPE_Q8_0
        } else {
            ty
        };
        let (nbe, nbb) = type_size(new_ty);
        let new_bytes = (n_elems / nbe) * nbb;
        plan.push((raw_name, name, dims, ty, new_ty, old_off, old_bytes, cur_off, new_bytes));
        cur_off = align_up(cur_off + new_bytes, alignment);
    }

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(plan.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv_blob);
    for (raw_name, _, dims, _, new_ty, _, _, new_off, _) in &plan {
        hdr.extend_from_slice(&(raw_name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(raw_name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        hdr.extend_from_slice(&new_ty.to_le_bytes());
        hdr.extend_from_slice(&new_off.to_le_bytes());
    }
    let pad = align_up(hdr.len() as u64, alignment) as usize - hdr.len();
    hdr.resize(hdr.len() + pad, 0);

    let tmp = format!("{dst}.tmp");
    let pending = File::create_new(&tmp).expect("criar arquivo temporário ao lado do destino");
    let cleanup = PendingFile(&tmp);
    {
        let mut fout = BufWriter::new(pending);
        fout.write_all(&hdr).unwrap();
        let zeros = vec![0u8; alignment as usize];
        for (_, name, _, old_ty, new_ty, old_off, old_bytes, _, new_bytes) in &plan {
            fin.seek(SeekFrom::Start(old_data_start + old_off)).unwrap();
            let mut raw = vec![0u8; *old_bytes as usize];
            fin.read_exact(&mut raw).unwrap();
            let data = if new_ty == old_ty {
                raw
            } else {
                let f = to_f32(&raw, *old_ty);
                match *new_ty {
                    GGML_TYPE_Q4_0 => quant_q4_0(&f),
                    GGML_TYPE_Q8_0 => quant_q8_0(&f),
                    _ => unreachable!(),
                }
            };
            assert_eq!(data.len() as u64, *new_bytes, "{name}");
            fout.write_all(&data).unwrap();
            let p = (align_up(*new_bytes, alignment) - *new_bytes) as usize;
            if p > 0 { fout.write_all(&zeros[..p]).unwrap(); }
        }
        fout.flush().unwrap();
    }
    // Publica o arquivo completo sem substituir um GGUF existente.
    std::fs::hard_link(&tmp, dst).expect("publicar GGUF em um caminho novo");
    drop(cleanup);
    let old_mb = std::fs::metadata(src).unwrap().len() as f64 / (1024.0 * 1024.0);
    let new_mb = std::fs::metadata(dst).unwrap().len() as f64 / (1024.0 * 1024.0);
    let n_conv = plan.iter().filter(|t| t.3 != t.4).count();
    println!("Requantized {n_conv}/{} tensors -> {target}: {old_mb:.1} MiB -> {new_mb:.1} MiB ({dst})", plan.len());
}
