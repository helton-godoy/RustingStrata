use crate::config::ModelConfig;
use crate::quant::GgmlType;

#[derive(Clone, Copy, Debug)]
pub struct DenseRequant {
    pub ty: GgmlType,
    pub include_head: bool,
}

impl std::str::FromStr for DenseRequant {
    type Err = anyhow::Error;
    fn from_str(spec: &str) -> anyhow::Result<Self> {
        let (name, include_head) = spec.strip_suffix("+head").map_or((spec, false), |s| (s, true));
        let ty = match name {
            "q4_0" => GgmlType::Q4_0,
            "q5_0" => GgmlType::Q5_0,
            "q8_0" => GgmlType::Q8_0,
            "iq4_nl" => GgmlType::IQ4NL,
            _ => anyhow::bail!("dense requant expects q4_0, q5_0, q8_0 or iq4_nl, optionally followed by +head"),
        };
        Ok(Self { ty, include_head })
    }
}

impl DenseRequant {
    pub(super) fn target(self, name: &str, ty: GgmlType, cols: usize, rows: usize, c: &ModelConfig) -> Option<GgmlType> {
        if rows <= 1 || cols < 64 || !cols.is_multiple_of(32) || c.hadamard.as_ref().is_some_and(|h| h.dense)
            || self.ty.row_bytes(cols as u64) >= ty.row_bytes(cols as u64) {
            return None;
        }
        let name = name.strip_prefix("blk.").and_then(|s| s.split_once('.')).map_or(name, |(_, s)| s);
        let eligible = match name {
            "output.weight" => self.include_head,
            "attn_qkv_gate.weight" | "attn_qkv.weight" | "attn_gate.weight" |
            "ssm_out.weight" | "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" |
            "hc_attn_down.weight" | "hc_attn_inject.weight" | "hc_attn_down_inject.weight" | "hc_attn_up.weight" |
            "hc_ffn_down.weight" | "hc_ffn_inject.weight" | "hc_ffn_down_inject.weight" | "hc_ffn_up.weight" |
            "output_hc_down.weight" | "output_hc_up.weight" |
            "nextn.hc_head_down.weight" | "nextn.hc_head_up.weight" | "nextn.eh_proj.weight" |
            "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" |
            "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" => true,
            _ => false,
        };
        eligible.then_some(self.ty)
    }

    pub fn to_spec(self) -> String {
        let base = match self.ty {
            GgmlType::Q4_0 => "q4_0",
            GgmlType::Q5_0 => "q5_0",
            GgmlType::Q8_0 => "q8_0",
            GgmlType::IQ4NL => "iq4_nl",
            _ => self.ty.name(),
        };
        if self.include_head { format!("{base}+head") } else { base.to_string() }
    }
}

pub(super) fn dense_upload_type(
    name: &str,
    ty: GgmlType,
    cols: usize,
    rows: usize,
    cfg: Option<&ModelConfig>,
    req: Option<DenseRequant>,
) -> GgmlType {
    if let (Some(r), Some(c)) = (req, cfg)
        && let Some(dst) = r.target(name, ty, cols, rows, c)
    {
        return dst;
    }
    if super::f32_up(name, ty) { crate::backend::upload_type(ty) } else { ty }
}
