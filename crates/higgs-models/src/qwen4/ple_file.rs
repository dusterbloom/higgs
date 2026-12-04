//! Read only the n-gram rows addressed by a forward pass.
use std::{collections::HashMap, fs::File, io::Read, os::unix::fs::FileExt, path::Path, sync::Arc};

use mlx_rs::{Array, Dtype, error::Exception, ops};
use safetensors::tensor::Metadata;

use super::Linear;
use crate::error::ModelError;

/// Converted Qwen4 PLE head tables are served from their safetensors shards.
pub fn is_file_backed_ple_tensor(key: &str) -> bool {
    let Some((layer, item)) = key
        .strip_prefix("model.layers.")
        .and_then(|s| s.split_once(".ple.ple_embedding.ngram_embedding."))
    else {
        return false;
    };
    let Some((head, kind)) = item.split_once('.') else {
        return false;
    };
    layer.parse::<u32>().is_ok()
        && head.parse::<u32>().is_ok()
        && matches!(kind, "weight" | "scales" | "biases")
}

#[derive(Clone, Debug)]
pub(super) struct FileTensor {
    file: Arc<File>,
    key: String,
    offset: u64,
    rows: i32,
    row_bytes: i32,
    dtype: Dtype,
}

/// Validate every tensor's shape and contiguous extent, including tensors
/// handled by MLX. Offsets refer to this open file even if its path is replaced.
pub(super) fn table_extents(path: &Path) -> Result<HashMap<String, FileTensor>, ModelError> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    let size = u64::from_le_bytes(size);
    if !(1..=100_000_000).contains(&size) || size > len.saturating_sub(8) {
        return Err(ModelError::ShapeMismatch(format!(
            "invalid safetensors header length in {}",
            path.display()
        )));
    }
    let mut header = vec![0; size as usize];
    file.read_exact(&mut header)?;
    let metadata: Metadata = serde_json::from_slice(&header)?;
    let data_start = size + 8;
    let entries = metadata.tensors();
    if entries.is_empty() || metadata.data_len() as u64 != len - data_start {
        return Err(ModelError::ShapeMismatch(format!(
            "safetensors payload length mismatch in {}",
            path.display()
        )));
    }
    let file = Arc::new(file);
    let mut extents = HashMap::new();
    for (key, info) in entries {
        if !is_file_backed_ple_tensor(&key) {
            continue;
        }
        let invalid = || {
            ModelError::ShapeMismatch(format!(
                "invalid Qwen4 PLE tensor {key} in {}",
                path.display()
            ))
        };
        let [rows, width] = *info.shape else {
            return Err(invalid());
        };
        let rows = i32::try_from(rows).map_err(|_| invalid())?;
        if rows == 0 || width == 0 {
            return Err(invalid());
        }
        let dtype = match info.dtype {
            safetensors::Dtype::BF16 => Dtype::Bfloat16,
            safetensors::Dtype::F16 => Dtype::Float16,
            safetensors::Dtype::F32 => Dtype::Float32,
            safetensors::Dtype::U32 => Dtype::Uint32,
            _ => return Err(invalid()),
        };
        let (start, end) = info.data_offsets;
        let row_bytes = i32::try_from((end - start) / rows as usize).map_err(|_| invalid())?;
        extents.insert(
            key.clone(),
            FileTensor {
                file: Arc::clone(&file),
                key,
                offset: data_start + start as u64,
                rows,
                row_bytes,
                dtype,
            },
        );
    }
    Ok(extents)
}

impl FileTensor {
    fn read_rows(&self, ids: &[i32]) -> Result<Array, Exception> {
        let n = i32::try_from(ids.len()).map_err(|_| Exception::custom("too many PLE rows"))?;
        let width = self.row_bytes as usize;
        let size = width
            .checked_mul(ids.len())
            .ok_or_else(|| Exception::custom("PLE row buffer overflow"))?;
        let mut data = vec![0; size];
        for (&id, bytes) in ids.iter().zip(data.chunks_exact_mut(width)) {
            if !(0..self.rows).contains(&id) {
                return Err(Exception::custom(format!(
                    "Qwen4 PLE row {id} outside {}",
                    self.key
                )));
            }
            let offset = self.offset + id as u64 * width as u64;
            self.file.read_exact_at(bytes, offset).map_err(|e| {
                Exception::custom(format!(
                    "failed reading Qwen4 PLE {} row {id}: {e}",
                    self.key
                ))
            })?;
        }
        Array::from_slice(&data, &[n, self.row_bytes]).view_dtype(self.dtype)
    }
}

#[derive(Debug)]
pub(super) struct FileTable {
    weight: FileTensor,
    affine: Option<(FileTensor, FileTensor, i32, i32)>,
}

impl FileTable {
    /// The caller validates the logical shape and the per-tensor quantization
    /// via the same lazy Linear metadata that is used for resident projections.
    pub(super) fn new(
        extents: &HashMap<String, FileTensor>,
        prefix: &str,
        linear: &Linear,
    ) -> Result<Self, Exception> {
        let get = |kind| {
            let key = format!("{prefix}.{kind}");
            extents
                .get(&key)
                .cloned()
                .ok_or_else(|| Exception::custom(format!("missing Qwen4 PLE extent for {key}")))
        };
        let affine = match &linear.params {
            Some((_, _, group, bits)) => Some((get("scales")?, get("biases")?, *group, *bits)),
            None => None,
        };
        Ok(Self {
            weight: get("weight")?,
            affine,
        })
    }

    pub(super) fn gather_rows(&self, ids: &[i32]) -> Result<Array, Exception> {
        let weight = self.weight.read_rows(ids)?;
        match &self.affine {
            Some((scales, biases, group, bits)) => ops::dequantize(
                &weight,
                &scales.read_rows(ids)?,
                &biases.read_rows(ids)?,
                *group,
                *bits,
            ),
            None => Ok(weight),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;

    #[test]
    fn packed_rows_from_split_shards_match_independent_reference() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4/projection.safetensors");
        let reference = Array::load_safetensors(fixture).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let prefix = "model.layers.0.ple.ple_embedding.ngram_embedding.1";
        let weight = reference["weight"].clone();
        let scales = reference["scales_bf16_bits"]
            .view_dtype(Dtype::Bfloat16)
            .unwrap();
        let biases = reference["biases_bf16_bits"]
            .view_dtype(Dtype::Bfloat16)
            .unwrap();
        let weights_path = dir.path().join("weights.safetensors");
        let params_path = dir.path().join("params.safetensors");
        Array::save_safetensors([(format!("{prefix}.weight"), &weight)], None, &weights_path)
            .unwrap();
        Array::save_safetensors(
            [
                (format!("{prefix}.scales"), &scales),
                (format!("{prefix}.biases"), &biases),
            ],
            None,
            &params_path,
        )
        .unwrap();
        let mut extents = table_extents(&weights_path).unwrap();
        extents.extend(table_extents(&params_path).unwrap());
        let linear = Linear {
            weight,
            params: Some((scales, biases, 64, 3)),
        };
        let table = FileTable::new(&extents, prefix, &linear).unwrap();
        let ids = [1, 0, 1];
        let got = table.gather_rows(&ids).unwrap().as_type::<f32>().unwrap();
        let want = reference["dequantized"]
            .take_axis(&Array::from_slice(&ids, &[3]), 0)
            .unwrap();
        assert_eq!(got.as_slice::<f32>(), want.as_slice::<f32>());
        assert!(table.gather_rows(&[-1]).is_err());
        assert!(table.gather_rows(&[2]).is_err());

        let file = OpenOptions::new().write(true).open(&params_path).unwrap();
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        assert!(table_extents(&params_path).is_err());
        assert!(table.gather_rows(&[1]).is_err());
        // The untruncated row is independently readable after a late failure.
        assert!(table.gather_rows(&[0]).is_ok());
    }
}
