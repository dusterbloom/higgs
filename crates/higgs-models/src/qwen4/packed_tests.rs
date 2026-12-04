use super::*;

#[test]
fn actual_three_bit_projection_and_row_gather() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4/projection.safetensors");
    let reference = Array::load_safetensors(fixture).unwrap();
    let tensors = HashMap::from([
        ("proj.weight".into(), reference["weight"].clone()),
        (
            "proj.scales".into(),
            reference["scales_bf16_bits"]
                .view_dtype(Dtype::Bfloat16)
                .unwrap(),
        ),
        (
            "proj.biases".into(),
            reference["biases_bf16_bits"]
                .view_dtype(Dtype::Bfloat16)
                .unwrap(),
        ),
    ]);
    let quant = QuantizationSettings::new(64, 3);
    let proj = Weights {
        tensors: &tensors,
        quant: Some(&quant),
    }
    .linear("proj")
    .unwrap();
    let ids = Array::from_slice(&[1, 0, 1], &[1, 3]);
    let rows = proj
        .gather_rows(&ids)
        .unwrap()
        .as_dtype(Dtype::Float32)
        .unwrap();
    let want = reference["dequantized"].take_axis(&ids, 0).unwrap();
    assert_eq!(rows.shape(), &[1, 3, 2048]);
    assert_eq!(
        rows.subtract(want)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>(),
        0.0
    );
    let output = proj
        .forward(&reference["input"].reshape(&[1, 2048]).unwrap())
        .unwrap();
    // Pinned MLX 0.32.5 packed matmul. The reference dense BF16 unpack
    // rounds each reconstructed weight before multiplying and differs by 0.012.
    let packed = Array::from_slice(&[-0.06140137f32, -5.9276123], &[1, 2]);
    assert!(
        output
            .subtract(&packed)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>()
            < 0.0001
    );

    // Use the same real rows in opposite order for the second expert. An
    // unsorted top-2 selection must return them in the requested expert order.
    let order = Array::from_slice(&[1, 0], &[2]);
    let mut stacked = HashMap::new();
    for (name, tensor) in tensors {
        let reversed = tensor.take_axis(&order, 0).unwrap();
        stacked.insert(name, ops::stack_axis(&[tensor, reversed], 0).unwrap());
    }
    let experts = Weights {
        tensors: &stacked,
        quant: Some(&quant),
    }
    .linear("proj")
    .unwrap();
    let selected = experts
        .experts(
            &reference["input"].reshape(&[1, 1, 1, 1, 2048]).unwrap(),
            &order.reshape(&[1, 1, 2]).unwrap(),
        )
        .unwrap();
    assert_eq!(selected.shape(), &[1, 1, 2, 1, 2]);
    let expected =
        ops::concatenate_axis(&[packed.take_axis(&order, -1).unwrap(), packed], 0).unwrap();
    assert!(
        selected
            .reshape(&[2, 2])
            .unwrap()
            .subtract(expected)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>()
            < 0.0001
    );
}
