
import json
from collections import Counter
from pathlib import Path

import transformers
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, VideoMAEForVideoClassification


MODEL_ID = "eftt/VideoMae-ffc23-deepfake-detector"
OUTPUT_DIR = Path("results/model_comparison/model1_checkpoint_audit")
OUTPUT_JSON = OUTPUT_DIR / "checkpoint_compatibility_report.json"


def inspect_checkpoint_keys():
    print("=" * 72)
    print("MODEL 1 - CHECKPOINT COMPATIBILITY INSPECTION")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nTransformers version: {transformers.__version__}")
    print(f"Model repository: {MODEL_ID}")

    # ---------------------------------------------------------
    # 1. Read the checkpoint configuration
    # ---------------------------------------------------------
    print("\n[1/4] Reading model configuration...")

    config = AutoConfig.from_pretrained(MODEL_ID)

    config_data = config.to_dict()

    relevant_config = {
        key: config_data.get(key)
        for key in [
            "architectures",
            "model_type",
            "transformers_version",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_frames",
            "image_size",
            "qkv_bias",
            "qv_bias",
            "use_mean_pooling",
            "id2label",
            "label2id",
        ]
    }

    print(json.dumps(relevant_config, indent=2, default=str))

    # ---------------------------------------------------------
    # 2. Inspect original checkpoint tensor names and shapes
    # ---------------------------------------------------------
    print("\n[2/4] Inspecting checkpoint tensor keys...")

    checkpoint_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="model.safetensors",
    )

    checkpoint_tensors = {}

    with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            checkpoint_tensors[key] = list(handle.get_slice(key).get_shape())

    print(f"Checkpoint file: {checkpoint_path}")
    print(f"Total checkpoint tensors: {len(checkpoint_tensors)}")

    checkpoint_attention_keys = {
        key: shape
        for key, shape in checkpoint_tensors.items()
        if "attention" in key
        and any(term in key for term in [
            "q_bias",
            "k_bias",
            "v_bias",
            "query.bias",
            "key.bias",
            "value.bias",
        ])
    }

    print("\nCheckpoint attention bias keys:")
    for key, shape in list(checkpoint_attention_keys.items())[:30]:
        print(f"  {key}: {shape}")

    # ---------------------------------------------------------
    # 3. Load using the currently installed Transformers version
    # ---------------------------------------------------------
    print("\n[3/4] Loading model and capturing loading information...")

    model, loading_info = VideoMAEForVideoClassification.from_pretrained(
        MODEL_ID,
        output_loading_info=True,
    )

    expected_state = model.state_dict()

    missing_keys = loading_info.get("missing_keys", [])
    unexpected_keys = loading_info.get("unexpected_keys", [])
    mismatched_keys = loading_info.get("mismatched_keys", [])

    print(f"\nExpected model tensors: {len(expected_state)}")
    print(f"Missing tensors: {len(missing_keys)}")
    print(f"Unexpected checkpoint tensors: {len(unexpected_keys)}")
    print(f"Shape mismatches: {len(mismatched_keys)}")

    print("\nMissing keys:")
    for key in missing_keys:
        print(f"  {key}")

    print("\nUnexpected keys:")
    for key in unexpected_keys:
        print(f"  {key}")

    print("\nShape mismatches:")
    for item in mismatched_keys:
        print(f"  {item}")

    # ---------------------------------------------------------
    # 4. Focused attention-bias comparison
    # ---------------------------------------------------------
    print("\n[4/4] Comparing attention-bias naming...")

    expected_attention_keys = {
        key: list(value.shape)
        for key, value in expected_state.items()
        if "attention" in key
        and any(term in key for term in [
            "query.bias",
            "key.bias",
            "value.bias",
            "q_bias",
            "k_bias",
            "v_bias",
        ])
    }

    print("\nExpected model attention bias keys (first layer):")
    for key, shape in expected_attention_keys.items():
        if ".layer.0." in key:
            print(f"  {key}: {shape}")

    print("\nCheckpoint attention bias keys (first layer):")
    for key, shape in checkpoint_attention_keys.items():
        if ".layer.0." in key:
            print(f"  {key}: {shape}")

    missing_attention = [
        key for key in missing_keys if "attention" in key
    ]

    unexpected_attention = [
        key for key in unexpected_keys if "attention" in key
    ]

    report = {
        "model_id": MODEL_ID,
        "transformers_version": transformers.__version__,
        "checkpoint_path": checkpoint_path,
        "config": relevant_config,
        "tensor_counts": {
            "checkpoint": len(checkpoint_tensors),
            "expected_model": len(expected_state),
            "missing": len(missing_keys),
            "unexpected": len(unexpected_keys),
            "shape_mismatches": len(mismatched_keys),
        },
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "mismatched_keys": mismatched_keys,
        "checkpoint_attention_bias_keys": checkpoint_attention_keys,
        "expected_attention_bias_keys": expected_attention_keys,
        "missing_attention_key_count": len(missing_attention),
        "unexpected_attention_key_count": len(unexpected_attention),
        "checkpoint_label_mapping": relevant_config.get("id2label"),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=str)

    print("\n" + "=" * 72)
    print("CHECKPOINT INSPECTION COMPLETED")
    print("=" * 72)
    print(f"Report saved: {OUTPUT_JSON}")

    if missing_keys or unexpected_keys or mismatched_keys:
        print("\n[WARNING] Checkpoint does not load with an exact key match.")
        print("No model weights or architecture were modified.")
    else:
        print("\n[PASS] All checkpoint keys matched exactly.")


if __name__ == "__main__":
    inspect_checkpoint_keys()