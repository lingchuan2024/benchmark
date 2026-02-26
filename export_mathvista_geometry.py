import argparse
import json
import os
import re
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple


def _to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return _to_jsonable(value.item())
        except Exception:
            pass
    return str(value)


def _safe_stem(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def _pick_first(example: Dict[str, Any], keys: List[str]) -> Optional[Any]:
    for k in keys:
        if k in example and example[k] is not None:
            return example[k]
    return None


def _is_geometry(metadata: Any) -> bool:
    if metadata is None:
        return False
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            return False
    if not isinstance(metadata, dict):
        return False

    # Convert to lowercase strings for easy matching
    category = str(metadata.get("category", "")).lower()
    context = str(metadata.get("context", "")).lower()
    task = str(metadata.get("task", "")).lower()
    skills = metadata.get("skills", [])
    skills_str = str(skills).lower()

    # 1. Strong Positive Signals (Trust these explicitly)
    if "geometry problem solving" in task:
        # EXCEPTION: Some "geometry problem solving" tasks are actually function plots or graphs.
        # We must still filter out charts/plots even if the task says geometry.
        pass 
        
    if "geometry diagram" in context:
        return True
    
    # 2. Strong Negative Signals (Exclude charts/plots/tables/maps/stats/functions/natural images/synthetic scenes)
    # These terms strongly indicate statistical/scientific data visualization or non-pure geometry.
    # We remove 'natural image' and 'synthetic scene' to ensure pure geometry diagrams.
    if any(x in context for x in ["chart", "plot", "table", "map", "document", "function", "graph", "natural", "synthetic", "scene", "puzzle"]):
        return False
        
    # 3. Task/Skills Check (Strict Mode)
    # Only allow if not filtered by #2
    if "geometry problem solving" in task:
        return True
    if "geometry reasoning" in skills_str:
        return True


def _load_image(image_value: Any):
    from PIL import Image

    if image_value is None:
        raise ValueError("example image is None")
    if isinstance(image_value, Image.Image):
        return image_value
    if isinstance(image_value, dict):
        if image_value.get("bytes") is not None:
            return Image.open(BytesIO(image_value["bytes"]))
        if image_value.get("path") is not None:
            return Image.open(image_value["path"])
    if hasattr(image_value, "convert") and hasattr(image_value, "save"):
        return image_value
    raise TypeError(f"Unsupported image type: {type(image_value)}")


def _load_mathvista_testmini(dataset_name: str, split: str):
    from datasets import load_dataset

    last_error: Optional[BaseException] = None
    for attempt in (
        lambda: load_dataset(dataset_name, split=split),
        lambda: load_dataset(dataset_name)[split],
        lambda: load_dataset(dataset_name, split="test") if split != "test" else load_dataset(dataset_name, split="validation"),
        lambda: load_dataset(dataset_name, "testmini", split="test"),
        lambda: load_dataset(dataset_name, "testmini", split="validation"),
    ):
        try:
            return attempt()
        except Exception as e:
            last_error = e
    raise RuntimeError(f"Failed to load dataset={dataset_name} split={split}") from last_error


def _apply_hf_env(
    hf_endpoint: Optional[str],
    hf_datasets_cache: Optional[str],
    hf_hub_cache: Optional[str],
    hub_connect_timeout: Optional[int],
    hub_read_timeout: Optional[int],
) -> None:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    if hf_datasets_cache:
        os.environ["HF_DATASETS_CACHE"] = hf_datasets_cache
    if hf_hub_cache:
        os.environ["HUGGINGFACE_HUB_CACHE"] = hf_hub_cache
    if hub_connect_timeout is not None:
        os.environ["HF_HUB_CONNECT_TIMEOUT"] = str(hub_connect_timeout)
    if hub_read_timeout is not None:
        os.environ["HF_HUB_READ_TIMEOUT"] = str(hub_read_timeout)


def export_geometry(
    dataset_name: str,
    split: str,
    images_dir: str,
    output_json_path: str,
    max_examples: Optional[int],
) -> Tuple[int, int]:
    os.makedirs(images_dir, exist_ok=True)

    ds = _load_mathvista_testmini(dataset_name=dataset_name, split=split)

    kept: List[Dict[str, Any]] = []
    scanned = 0

    for idx, example in enumerate(ds):
        scanned += 1
        metadata = _pick_first(example, ["metadata", "meta", "info"])
        if not _is_geometry(metadata):
            continue

        example_id = _pick_first(example, ["id", "question_id", "pid", "uid"])
        if example_id is None:
            example_id = str(idx)
        example_id = str(example_id)

        safe_id = _safe_stem(example_id) or str(idx)
        image_filename = f"{safe_id}.png"
        image_path = os.path.join(images_dir, image_filename)

        image_value = _pick_first(example, ["decoded_image", "image", "img", "image_data"])
        image = _load_image(image_value)
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        image.save(image_path)

        question = _pick_first(example, ["question", "problem", "query", "text"])
        answer = _pick_first(example, ["answer", "solution", "label"])
        choices = _pick_first(example, ["choices", "options"])

        question_str = "" if question is None else str(question)
        if choices:
            # Append choices to question
            if isinstance(choices, (list, tuple)):
                question_str += "\nChoices:\n" + "\n".join(f"({i+1}) {c}" for i, c in enumerate(choices))
            else:
                question_str += f"\nChoices: {choices}"

        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except Exception:
                metadata = {"raw": metadata}

        record: Dict[str, Any] = {
            "id": example_id,
            "image_path": image_path,
            "question": question_str,
            "answer": "" if answer is None else str(answer),
            "metadata": {}
        }
        
        metadata_jsonable = _to_jsonable(metadata)
        if isinstance(metadata_jsonable, dict):
             # Keep all metadata inside "metadata" field, do not flatten
             record["metadata"] = metadata_jsonable
        else:
             record["metadata"] = {"raw": metadata_jsonable}
             
        kept.append(record)

        if max_examples is not None and len(kept) >= max_examples:
            break

    # Clean and sort
    print("Cleaning and sorting data...")
    for item in kept:
        # Normalize whitespace in question
        q = item["question"]
        q = re.sub(r'\s+', ' ', q).strip()
        
        # Format Choices: Ensure they are readable
        if "Choices:" in q:
            parts = q.split("Choices:", 1)
            main_q = parts[0].strip()
            choices_part = parts[1].strip()
            # If choices_part is empty, don't add Choices block
            if not choices_part:
                item["question"] = main_q
            else:
                # Try to fix merged choices like (1) A(2) B, but be careful not to break valid math like (1,2)
                # We assume choices start with (1), (2) etc. or (A), (B)
                # Simple heuristic: space before (digit) or (letter)
                choices_part = re.sub(r'(?<!^)\s*\(([A-Z1-9])\)', r'\n(\1)', choices_part)
                item["question"] = f"{main_q}\nChoices:\n{choices_part}"
        else:
            item["question"] = q

    # Sort by source, then grade, then id
    kept.sort(key=lambda x: (
        str(x["metadata"].get("source", "")),
        str(x["metadata"].get("grade", "")),
        str(x["id"])
    ))

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)

    return scanned, len(kept)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="AI4Math/MathVista")
    parser.add_argument("--split", default="testmini")
    parser.add_argument("--images-dir", default=os.path.join("data", "images"))
    parser.add_argument("--output-json", default="geometry_raw.json")
    # Default to None (all) since user wants at least 200 and testmini has ~600
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--hf-endpoint", default=None)
    parser.add_argument("--hf-datasets-cache", default=None)
    parser.add_argument("--hf-hub-cache", default=None)
    parser.add_argument("--hub-connect-timeout", type=int, default=None)
    parser.add_argument("--hub-read-timeout", type=int, default=None)
    args = parser.parse_args()

    _apply_hf_env(
        hf_endpoint=args.hf_endpoint,
        hf_datasets_cache=args.hf_datasets_cache,
        hf_hub_cache=args.hf_hub_cache,
        hub_connect_timeout=args.hub_connect_timeout,
        hub_read_timeout=args.hub_read_timeout,
    )

    scanned, kept = export_geometry(
        dataset_name=args.dataset,
        split=args.split,
        images_dir=args.images_dir,
        output_json_path=args.output_json,
        max_examples=args.max_examples,
    )
    print(f"Scanned: {scanned}")
    print(f"Kept geometry: {kept}")
    print(f"Images: {os.path.abspath(args.images_dir)}")
    print(f"JSON: {os.path.abspath(args.output_json)}")


if __name__ == "__main__":
    main()
