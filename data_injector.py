import csv
import json
import os


class DataInjectorNode:
    """
    Read one record from a CSV or JSON file and expose common generation fields
    to a ComfyUI workflow.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "input/batch_prompts.csv"}),
                "row_index": ("INT", {"default": 0, "min": 0, "max": 999999, "step": 1}),
            },
            "optional": {
                "default_width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "default_height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}),
                "default_seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 18446744073709551615,
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "INT", "INT", "INT", "STRING", "STRING")
    RETURN_NAMES = (
        "prompt",
        "negative_prompt",
        "width",
        "height",
        "seed",
        "output_name",
        "record_json",
    )

    FUNCTION = "inject"
    CATEGORY = "AIGC_Optimization/Automation"

    @classmethod
    def IS_CHANGED(cls, file_path, row_index, default_width=1024, default_height=1024, default_seed=0):
        resolved = cls._resolve_path(file_path)
        try:
            mtime = os.path.getmtime(resolved)
        except OSError:
            mtime = 0
        return f"{resolved}:{mtime}:{row_index}:{default_width}:{default_height}:{default_seed}"

    @staticmethod
    def _resolve_path(file_path):
        file_path = os.path.expanduser(str(file_path).strip())
        return os.path.abspath(file_path)

    @staticmethod
    def _read_csv(path):
        with open(path, "r", encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    @staticmethod
    def _read_json(path):
        with open(path, "r", encoding="utf-8-sig") as file:
            data = json.load(file)

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            if isinstance(data.get("records"), list):
                return data["records"]
            if isinstance(data.get("items"), list):
                return data["items"]
            return [data]

        raise ValueError("JSON root must be a list, an object, or an object with records/items.")

    @staticmethod
    def _get_text(record, key, default=""):
        value = record.get(key, default)
        if value is None:
            return default
        return str(value)

    @staticmethod
    def _get_int(record, key, default):
        value = record.get(key, default)
        if value is None or value == "":
            return int(default)
        return int(float(value))

    def _read_records(self, path):
        ext = os.path.splitext(path)[1].lower()

        if ext == ".csv":
            return self._read_csv(path)

        if ext == ".json":
            return self._read_json(path)

        raise ValueError(f"Unsupported file type: {ext}. Expected .csv or .json")

    def inject(self, file_path, row_index, default_width=1024, default_height=1024, default_seed=0):
        path = self._resolve_path(file_path)

        if not os.path.exists(path):
            raise FileNotFoundError(f"Data file not found: {path}")

        records = self._read_records(path)

        if not records:
            raise ValueError(f"Data file has no records: {path}")

        if row_index < 0 or row_index >= len(records):
            raise IndexError(
                f"row_index {row_index} is out of range. "
                f"File has {len(records)} records, valid range is 0 to {len(records) - 1}."
            )

        record = records[row_index]
        if not isinstance(record, dict):
            raise ValueError(f"Record at row_index {row_index} must be an object/dict.")

        prompt = self._get_text(record, "prompt")
        negative_prompt = self._get_text(record, "negative_prompt")
        width = self._get_int(record, "width", default_width)
        height = self._get_int(record, "height", default_height)
        seed = self._get_int(record, "seed", default_seed)
        output_name = self._get_text(record, "output_name", self._get_text(record, "id", f"row_{row_index:04d}"))
        record_json = json.dumps(record, ensure_ascii=False)

        print(
            f"[DataInjector] file={path} | row_index={row_index} | "
            f"prompt={prompt[:80]!r} | size={width}x{height} | seed={seed} | output={output_name}"
        )

        return (
            prompt,
            negative_prompt,
            int(width),
            int(height),
            int(seed),
            output_name,
            record_json,
        )


NODE_CLASS_MAPPINGS = {
    "DataInjectorNode": DataInjectorNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DataInjectorNode": "Data Injector CSV/JSON",
}
